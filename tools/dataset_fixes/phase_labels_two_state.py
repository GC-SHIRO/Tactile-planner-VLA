"""Turn the reviewed four-phase Cup_top_1216 labels into two states: continue / done. One-time data fix.

The four phases of ``planner_phase`` v1 (grasp_incomplete, grasp_complete, release_continue, release_end) encode
the gripper (closed / open) twice: it is already in ``observation.state[6]``, and the automatic labels put a
13-frame ``grasp_complete`` at the end of every grasp. The two-state labels use a fixed rule instead. The
demonstrator stopped when the GelSight showed the lid slipping; by then the lid was already tight about halfway
through the second-to-last grasp (checked on the recordings). With the closed intervals of the v1 labels
(grasp_incomplete + grasp_complete), G2 = second-to-last grasp and G1 = last grasp:

* done     = second half of G2 (from its middle frame), all of G1, and the final release;
* continue = everything else, including the open interval between G2 and G1: Pi05 has no memory, and an open
             gripper labelled "stop" that then grasps again would teach it to grasp again after "stop".

Each state carries the instruction sent to Pi05 and answered by the planner. The output directory has the same
file format as the input (``schema: planner_phase/v1`` = file format), so ``tools/planner/phase_labels_to_lerobot.py``
reads it unchanged; the new phase table is identified by its ``phases_sha256``. The input is only read.

    python tools/dataset_fixes/phase_labels_two_state.py \
        --src ~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels \
        --out ~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels_v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import yaml

FILE_SCHEMA = "planner_phase/v1"
CONTINUE, DONE = "continue", "done"
FINAL_RELEASE = "release_end"
INSTRUCTIONS = {
    CONTINUE: "Tighten the cup lid: not tightened yet, keep tightening",
    DONE: "Tighten the cup lid: tightened, open the gripper and stop",
}


def phases_yaml(source: dict) -> str:
    content = {
        "schema": FILE_SCHEMA,
        "label_set": "two_state/1",
        "goal": source["goal"],
        "task_done_criteria": source.get("task_done_criteria", ""),
        "gripper": source.get("gripper"),
        "phases": [
            {"id": 0, "key": CONTINUE, "name": "继续", "instruction": INSTRUCTIONS[CONTINUE],
             "meaning": "The signal is not yet enough to end the task (gripper closed or open)."},
            {"id": 1, "key": DONE, "name": "结束", "instruction": INSTRUCTIONS[DONE],
             "meaning": "The signal is enough to end the task: open the gripper and stop (gripper closed or open)."},
        ],
    }
    return yaml.safe_dump(content, allow_unicode=True, sort_keys=False)


CLOSED = ("grasp_incomplete", "grasp_complete")


def closed_intervals(row: dict) -> list[tuple[int, int]]:
    """[start, end) of every grasp (consecutive grasp_incomplete / grasp_complete segments)."""
    out: list[list[int]] = []
    for s in row["segments"]:
        if s["phase"] in CLOSED:
            if out and out[-1][1] == s["start"]:
                out[-1][1] = s["end"]
            else:
                out.append([s["start"], s["end"]])
    return [(a, b) for a, b in out]


def two_state_segments(row: dict) -> list[dict]:
    segments, ep, length = row["segments"], row["dataset"]["episode"], int(row["dataset"]["length"])
    if not segments or segments[-1]["phase"] != FINAL_RELEASE or segments[-1]["end"] != length:
        raise ValueError(f"episode {ep}: must end with {FINAL_RELEASE} at frame {length}")
    if any(s["phase"] == FINAL_RELEASE for s in segments[:-1]):
        raise ValueError(f"episode {ep}: {FINAL_RELEASE} before the last segment")
    grasps = closed_intervals(row)
    if len(grasps) < 2:
        raise ValueError(f"episode {ep}: needs at least two grasps, has {len(grasps)}")
    (a2, b2), (a1, b1) = grasps[-2], grasps[-1]
    if not (a2 < b2 < a1 < b1 == segments[-1]["start"]):
        raise ValueError(f"episode {ep}: unexpected grasp layout {grasps[-2:]} before {FINAL_RELEASE}")
    mid = a2 + (b2 - a2) // 2

    def seg(start, end, phase, evidence):
        return {"start": start, "end": end, "phase": phase, "confidence": None, "evidence": evidence}

    return [seg(0, mid, CONTINUE, "two_state: before the middle of the second-to-last grasp"),
            seg(mid, b2, DONE, "two_state: second half of the second-to-last grasp"),
            seg(b2, a1, CONTINUE, "two_state: gripper open between the last two grasps (never a stop signal)"),
            seg(a1, length, DONE, "two_state: last grasp and final release")]


def convert_row(row: dict, phases_sha: str, source_sha: str) -> dict:
    out = {k: v for k, v in row.items() if k not in ("segments", "phases_sha256", "origin", "edited")}
    out["phases_sha256"] = phases_sha
    out["segments"] = two_state_segments(row)
    out["origin"] = {"source": "two_state_from_planner_phase_v1", "source_phases_sha256": source_sha,
                     "source_origin": row.get("origin"), "source_edited": row.get("edited")}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True, help="reviewed four-phase label directory (read only)")
    parser.add_argument("--out", type=Path, required=True, help="new label directory")
    args = parser.parse_args()
    src, out = args.src.expanduser(), args.out.expanduser()
    if out.exists():
        raise SystemExit(f"{out} already exists")
    source_bytes = (src / "phases.yaml").read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    source = yaml.safe_load(source_bytes)
    text = phases_yaml(source)
    phases_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    rows = [json.loads(line) for line in (src / "phase_labels_approved.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()]
    for row in rows:
        if row.get("phases_sha256") != source_sha:
            raise SystemExit(f"episode {row['dataset']['episode']}: phases_sha256 does not match {src}/phases.yaml")
    converted = [convert_row(row, phases_sha, source_sha) for row in rows]

    out.mkdir(parents=True)
    (out / "phases.yaml").write_text(text, encoding="utf-8")
    (out / "phase_labels_approved.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in converted), encoding="utf-8")
    done = [sum(s["end"] - s["start"] for s in r["segments"] if s["phase"] == DONE) for r in converted]
    fps = float(rows[0]["dataset"]["fps"])
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tool": "tools/dataset_fixes/phase_labels_two_state.py",
        "source": str(src), "source_phases_sha256": source_sha, "phases_sha256": phases_sha,
        "rule": "done = second half of the second-to-last grasp + last grasp + final release; "
                "continue = everything else, including the open interval between the last two grasps",
        "episodes": len(converted), "done_frames": sum(done),
        "done_seconds": {"min": min(done) / fps, "median": sorted(done)[len(done) // 2] / fps, "max": max(done) / fps},
    }
    (out / "TWO_STATE.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
