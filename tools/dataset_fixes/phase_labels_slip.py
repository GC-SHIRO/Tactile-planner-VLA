"""Generate v3 two-state labels from GelSight slip onset.

``done`` starts at the first persistent residual threshold crossing inside the
last grasp (G1) and continues through the final release.  The residual is the
full-frame mean absolute grayscale difference at ``lag`` frames.  Episodes with
no crossing use the explicit fallback ``a1 + skip`` when ``--fallback`` is
selected; the fallback is recorded in both the row origin and SLIP_ONSET.json.

This replaces the v2 rule (second half of the second-to-last grasp onward), which the GelSight cannot
tell apart from earlier grasps. ``phases.yaml`` is byte-identical to v2 (same ``phases_sha256``,
``1ece5e3d...``), so consumers are unchanged. Input labels are the reviewed four-phase v1 labels (read only).

How ``Cup_top_1216_phase_labels_v3`` was made (signal cached by ``slip_onset.py calibrate``)::

    python tools/dataset_fixes/phase_labels_slip.py \
        --src ~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels \
        --dataset ~/Gelsight/dataset_lerobot/Cup_top_1216 \
        --raw ~/Gelsight/datasets/Cup_top_1216/collect_data \
        --out ~/Gelsight/dataset_lerobot/Cup_top_1216_phase_labels_v3 \
        --theta 12.55 --persist 1 --skip 10 --lag 21 \
        --signal /tmp/v3_build/calibration/s.npz --fallback
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

from slip_onset import closed_intervals, first_persistent, load_specs, residual_signal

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


def load_signals(signal_path: Path | None, specs, lag: int) -> dict[int, np.ndarray]:
    if signal_path is not None:
        z = np.load(signal_path, allow_pickle=False)
        return {s.episode: np.asarray(z[f"ep_{s.episode:03d}"], dtype=np.float32) for s in specs}
    return {s.episode: residual_signal(s.raw_dir, s.length, lag) for s in specs}


def validate_rows(rows: list[dict], source_sha: str) -> None:
    for row in rows:
        ep = row["dataset"]["episode"]
        if row.get("phases_sha256") != source_sha:
            raise SystemExit(f"episode {ep}: phases_sha256 does not match source phases.yaml")
        if row.get("segments", [])[-1]["phase"] != FINAL_RELEASE:
            raise SystemExit(f"episode {ep}: must end with {FINAL_RELEASE}")
        if not closed_intervals(row):
            raise SystemExit(f"episode {ep}: has no grasp")


def slip_segments(row: dict, onset: int, source_sha: str, phases_sha: str, params: dict, fallback: bool) -> list[dict]:
    length = int(row["dataset"]["length"])
    def seg(start: int, end: int, phase: str, evidence: str) -> dict:
        return {"start": start, "end": end, "phase": phase, "confidence": None, "evidence": evidence}
    return [
        seg(0, onset, CONTINUE, "slip_onset: before GelSight slip onset"),
        seg(onset, length, DONE, "slip_onset: GelSight slip onset through final release"),
    ]


def convert_row(row: dict, onset: int, source_sha: str, phases_sha: str, params: dict, fallback: bool) -> dict:
    out = {k: v for k, v in row.items() if k not in ("segments", "phases_sha256", "origin", "edited")}
    out["phases_sha256"] = phases_sha
    out["segments"] = slip_segments(row, onset, source_sha, phases_sha, params, fallback)
    origin = row.get("origin")
    out["origin"] = {
        "source": "slip_onset_from_gelsight",
        "source_phases_sha256": source_sha,
        "theta": params["theta"], "persist": params["persist"],
        "skip": params["skip"], "lag": params["lag"],
        "onset": onset, "onset_fallback": bool(fallback),
        "source_origin": origin, "source_edited": row.get("edited"),
    }
    return out


def trigger_stats(signals: dict[int, np.ndarray], specs, theta: float, persist: int, skip: int) -> dict:
    g2, earlier = [], []
    found = 0
    for spec in specs:
        signal = signals[spec.episode]
        a1, b1 = spec.grasps[-1]
        if first_persistent(signal, a1 + skip, b1, theta, persist) is not None:
            found += 1
        a2, b2 = spec.grasps[-2]
        if first_persistent(signal, a2 + skip, b2, theta, persist) is not None:
            g2.append(spec.episode)
        if any(first_persistent(signal, a + skip, b, theta, persist) is not None for a, b in spec.grasps[:-2]):
            earlier.append(spec.episode)
    union = sorted(set(g2) | set(earlier))
    return {
        "theta": theta, "persist": persist, "skip_frames": skip,
        "coverage": found / len(specs), "found": found, "episodes": len(specs),
        "g2_false_episodes": len(g2), "g2_false_rate": len(g2) / len(specs), "g2_episode_list": g2,
        "earlier_false_episodes": len(earlier), "earlier_false_rate": len(earlier) / len(specs), "earlier_episode_list": earlier,
        "union_false_episodes": len(union), "union_false_rate": len(union) / len(specs),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--theta", type=float, required=True)
    p.add_argument("--persist", type=int, required=True)
    p.add_argument("--skip", type=int, required=True, help="frames at 42 Hz")
    p.add_argument("--lag", type=int, default=21)
    p.add_argument("--signal", type=Path)
    p.add_argument("--fallback", action="store_true", help="fallback to a1 + skip when onset is not found")
    p.add_argument("--sensitivity-theta", type=float, action="append", default=[12.45, 12.55, 12.70])
    args = p.parse_args()
    src, dataset, raw, out = (x.expanduser() for x in (args.src, args.dataset, args.raw, args.out))
    if out.exists():
        raise SystemExit(f"{out} already exists")
    source_bytes = (src / "phases.yaml").read_bytes()
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    source = yaml.safe_load(source_bytes)
    phase_text = phases_yaml(source)
    phases_sha = hashlib.sha256(phase_text.encode("utf-8")).hexdigest()
    rows = [json.loads(line) for line in (src / "phase_labels_approved.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    validate_rows(rows, source_sha)
    specs = load_specs(src, dataset, raw)
    signals = load_signals(args.signal.expanduser() if args.signal else None, specs, args.lag)
    params = {"theta": args.theta, "persist": args.persist, "skip": args.skip, "lag": args.lag}
    by_ep = {s.episode: s for s in specs}
    converted = []
    episode_records = []
    fallback_eps = []
    done_lengths = []
    for row in rows:
        ep = int(row["dataset"]["episode"])
        spec = by_ep[ep]
        a1, b1 = spec.grasps[-1]
        onset = first_persistent(signals[ep], a1 + args.skip, b1, args.theta, args.persist)
        is_fallback = onset is None
        if is_fallback:
            if not args.fallback:
                raise SystemExit(f"episode {ep}: no onset found; rerun with --fallback after user decision")
            onset = a1 + args.skip
            fallback_eps.append(ep)
        converted.append(convert_row(row, onset, source_sha, phases_sha, params, is_fallback))
        done = int(row["dataset"]["length"]) - onset
        done_lengths.append(done)
        episode_records.append({"episode": ep, "onset": onset, "a1": a1, "b1": b1, "onset_fallback": is_fallback,
                                "done_frames": done, "done_seconds": done / float(row["dataset"]["fps"])})
    sensitivity = [trigger_stats(signals, specs, theta, args.persist, args.skip) for theta in args.sensitivity_theta]
    out.mkdir(parents=True)
    (out / "phases.yaml").write_text(phase_text, encoding="utf-8")
    (out / "phase_labels_approved.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in converted), encoding="utf-8")
    fps = float(rows[0]["dataset"]["fps"])
    sorted_done = sorted(done_lengths)
    record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "tool": "tools/dataset_fixes/phase_labels_slip.py",
        "source": str(src), "source_phases_sha256": source_sha, "phases_sha256": phases_sha,
        "rule": "done = from the first persistent GelSight slip onset in G1 through final release",
        "parameters": params, "episodes": len(converted), "done_frames": sum(done_lengths),
        "done_seconds": {"min": min(sorted_done) / fps, "median": sorted_done[len(sorted_done) // 2] / fps, "max": max(sorted_done) / fps},
        "fallback_episodes": fallback_eps, "sensitivity": sensitivity, "episode_records": episode_records,
    }
    (out / "SLIP_ONSET.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(record, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
