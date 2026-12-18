"""Shared pieces of the fold-box planner tools: settings, dataset access, frame decoding.

Run directly to print what the settings resolve to (system prompt, instructions, deploy flags):

    python tools/planner/planner_common.py [--prompt tools/planner/planner_prompt.yaml]
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROMPT = REPO_ROOT / "tools" / "planner" / "planner_prompt.yaml"
DONE = "done"


@dataclass
class Settings:
    goal: str
    instructions: list[str]
    end_states: dict[str, str]
    robot_type: str
    camera_keys: tuple[str, ...]
    history: int
    interval_s: float
    latency_s: tuple[float, float]
    temperature: float
    max_new_tokens: int
    chat_template_kwargs: dict
    system_prompt: str

    def to_json(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def load_settings(path: str | Path = DEFAULT_PROMPT) -> Settings:
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    sub = yaml.safe_load((REPO_ROOT / cfg["subtasks"]).read_text(encoding="utf-8"))
    by_id = {int(s["id"]): s for s in sub["subtasks"]}
    chosen = [by_id[i] for i in cfg["subtask_ids"]]
    instructions = [s["text"] for s in chosen]
    end_states = {s["text"]: s["end_state"] for s in chosen}
    steps = "\n".join(
        f"{n}. {s['text']}\n   finished: {s['end_state']}" for n, s in enumerate(chosen, start=1)
    )
    system_prompt = f"{cfg['system_prompt_header'].strip()}\n{steps}\n{cfg['system_prompt_footer'].strip()}"
    return Settings(
        goal=sub["goal"],
        instructions=instructions,
        end_states=end_states,
        robot_type=cfg["robot_type"],
        camera_keys=_camera_keys(cfg),
        history=int(cfg["history"]),
        interval_s=float(cfg["interval_s"]),
        latency_s=tuple(float(x) for x in cfg["latency_s"]),
        temperature=float(cfg["temperature"]),
        max_new_tokens=int(cfg["max_new_tokens"]),
        chat_template_kwargs=dict(cfg.get("chat_template_kwargs") or {}),
        system_prompt=system_prompt,
    )


def _camera_keys(cfg: dict) -> tuple[str, ...]:
    if cfg.get("camera_keys"):
        keys = tuple(cfg["camera_keys"])
    elif cfg.get("camera_key"):
        keys = (cfg["camera_key"],)
    else:
        raise ValueError("planner prompt needs camera_keys")
    if not keys or any(not isinstance(key, str) or not key for key in keys):
        raise ValueError(f"camera_keys must be non-empty observation keys, got {keys!r}")
    return keys


PROXY_ENV_VARS = ("all_proxy", "http_proxy", "https_proxy")


def _is_local_host(api_base: str) -> bool:
    host = urlparse(api_base).hostname or ""
    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback


@contextmanager
def _without_proxy_env(api_base: str):
    """Hide proxy variables while the HTTP client is built, for a planner on the LAN / this machine.

    The client reads them only at construction. A LAN server never needs a proxy, and a shell-wide
    ``all_proxy=socks://...`` (e.g. a Clash setup) even makes httpx refuse to start.
    """
    if not _is_local_host(api_base):
        yield
        return
    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.lower() in PROXY_ENV_VARS}
    try:
        yield
    finally:
        os.environ.update(saved)


def make_planner(settings: Settings, *, api_base: str = "http://localhost:8000/v1", model_id: str = "planner",
                 client=None, log_path: str | None = None, request_timeout_s: float = 60.0):
    """The deployment planner (``VlmPlanner``) configured from the settings.

    ``client=None`` builds the real OpenAI client; pass any object to only render prompts.
    Proxy environment variables are ignored when ``api_base`` is a private / loopback address.
    """
    from lerobot.rollout.planner import PlannerConfig, VlmPlanner

    cfg = PlannerConfig(
        backend="openai",
        model_id=model_id,
        api_base=api_base,
        auto_serve=False,
        request_timeout_s=request_timeout_s,
        request_max_retries=0,
        max_new_tokens=settings.max_new_tokens,
        temperature=settings.temperature,
        camera_key=settings.camera_keys[0],
        camera_keys=list(settings.camera_keys),
        chat_template_kwargs=settings.chat_template_kwargs or None,
        system_prompt=settings.system_prompt,
        instructions=list(settings.instructions),
        history=settings.history,
        log_path=log_path,
    )
    with _without_proxy_env(api_base):
        return VlmPlanner(cfg, settings.robot_type, None, client=client)


def subtask_query(goal: str, history: tuple = ()):
    from lerobot.inference import PolicyQuery, QueryKind

    return PolicyQuery(kind=QueryKind.NEXT_SUBTASK, text=goal, history=history)


def set_assessments(planner, assessments: list[dict]) -> None:
    """Replace the planner's remembered assessments ({"scene", "verdict"}, oldest first)."""
    planner._assessments = deque(assessments, maxlen=planner.config.history)


# ── closed loop (shared by eval_planner.py and run_real_planner.py) ──────────


@dataclass
class PlannerStep:
    """One planner query. ``kind`` is switch | hold | done | error."""

    kind: str
    task_before: str
    task: str
    reply: object  # the raw JSON reply, or None
    latency_s: float
    error: str | None = None
    epoch: int = 0  # PlannerSession.epoch when the query started


class PlannerSession:
    """The autosteer loop around a ``VlmPlanner``: current instruction plus (obs, applied command) history.

    ``query`` asks the planner; ``apply`` adopts the result, ``discard`` drops it. They are split so a
    live caller can drop a reply that arrives after the operator has stepped in. ``epoch`` changes on
    every reset, so a reply from before a reset is never applied.
    """

    def __init__(self, planner, settings: Settings, goal: str | None = None):
        self.planner, self.settings = planner, settings
        self.goal = goal or settings.goal
        self.epoch = 0
        self._raw: dict = {}
        generate = planner.client.generate_json

        def capture(*args, **kwargs):
            result = generate(*args, **kwargs)
            self._raw["reply"] = result[0] if result else None
            return result

        planner.client.generate_json = capture
        self.reset()

    def reset(self, task: str | None = None) -> None:
        """Forget history and assessments; the current instruction becomes ``task`` (default: the goal)."""
        self.epoch += 1
        self.history: deque = deque(maxlen=self.settings.history)
        self.planner._assessments.clear()
        self.task = task or self.goal

    def query(self, obs: dict) -> PlannerStep:
        before, epoch = self.task, self.epoch
        self._raw.clear()
        started = time.perf_counter()
        try:
            reply = self.planner(obs, subtask_query(self.goal, tuple(self.history)), before)
        except Exception as e:  # noqa: BLE001 - callers decide what an error means
            return PlannerStep("error", before, before, self._raw.get("reply"), time.perf_counter() - started,
                               f"{type(e).__name__}: {e}", epoch)
        latency = time.perf_counter() - started
        if reply.completed:
            return PlannerStep("done", before, before, self._raw.get("reply"), latency, epoch=epoch)
        kind = "switch" if reply.text != before else "hold"
        return PlannerStep(kind, before, reply.text, self._raw.get("reply"), latency, epoch=epoch)

    def apply(self, step: PlannerStep, obs: dict) -> None:
        if step.epoch == self.epoch and step.kind in ("switch", "hold"):
            self.task = step.task
            self.history.append((obs, step.task))

    def discard(self, step: PlannerStep) -> None:
        """Drop a reply: also forget the assessment the planner stored for it, so later ones stay aligned."""
        if step.epoch == self.epoch and step.kind != "error" and self.planner._assessments:
            self.planner._assessments.pop()


# ── dataset ────────────────────────────────────────────────────────────────


@dataclass
class Episode:
    index: int
    length: int
    labels: list[str]  # task text per frame
    clips: dict[str, tuple[Path, float]]


@dataclass
class DatasetIndex:
    root: Path
    fps: float
    episodes: dict[int, Episode]


def load_dataset(root: str | Path, camera_keys: str | tuple[str, ...]) -> DatasetIndex:
    root = Path(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    task_text = {int(row["task_index"]): str(text) for text, row in tasks.iterrows()}
    eps = pd.concat(
        [pd.read_parquet(p) for p in sorted((root / "meta" / "episodes").glob("*/*.parquet"))], ignore_index=True
    )
    data = pd.concat(
        [
            pd.read_parquet(p, columns=["episode_index", "frame_index", "task_index"])
            for p in sorted((root / "data").glob("*/*.parquet"))
        ],
        ignore_index=True,
    ).sort_values(["episode_index", "frame_index"])
    groups = {int(e): g["task_index"].to_numpy() for e, g in data.groupby("episode_index")}
    if isinstance(camera_keys, str):
        camera_keys = (camera_keys,)
    episodes = {}
    for r in eps.to_dict("records"):
        e = int(r["episode_index"])
        length = int(r["length"])
        task_idx = groups[e]
        if len(task_idx) != length:
            raise ValueError(f"episode {e}: {len(task_idx)} data rows but length {length}")
        clips = {}
        for camera_key in camera_keys:
            vk = f"videos/{camera_key}"
            clips[camera_key] = (
                root / info["video_path"].format(
                    video_key=camera_key,
                    chunk_index=int(r[f"{vk}/chunk_index"]),
                    file_index=int(r[f"{vk}/file_index"]),
                ),
                float(r[f"{vk}/from_timestamp"]),
            )
        episodes[e] = Episode(
            index=e, length=length, labels=[task_text[int(t)] for t in task_idx], clips=clips,
        )
    return DatasetIndex(root=root, fps=fps, episodes=episodes)


class EpisodeVideo:
    """Forward-only frame access for one episode inside a concatenated LeRobot mp4."""

    def __init__(self, ep: Episode, fps: float, camera_key: str | None = None):
        self.ep = ep
        self.fps = fps
        import av  # only the dataset tools decode video; the robot PC need not have PyAV

        if camera_key is None:
            camera_key = next(iter(ep.clips))
        video_path, from_ts = ep.clips[camera_key]
        self.from_ts = from_ts
        self.container = av.open(str(video_path))
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = "AUTO"
        self.tb = self.stream.time_base
        self.container.seek(max(0, int(self.from_ts / self.tb)), stream=self.stream, backward=True)
        self._frames = self.container.decode(self.stream)
        self._idx = -1
        self._frame = None

    def get(self, idx: int) -> np.ndarray:
        """RGB HxWx3 uint8 of episode frame ``idx``; indices must not decrease between calls."""
        if idx < self._idx:
            raise ValueError(f"frames must be read in order ({idx} < {self._idx})")
        while self._idx < idx:
            try:
                frame = next(self._frames)
            except StopIteration:
                raise ValueError(f"episode {self.ep.index}: video ended before frame {idx}") from None
            i = round((float(frame.pts * self.tb) - self.from_ts) * self.fps)
            if i < 0:
                continue
            self._idx, self._frame = i, frame
        if self._idx != idx:
            raise ValueError(f"episode {self.ep.index}: frame {idx} missing in video (next is {self._idx})")
        return self._frame.to_ndarray(format="rgb24")

    def close(self) -> None:
        self.container.close()


def deploy_flags(settings: Settings, api_base: str, model_id: str = "planner") -> list[str]:
    return [
        f"--autosteer_interval_s={settings.interval_s}",
        f"--planner.api_base={api_base}",
        f"--planner.model_id={model_id}",
        "--planner.auto_serve=false",
        f"--planner.history={settings.history}",
        f"--planner.camera_key={settings.camera_keys[0]}",
        f"--planner.camera_keys={json.dumps(list(settings.camera_keys))}",
        f"--planner.temperature={settings.temperature}",
        f"--planner.max_new_tokens={settings.max_new_tokens}",
        f"--planner.chat_template_kwargs='{json.dumps(settings.chat_template_kwargs)}'",
        f"--planner.instructions='{json.dumps(settings.instructions, ensure_ascii=False)}'",
        f"--planner.system_prompt='{settings.system_prompt}'",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", default=str(DEFAULT_PROMPT))
    ap.add_argument("--api-base", default="http://192.168.20.20:8000/v1")
    args = ap.parse_args()
    s = load_settings(args.prompt)
    print("goal:", s.goal)
    print("robot_type:", s.robot_type, "| cameras:", list(s.camera_keys), "| history:", s.history,
          "| interval_s:", s.interval_s)
    print("\n── system prompt ──\n" + s.system_prompt)
    print("\n── instructions ──")
    for i, t in enumerate(s.instructions):
        print(f"{i}: {t}")
    print("\n── deploy flags ──")
    print(" \\\n  ".join(deploy_flags(s, args.api_base)))


if __name__ == "__main__":
    main()
