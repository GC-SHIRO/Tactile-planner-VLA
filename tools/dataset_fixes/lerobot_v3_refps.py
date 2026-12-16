"""把 LeRobot v3 数据集的 fps 从 OLD 改成 NEW（帧不变，只改时间轴）。

- 视频：-c copy 重封装，时间戳整数缩放（30fps 每帧 512 tick@1/15360 -> 21fps 每帧 1024 tick@1/21504），逐个校验后才替换
- data/*.parquet：timestamp = frame_index / NEW
- meta/episodes：videos/*/from|to_timestamp 按帧数重算，stats/timestamp/*（count 除外）乘 OLD/NEW
- meta/stats.json：timestamp 统计量乘 OLD/NEW
- meta/info.json：fps、video.fps
用法：python tools/dataset_fixes/lerobot_v3_refps.py <root>   （OLD/NEW 写死在脚本顶部，当前为 30 -> 21）
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

OLD, NEW = 30, 21
IN_TB, OUT_TB = 15360, 21504  # 每帧 512 tick -> 每帧 1024 tick
TICK_MUL = 2
SCALE = OLD / NEW

root = sys.argv[1]
os.chdir(root)
info = json.load(open("meta/info.json"))
assert info["fps"] == OLD, info["fps"]
vkeys = [k for k, v in info["features"].items() if v["dtype"] == "video"]


def run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def packet_pts(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts",
               "-of", "csv=p=0", path])
    return np.sort(np.array([int(x.strip(",")) for x in out.split() if x.strip(",")]))


def stream_info(path):
    out = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
               "stream=time_base,r_frame_rate", "-of", "csv=p=0", path]).strip()
    return out


# ---- 1. 视频：先全部转好并校验，再统一替换 -------------------------------------
videos = sorted(glob.glob("videos/**/*.mp4", recursive=True))
print(f"{len(videos)} videos", flush=True)
for i, src in enumerate(videos):
    tmp = src + ".tmp21"
    pts_in = packet_pts(src)
    assert stream_info(src) == f"30/1,1/{IN_TB}", (src, stream_info(src))
    assert (pts_in == np.arange(len(pts_in)) * (IN_TB // OLD)).all(), f"{src}: 输入时间戳不是整帧"
    run(["ffmpeg", "-v", "error", "-i", src, "-c", "copy", "-bsf:v",
         f"setts=pts=PTS*{TICK_MUL}:dts=DTS*{TICK_MUL}:duration=DURATION*{TICK_MUL}:time_base=1/{OUT_TB}",
         "-video_track_timescale", str(OUT_TB), "-f", "mp4", "-y", tmp])
    pts_out = packet_pts(tmp)
    assert len(pts_out) == len(pts_in), src
    assert (pts_out == np.arange(len(pts_out)) * (OUT_TB // NEW)).all(), f"{src}: 输出时间戳不对"
    assert stream_info(tmp) == f"{NEW}/1,1/{OUT_TB}", (tmp, stream_info(tmp))
    print(f"  [{i + 1}/{len(videos)}] ok {src} frames={len(pts_out)}", flush=True)
for src in videos:
    os.replace(src + ".tmp21", src)
print("videos replaced", flush=True)


def atomic_write(table, path):
    tmp = path + ".tmp"
    pq.write_table(table, tmp)
    os.replace(tmp, path)


# ---- 2. data parquet ---------------------------------------------------------
for path in sorted(glob.glob("data/**/*.parquet", recursive=True)):
    t = pq.read_table(path)
    fi = t.column("frame_index").to_numpy()
    old = t.column("timestamp").to_numpy()
    assert np.abs(old - (fi / OLD).astype(np.float32)).max() < 1e-5, path
    i = t.schema.get_field_index("timestamp")
    new = pa.array((fi / NEW).astype(np.float32), type=t.schema.field(i).type)
    atomic_write(t.set_column(i, t.schema.field(i), new), path)
    print("data", path, flush=True)

# ---- 3. meta/episodes --------------------------------------------------------
for path in sorted(glob.glob("meta/episodes/**/*.parquet", recursive=True)):
    t = pq.read_table(path)
    for name in list(t.column_names):
        i = t.schema.get_field_index(name)
        field = t.schema.field(i)
        if name.startswith("videos/") and name.endswith(("/from_timestamp", "/to_timestamp")):
            old = t.column(name).to_numpy()
            frames = np.round(old * OLD)
            assert np.abs(old * OLD - frames).max() < 1e-6, name
            t = t.set_column(i, field, pa.array(frames / NEW, type=field.type))
        elif name.startswith("stats/timestamp/") and not name.endswith("/count"):
            vals = [[x * SCALE for x in row] for row in t.column(name).to_pylist()]
            t = t.set_column(i, field, pa.array(vals, type=field.type))
    atomic_write(t, path)
    print("episodes", path, flush=True)

# ---- 4. stats.json -----------------------------------------------------------
stats = json.load(open("meta/stats.json"))
for k, v in stats["timestamp"].items():
    if k != "count":
        stats["timestamp"][k] = [x * SCALE for x in v]
with open("meta/stats.json.tmp", "w") as f:
    json.dump(stats, f, indent=4)
os.replace("meta/stats.json.tmp", "meta/stats.json")

# ---- 5. info.json ------------------------------------------------------------
info["fps"] = NEW
for k in vkeys:
    info["features"][k]["info"]["video.fps"] = NEW
with open("meta/info.json.tmp", "w") as f:
    json.dump(info, f, indent=4)
os.replace("meta/info.json.tmp", "meta/info.json")
print("done", flush=True)
