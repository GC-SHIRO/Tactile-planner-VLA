"""删除 LeRobot v3 数据集中某条 episode 的最后一帧（视频不动）。

用法：python tools/dataset_fixes/lerobot_v3_drop_last_frame.py <root> <episode_index>
- data parquet：删掉该帧，之后所有帧的全局 index 减 1
- meta/episodes：该 episode length-1、dataset_to_index-1；之后的 episode from/to index 各减 1；
  该 episode 各视频的 to_timestamp = from + length/fps（多出来的视频帧留在 mp4 里，不再被引用）；
  重算该 episode 的数值特征统计量，以及之后 episode 的 index 统计量（图像统计量不动）
- meta/stats.json：用 lerobot aggregate_stats 由各 episode 统计量重新汇总
- meta/info.json：total_frames-1
"""
import glob
import json
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot.datasets.compute_stats import aggregate_stats, get_feature_stats

root, EP = sys.argv[1], int(sys.argv[2])
os.chdir(root)
info = json.load(open("meta/info.json"))
fps = info["fps"]
feats = info["features"]
num_keys = [k for k, v in feats.items() if v["dtype"] not in ("video", "image", "string", "language")]
STATS = ["min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99"]

ep_files = sorted(glob.glob("meta/episodes/**/*.parquet", recursive=True))
data_files = sorted(glob.glob("data/**/*.parquet", recursive=True))
assert len(ep_files) == 1 and len(data_files) == 1, "脚本只处理单文件的情况"
ep_path, data_path = ep_files[0], data_files[0]

ep_tab = pq.read_table(ep_path)
eps = ep_tab.to_pandas()
data = pq.read_table(data_path)


def all_ep_stats(table):
    """从 arrow 表读出每条 episode 的统计量（嵌套 list -> ndarray，形状和写入时一致）。"""
    out = []
    for row in table.to_pylist():
        d = {}
        for c, v in row.items():
            if c.startswith("stats/"):
                feat, stat = c[6:c.rindex("/")], c[c.rindex("/") + 1:]
                d.setdefault(feat, {})[stat] = np.array(v)
        out.append(d)
    return out


def to_nested(x):
    return np.asarray(x).tolist()


def stats_close(a, b):
    for f in a:
        for s in a[f]:
            if not np.allclose(np.asarray(a[f][s], dtype=float), np.asarray(b[f][s], dtype=float), rtol=1e-6, atol=1e-9):
                return f"{f}/{s}"
    return None


# 0. 汇总方法自检：旧的 episode 统计量重新汇总应当等于现有 stats.json
old_global = json.load(open("meta/stats.json"))
agg_old = aggregate_stats(all_ep_stats(ep_tab))
diff = stats_close({k: v for k, v in agg_old.items() if k in old_global}, {k: old_global[k] for k in agg_old})
print("aggregate self-check:", "OK" if diff is None else f"MISMATCH at {diff}")
assert diff is None

row = eps.index[eps.episode_index == EP][0]
L = int(eps.at[row, "length"])
to_idx = int(eps.at[row, "dataset_to_index"])  # 被删帧的全局 index = to_idx - 1

# 1. data
ep_col = data.column("episode_index").to_numpy()
fi_col = data.column("frame_index").to_numpy()
idx_col = data.column("index").to_numpy()
drop = np.flatnonzero((ep_col == EP) & (fi_col == L - 1))
assert len(drop) == 1 and idx_col[drop[0]] == to_idx - 1, (drop, idx_col[drop])
keep = np.ones(len(idx_col), bool)
keep[drop] = False
data = data.filter(pa.array(keep))
i = data.schema.get_field_index("index")
new_idx = data.column("index").to_numpy()
new_idx = np.where(new_idx > to_idx - 1, new_idx - 1, new_idx)
assert (new_idx == np.arange(len(new_idx))).all(), "index 不连续"
data = data.set_column(i, data.schema.field(i), pa.array(new_idx, type=data.schema.field(i).type))

# 2. meta/episodes
eps.at[row, "length"] = L - 1
eps.at[row, "dataset_to_index"] = to_idx - 1
later = eps.episode_index > EP
eps.loc[later, "dataset_from_index"] -= 1
eps.loc[later, "dataset_to_index"] -= 1
for k, v in feats.items():
    if v["dtype"] == "video":
        p = f"videos/{k}/"
        eps.at[row, p + "to_timestamp"] = eps.at[row, p + "from_timestamp"] + (L - 1) / fps


def column_array(key, rows_mask):
    col = data.column(key).filter(pa.array(rows_mask))
    arr = np.array(col.to_pylist(), dtype=np.float64 if feats[key]["dtype"].startswith("float") else np.int64)
    return arr


ep_col = data.column("episode_index").to_numpy()
for r in eps.index:
    e = int(eps.at[r, "episode_index"])
    if e < EP:
        continue
    keys = num_keys if e == EP else ["index"]
    mask = ep_col == e
    for key in keys:
        arr = column_array(key, mask)
        st = get_feature_stats(arr, axis=0, keepdims=arr.ndim == 1)
        for s in STATS:
            eps.at[r, f"stats/{key}/{s}"] = to_nested(st[s])

new_ep_tab = pa.Table.from_pandas(eps, schema=ep_tab.schema, preserve_index=False)

# 3. stats.json
agg = aggregate_stats(all_ep_stats(new_ep_tab))
# 新表读回来的统计量必须和刚算的一致（确认嵌套 list 写回没出错）
chk = all_ep_stats(new_ep_tab)[int(row)]
for key in num_keys:
    st = chk[key]
    assert st["count"].tolist() == [L - 1], (key, st["count"])
new_global = dict(old_global)
for k, v in agg.items():
    new_global[k] = {s: to_nested(x) for s, x in v.items()}

# 4. 写入（全部算完再写）
def atomic_table(t, path):
    pq.write_table(t, path + ".tmp")
    os.replace(path + ".tmp", path)


def atomic_json(obj, path):
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=4)
    os.replace(path + ".tmp", path)


info["total_frames"] -= 1
atomic_table(data, data_path)
atomic_table(new_ep_tab, ep_path)
atomic_json(new_global, "meta/stats.json")
atomic_json(info, "meta/info.json")
print(f"done: ep{EP} length {L} -> {L - 1}, total_frames {info['total_frames']}")
