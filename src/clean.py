# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLEAN, OUT, STAGE1, MODEL_DIR
"""B01 数据清洗主程序（v1.1 窗口约束版）。
读：数据集原始目录（只读，stage1 或 stage2，由 B01_DATASET 指定）
写：CLEAN 目录（由 B01_CLEAN 指定；stage2 建议 D:\\B01\\data\\stage2\\clean）
与 clean_run.py 唯一区别：坐标修复使用 cleanlib_v11 的三条新规则。
"""
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import cleanlib_v11 as C
from cleanlib import FLAG_NAMES

BASE = str(STAGE1)
OUT = str(CLEAN.parent)   # 长表/清单写在这里（stage2 时为 data/stage2）
CDIR = str(CLEAN)         # clean 目录本身（由 B01_CLEAN 指定）
T0 = time.time()


def log(*a):
    print("[%6.1fs]" % (time.time() - T0), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iso_parse(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def iso_fmt(t):
    return datetime.fromtimestamp(float(t), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_jsonl(p):
    return [json.loads(l) for l in io.open(p, encoding="utf-8-sig") if l.strip()]


def flag_names(mask):
    return ",".join(n for bit, n in FLAG_NAMES if mask & bit)


os.makedirs(CDIR, exist_ok=True)
os.makedirs(os.path.join(OUT, "long"), exist_ok=True)

RAW = {
    "task1_segment": os.path.join(BASE, r"task1\01_segment_questions.jsonl"),
    "task1_region": os.path.join(BASE, r"task1\02_region_questions.jsonl"),
    "task2_retrieval": os.path.join(BASE, r"task2\01_retrieval_questions.jsonl"),
    "task2_tracks": os.path.join(BASE, r"task2\02_tracks.csv"),
}

# ---------------------------------------------------------------- 长表容器
pts_rows = []
track_rows = []
sample_rows = []
region_feats = []


def point_row(name, sid, tid, p, k, t_epoch, t_rel, raw_lon, raw_lat, raw_alt, raw_spd, raw_hdg):
    return (
        name, sid, tid, int(p["strand"]), k + 1,
        None if t_epoch is None else float(t_epoch), None if t_rel is None else float(t_rel),
        float(raw_lon), float(raw_lat), float(raw_alt), float(raw_spd),
        None if raw_hdg is None else float(raw_hdg),
        float(p["lon"][k]), float(p["lat"][k]), float(p["alt"][k]), float(p["spd"][k]),
        float(p["hdg_recalc"][k]),
        int(p["flags"][k]), flag_names(int(p["flags"][k])),
    )


# ---------------------------------------------------------------- task1
def clean_task1(name, path, kind):
    arr = load_jsonl(path)
    out_lines = []
    for x in arr:
        pts = x["航迹数据"]["点位序列"]
        t = np.array([p["时间戳"] for p in pts], float)
        lon = np.array([p["经度"] for p in pts], float)
        lat = np.array([p["纬度"] for p in pts], float)
        alt = np.array([p["高度"] for p in pts], float)
        spd = np.array([p["速度"] for p in pts], float)
        hdg = np.array([p["航向角"] for p in pts], float)
        res = C.clean_track(t, lon, lat, alt, spd, hdg)
        prim = res
        newpts = []
        for k in range(len(prim["t"])):
            newpts.append({
                "时间戳": round(float(prim["t"][k]), 3),
                "经度": round(float(prim["lon"][k]), 6),
                "纬度": round(float(prim["lat"][k]), 6),
                "高度": round(float(prim["alt"][k]), 1),
                "速度": round(float(prim["spd"][k]), 6),
                "航向角": round(float(hdg[int(prim["orig"][k])]), 2),
            })
        x["航迹数据"]["点位序列"] = newpts
        out_lines.append(json.dumps(x, ensure_ascii=False))
        sid = x["样本编号"]
        tid = x["航迹数据"]["航迹编号"]
        for p in prim["parts"]:
            for k in range(len(p["t"])):
                oi = int(p["orig"][k])
                pts_rows.append(point_row(name, sid, tid, p, k, None, float(p["t"][k]),
                                          lon[oi], lat[oi], alt[oi], spd[oi], hdg[oi]))
        s = res["stats"]
        track_rows.append((
            name, sid, tid, s["n_raw"], s["n_clean"], s["n_dropped"], s["n_strands"],
            float(prim["t"][0]), float(prim["t"][-1]), s["dur"],
            float(prim["alt"].min()), float(np.median(prim["alt"])), float(prim["alt"].max()),
            float(prim["spd"].min()), float(np.median(prim["spd"])), float(prim["spd"].max()),
            s["n_coord"], s["n_alt"], s["n_spd"], s["n_gap"], s["max_gap"],
            int(s["unsorted"]), int(s["split"]), s["n_dup_time"], s["n_dup_row"],
        ))
        lines = x["文本指令"].split("\n")
        stem = lines[0]
        opts = {}
        for ln in lines[1:]:
            m = re.match(r"^([A-D])[.、．]\s*(.+)$", ln.strip())
            if m:
                opts[m.group(1)] = m.group(2).strip()
        sample_rows.append((name, sid, tid, x["航迹数据"]["起始时间"], iso_parse(x["航迹数据"]["起始时间"]),
                            s["n_raw"], s["n_clean"], s["dur"], stem,
                            opts.get("A", ""), opts.get("B", ""), opts.get("C", ""), opts.get("D", ""),
                            len(x.get("区域", [])), None))
        for r in x.get("区域", []):
            region_feats.append({
                "type": "Feature",
                "properties": {"source": name, "sample_id": sid, "region_id": r["区域编号"]},
                "geometry": {"type": "Polygon", "coordinates": [r["坐标"] + [r["坐标"][0]]]},
            })
    return out_lines, arr


log("读取原始文件 + 计算哈希")
raw_meta = {}
for k, p in RAW.items():
    raw_meta[k] = {"path": p, "bytes": os.path.getsize(p), "sha256": sha256(p)}
log("哈希完成")

log("清洗 task1 分段题")
seg_lines, seg_raw = clean_task1("task1_segment", RAW["task1_segment"], "seg")
log("清洗 task1 区域题")
reg_lines, reg_raw = clean_task1("task1_region", RAW["task1_region"], "region")
log("task1 完成")

with io.open(os.path.join(CDIR, r"task1_segment.jsonl"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(seg_lines) + "\n")
with io.open(os.path.join(CDIR, r"task1_region.jsonl"), "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(reg_lines) + "\n")

# ---------------------------------------------------------------- task2 航迹库
log("读取 task2 航迹库")
rows = list(csv.reader(io.open(RAW["task2_tracks"], encoding="utf-8")))
header = rows[0]
body = rows[1:]
T = defaultdict(list)
miss = 0
for r in body:
    # stage2 航迹库存在高度/速度空单元格（README 约定按缺失处理、不插值）。
    # 这里直接剔除该点：占总量约 0.1%，避免 NaN 污染后续中值滤波/斜率计算。
    try:
        alt_v = float(r[4]); spd_v = float(r[5])
    except ValueError:
        miss += 1
        continue
    T[r[0]].append((iso_parse(r[1]), float(r[2]), float(r[3]), alt_v, spd_v))
if miss:
    log("剔除缺失高度/速度的点 %d 个" % miss)

log("清洗 %d 条航迹" % len(T))
out_rows = []
split_tracks = []
slow = 0
for tid in sorted(T):
    arr = sorted(T[tid])
    a = np.array(arr, float)
    t, lon, lat, alt, spd = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
    res = C.clean_track(t, lon, lat, alt, spd)
    prim = res
    for k in range(len(prim["t"])):
        out_rows.append((tid, iso_fmt(prim["t"][k]),
                         "%.6f" % prim["lon"][k], "%.6f" % prim["lat"][k],
                         "%.1f" % prim["alt"][k], "%.3f" % prim["spd"][k]))
    s = res["stats"]
    if s["split"]:
        split_tracks.append((tid, s["n_raw"], s["n_clean"], s["n_strands"]))
    for p in prim["parts"]:
        for k in range(len(p["t"])):
            oi = int(p["orig"][k])
            pts_rows.append(point_row("task2_tracks", "", tid, p, k, float(p["t"][k]), None,
                                      lon[oi], lat[oi], alt[oi], spd[oi], None))
    track_rows.append((
        "task2_tracks", "", tid, s["n_raw"], s["n_clean"], s["n_dropped"], s["n_strands"],
        float(prim["t"][0]), float(prim["t"][-1]), s["dur"],
        float(prim["alt"].min()), float(np.median(prim["alt"])), float(prim["alt"].max()),
        float(prim["spd"].min()), float(np.median(prim["spd"])), float(prim["spd"].max()),
        s["n_coord"], s["n_alt"], s["n_spd"], s["n_gap"], s["max_gap"],
        int(s["unsorted"]), int(s["split"]), s["n_dup_time"], s["n_dup_row"],
    ))
    slow += 1
    if slow % 200 == 0:
        log("  已清洗 %d/%d 条" % (slow, len(T)))

log("写入 task2_tracks.csv（%d 行）" % len(out_rows))
with io.open(os.path.join(CDIR, r"task2_tracks.csv"), "w", encoding="utf-8", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(header)
    w.writerows(out_rows)

# ---------------------------------------------------------------- 检索题元信息
ret = load_jsonl(RAW["task2_retrieval"])
for x in ret:
    sample_rows.append(("task2_retrieval", x["样本编号"], "", "", None,
                        0, 0, 0.0, x["文本查询"], "", "", "", "",
                        len(x.get("区域", [])), int(x["top_k"])))
    for r in x.get("区域", []):
        region_feats.append({
            "type": "Feature",
            "properties": {"source": "task2_retrieval", "sample_id": x["样本编号"], "region_id": r["区域编号"]},
            "geometry": {"type": "Polygon", "coordinates": [r["边界"] + [r["边界"][0]]]},
        })

# ---------------------------------------------------------------- 长表落盘
log("构建长表：%d 个点" % len(pts_rows))
import pandas as pd

cols_p = ["source", "sample_id", "traj_id", "strand", "seq", "t_epoch", "t_rel",
          "lon_raw", "lat_raw", "alt_raw", "spd_raw", "hdg_raw",
          "lon", "lat", "alt", "spd", "hdg_recalc", "flag_mask", "flags"]
pts = pd.DataFrame(pts_rows, columns=cols_p)
pts["t_utc"] = pd.to_datetime(pts["t_epoch"], unit="s", utc=True)
pts = pts[["source", "sample_id", "traj_id", "strand", "seq", "t_epoch", "t_utc", "t_rel",
           "lon_raw", "lat_raw", "alt_raw", "spd_raw", "hdg_raw",
           "lon", "lat", "alt", "spd", "hdg_recalc", "flag_mask", "flags"]]
pts.to_parquet(os.path.join(OUT, r"long\points.parquet"), index=False)

cols_t = ["source", "sample_id", "traj_id", "n_raw", "n_clean", "n_dropped", "n_strands",
          "t_start", "t_end", "duration_s", "alt_min", "alt_med", "alt_max",
          "spd_min", "spd_med", "spd_max", "n_coord_spike", "n_alt_spike", "n_spd_bad",
          "n_gap", "max_gap_s", "unsorted", "split", "n_dup_time", "n_dup_row"]
trk = pd.DataFrame(track_rows, columns=cols_t)
trk["n_flag"] = (trk.n_coord_spike + trk.n_alt_spike + trk.n_spd_bad)
trk["flag_rate"] = trk["n_flag"] / trk["n_raw"].clip(lower=1)
trk["quality"] = (1.0 - trk["flag_rate"]).round(4)
trk.to_parquet(os.path.join(OUT, r"long\tracks.parquet"), index=False)

cols_s = ["task", "sample_id", "traj_id", "t0_utc", "t0_epoch", "n_points_in", "n_points_out",
          "duration_s", "stem", "opt_A", "opt_B", "opt_C", "opt_D", "n_regions", "top_k"]
smp = pd.DataFrame(sample_rows, columns=cols_s)
smp.to_parquet(os.path.join(OUT, r"long\samples.parquet"), index=False)

with io.open(os.path.join(OUT, r"long\regions.geojson"), "w", encoding="utf-8") as f:
    json.dump({"type": "FeatureCollection",
               "features": region_feats}, f, ensure_ascii=False)

flag = pts[pts["flag_mask"] > 0]
flag.to_csv(os.path.join(CDIR, r"flagged_points.csv"), index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- manifest
manifest = {
    "dataset": str(STAGE1.name),
    "cleaned_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "rule_version": "clean-v1.1 (窗口约束版 A)",
    "parent_version": "clean-v1.0 (标准档 A)",
    "thresholds": {k: v for k, v in C.CFG.items()},
    "raw_files": raw_meta,
    "outputs": {},
    "counts": {
        "task1_segment": len(seg_lines), "task1_region": len(reg_lines),
        "task2_retrieval": len(ret), "task2_tracks": len(T),
        "points_rows": int(len(pts)), "flagged_rows": int(len(flag)),
        "split_tracks": len(split_tracks), "split_list": split_tracks,
    },
}
for rel in [r"clean\task1_segment.jsonl", r"clean\task1_region.jsonl", r"clean\task2_tracks.csv",
            r"clean\flagged_points.csv", r"long\points.parquet", r"long\tracks.parquet",
            r"long\samples.parquet", r"long\regions.geojson"]:
    # clean/* 落在 CDIR，long/* 落在 OUT
    p = os.path.join(CDIR, os.path.basename(rel)) if rel.startswith("clean") else os.path.join(OUT, rel)
    manifest["outputs"][rel] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
with io.open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

log("完成。split 航迹 %d 条；flagged %d 点" % (len(split_tracks), len(flag)))
print(json.dumps(manifest["counts"], ensure_ascii=False)[:500])
