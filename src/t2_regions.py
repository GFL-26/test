# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLEAN, OUT, STAGE1, MODEL_DIR
"""task2 区域经过矩阵（stage2 向量化版）。

stage2 航迹库为 15000 条 / 约 180 万点，逐题逐航迹调用 numpy 的写法会跑到数小时。
本版做法：
  1) 一次排序 + 预计算每条航迹的包围盒；
  2) 对每个区域先用「航迹包围盒 ∩ 区域包围盒」筛掉绝大多数航迹；
  3) 剩下候选航迹的点/线段拼接成数组，向量化做点在多边形内、线段与多边形边相交判定。
输出格式与原版一致：{样本编号: {区域字母: [航迹编号, ...]}}。
"""
import pandas as pd, numpy as np, io, json, time

t0t = time.time()
df = pd.read_csv(str(CLEAN / "task2_tracks.csv"), dtype={"航迹编号": str})
df["t"] = pd.to_datetime(df["时间戳"], format="mixed", utc=True).astype("int64") / 1e9
df = df.sort_values(["航迹编号", "t"]).reset_index(drop=True)
print("rows:", len(df), "tracks:", df["航迹编号"].nunique(), flush=True)

x = df["经度"].to_numpy(np.float64)
y = df["纬度"].to_numpy(np.float64)
tids_all = df["航迹编号"].to_numpy()

# ---- 航迹边界与逐点航迹下标 -------------------------------------------
uniq, first_idx = np.unique(tids_all, return_index=True)
order = np.argsort(first_idx)
uniq = uniq[order]
first_idx = first_idx[order]
starts = first_idx
ends = np.append(first_idx[1:], len(df))
counts = ends - starts
trk_idx = np.repeat(np.arange(len(uniq)), counts)

# ---- 每条航迹的包围盒（用于区域级粗筛）--------------------------------
xmin = np.minimum.reduceat(x, starts); xmax = np.maximum.reduceat(x, starts)
ymin = np.minimum.reduceat(y, starts); ymax = np.maximum.reduceat(y, starts)

# ---- 全局线段数组（同一航迹内相邻点）----------------------------------
seg_ok = trk_idx[:-1] == trk_idx[1:]
seg_trk = trk_idx[:-1][seg_ok]
sx0, sy0 = x[:-1][seg_ok], y[:-1][seg_ok]
sx1, sy1 = x[1:][seg_ok], y[1:][seg_ok]
sminx = np.minimum(sx0, sx1); smaxx = np.maximum(sx0, sx1)
sminy = np.minimum(sy0, sy1); smaxy = np.maximum(sy0, sy1)

qs = [json.loads(l) for l in io.open(str(STAGE1 / "task2" / "01_retrieval_questions.jsonl"), encoding="utf-8") if l.strip()]


def point_in_poly(xs, ys, P):
    """向量化射线法：返回每个点是否在多边形内。

    注意：水平边（yj == yi）不会与射线产生有效交点，直接跳过，
    既避免除零告警，也保证结果与逐点射线法一致。
    """
    inside = np.zeros(len(xs), dtype=bool)
    M = len(P)
    for i in range(M):
        xi, yi = P[i]; xj, yj = P[(i + 1) % M]
        if yj == yi:
            continue
        cond = ((yi > ys) != (yj > ys)) & (xs < (xj - xi) * (ys - yi) / (yj - yi) + xi)
        inside ^= cond
    return inside


def seg_cross_poly(ax, ay, bx, by, P):
    """向量化线段-多边形相交：返回每段是否与多边形边界相交。"""
    n = len(ax); M = len(P)
    cross = np.zeros(n, dtype=bool)
    for i in range(M):
        px, py = P[i]; qx, qy = P[(i + 1) % M]
        d1 = (qx - px) * (ay - py) - (qy - py) * (ax - px)
        d2 = (qx - px) * (by - py) - (qy - py) * (bx - px)
        d3 = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
        d4 = (bx - ax) * (qy - ay) - (by - ay) * (qx - ax)
        c1 = (d1 > 0) != (d2 > 0)
        c2 = (d3 > 0) != (d4 > 0)
        cross |= c1 & c2
    return cross


def region_letter(s):
    m = None
    import re as _re
    m = _re.search(r"([A-Za-z])\s*$", str(s).strip())
    return m.group(1).upper() if m else str(s).strip()


out = {}
for q in qs:
    sid = q["样本编号"]
    out[sid] = {}
    for z in q["区域"]:
        L = region_letter(z["区域编号"])
        P = np.array(z["边界"], float)
        if len(P) < 3:
            continue
        rxmin, rymin = P[:, 0].min(), P[:, 1].min()
        rxmax, rymax = P[:, 0].max(), P[:, 1].max()

        # 1) 航迹包围盒粗筛
        cand = (xmax >= rxmin) & (xmin <= rxmax) & (ymax >= rymin) & (ymin <= rymax)
        cand_ids = np.flatnonzero(cand)
        marked = np.zeros(len(uniq), dtype=bool)
        if len(cand_ids):
            cand_pts = np.flatnonzero(cand[trk_idx])
            px, py = x[cand_pts], y[cand_pts]
            in_bbox = (px >= rxmin) & (px <= rxmax) & (py >= rymin) & (py <= rymax)
            sel = cand_pts[in_bbox]
            if len(sel):
                pin = point_in_poly(x[sel], y[sel], P)
                if pin.any():
                    marked[np.unique(trk_idx[sel][pin])] = True

        # 2) 未命中的候选航迹再做线段穿越（仅取包围盒与区域相交的线段）
        need = cand_ids[~marked[cand_ids]]
        if len(need):
            need_mask = np.zeros(len(uniq), dtype=bool)
            need_mask[need] = True
            seg_sel = need_mask[seg_trk] & (smaxx >= rxmin) & (sminx <= rxmax) & \
                      (smaxy >= rymin) & (sminy <= rymax)
            idx = np.flatnonzero(seg_sel)
            if len(idx):
                cr = seg_cross_poly(sx0[idx], sy0[idx], sx1[idx], sy1[idx], P)
                if cr.any():
                    marked[np.unique(seg_trk[idx][cr])] = True

        out[sid][L] = uniq[marked].tolist()
    print(sid, {k: len(v) for k, v in out[sid].items()}, "%.0fs" % (time.time() - t0t), flush=True)

io.open(str(OUT / "t2_region_pass.json"), "w", encoding="utf-8").write(json.dumps(out, ensure_ascii=False))
print("saved in %.0fs" % (time.time() - t0t))
