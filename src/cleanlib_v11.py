# -*- coding: utf-8 -*-
"""clean-v1.1 坐标修复规则补丁。

只替换 `cleanlib._repair_coord`，其余清洗步骤与 v1.0 完全一致。

相对 v1.0 的修正：
  1. 窗口必须覆盖触发跳变的端点（单点窗口 [i] 或 [i+1]，整块窗口必须同时含 i 与 i+1）；
  2. 插值锚点跨度上限 `coord_anchor_span`（默认 60 s）+ 触发段 Δt 上限 `coord_max_dt`（默认 10 s），
     超过直接放弃（10–60 s 的"大跳"是航迹拼接缝，抹平就是伪造轨迹）；
  3. 两个锚点必须彼此靠近（`coord_anchor_dist`，默认 15 km），否则说明窗口跨在两条不同航段上；
  4. 锚点外侧相邻段速度必须正常（否则窗口只是把跳变分摊成斜坡，块外仍是错的）；
  5. 验收条件：修复后触发段速度必须 ≤ 阈值，两侧边界段 ≤ 1.05×阈值；否则不动点、打标跳过。

用法：`import cleanlib_v11 as C` 后调用 `C.clean_track(...)`。
"""
import numpy as np

import cleanlib as _base
from cleanlib import CFG, F_COORD_SPIKE, _seg_speed, _speed_thr, hav

CFG.update(coord_anchor_span=60.0, coord_block_max=15,
           coord_max_dt=10.0, coord_anchor_dist=15000.0)


def _repair_coord_v11(t, lon, lat, flags):
    """定位并插值修复坐标离群段（支持 1~15 个连续点被整体平移）。"""
    n = len(t)
    if n < 4:
        return lon, lat
    lon = np.asarray(lon, dtype=float).copy()
    lat = np.asarray(lat, dtype=float).copy()
    skipped = set()
    max_span = float(CFG["coord_anchor_span"])
    max_block = int(CFG["coord_block_max"])
    max_dt = float(CFG["coord_max_dt"])
    max_dist = float(CFG["coord_anchor_dist"])

    for _ in range(400):
        v = _seg_speed(t, lon, lat)
        thr = _speed_thr(v)
        cand = [int(j) for j in np.where(v > thr)[0] if j not in skipped]
        if not cand:
            break
        i = int(cand[0])
        if t[i + 1] - t[i] > max_dt:
            # 10–60 s 的"大跳"是航迹拼接缝（两条不同航段），抹平就是伪造轨迹
            skipped.update((i, i + 1))
            continue

        windows = []
        if i >= 1:
            windows.append((i, i))              # 只改左端点 i
        if i + 2 <= n - 1:
            windows.append((i + 1, i + 1))      # 只改右端点 i+1
        for L in range(2, max_block + 1):       # 整块平移：窗口同时覆盖 i 和 i+1
            for a in range(max(1, i - L + 2), i + 1):
                b = a + L - 1
                if b < i + 1 or b > n - 2:
                    continue
                windows.append((a, b))

        best = None
        for a, b in windows:
            t0, t1 = t[a - 1], t[b + 1]
            span = t1 - t0
            if span <= 0 or span > max_span:
                continue
            # 两个锚点必须彼此靠近：相隔十几公里说明窗口跨在两条航段上
            if hav(lon[a - 1], lat[a - 1], lon[b + 1], lat[b + 1]) > max_dist:
                continue
            f = (t[a:b + 1] - t0) / span
            plon = lon[a - 1] + (lon[b + 1] - lon[a - 1]) * f
            plat = lat[a - 1] + (lat[b + 1] - lat[a - 1]) * f

            nl, nb = lon.copy(), lat.copy()
            nl[a:b + 1] = plon
            nb[a:b + 1] = plat

            dt_l = t[a] - t[a - 1]
            dt_r = t[b + 1] - t[b]
            if dt_l <= 0 or dt_r <= 0:
                continue
            v_l = hav(nl[a - 1], nb[a - 1], nl[a], nb[a]) / dt_l
            v_r = hav(nl[b], nb[b], nl[b + 1], nb[b + 1]) / dt_r
            v_tr = hav(nl[i], nb[i], nl[i + 1], nb[i + 1]) / (t[i + 1] - t[i])

            # 锚点外侧相邻段必须正常，否则窗口只是把跳变分摊成斜坡（块外仍然错）
            if a >= 2:
                dtt = t[a - 1] - t[a - 2]
                if dtt <= 0 or hav(nl[a - 2], nb[a - 2], nl[a - 1], nb[a - 1]) / dtt > thr * 1.05:
                    continue
            if b + 2 <= n - 1:
                dtt = t[b + 2] - t[b + 1]
                if dtt <= 0 or hav(nl[b + 1], nb[b + 1], nl[b + 2], nb[b + 2]) / dtt > thr * 1.05:
                    continue

            if v_tr > thr:                     # 必须修掉触发它的跳变
                continue
            if v_l > thr * 1.05 or v_r > thr * 1.05:
                continue

            key = (b - a + 1, max(v_l, v_r))
            if best is None or key < best[0]:
                best = (key, a, b, plon, plat)

        if best is None:
            skipped.update((i, i + 1))
            continue

        _, a, b, plon, plat = best
        lon[a:b + 1] = plon
        lat[a:b + 1] = plat
        flags[a:b + 1] |= F_COORD_SPIKE

    return lon, lat


_base._repair_coord = _repair_coord_v11
clean_track = _base.clean_track
CFG = _base.CFG
