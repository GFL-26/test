# -*- coding: utf-8 -*-
"""B01 数据清洗核心库：单航迹清洗、几何判定、标记位。"""
import numpy as np

R_EARTH = 6371008.8

F_DUP_ROW = 1
F_UNSORTED = 2
F_COORD_SPIKE = 4
F_ALT_SPIKE = 8
F_SPD_BAD = 16
F_DUP_TIME_DROP = 32
F_GAP_GT300 = 64
F_SECONDARY = 128

FLAG_NAMES = [
    (F_DUP_ROW, "dup_row"),
    (F_UNSORTED, "unsorted"),
    (F_COORD_SPIKE, "coord_spike"),
    (F_ALT_SPIKE, "alt_spike"),
    (F_SPD_BAD, "spd_bad"),
    (F_DUP_TIME_DROP, "dup_time_drop"),
    (F_GAP_GT300, "gap_gt300"),
    (F_SECONDARY, "secondary_strand"),
]

# ---- 阈值（集中管理，便于复核/调参）----
CFG = dict(
    coord_resid_m=5000.0,      # 相对前后点插值的残差阈值
    coord_speed=600.0,         # 或隐含速度阈值 m/s
    coord_ratio=3.0,           # 或"到该点距离 > 3×前后点间距"
    alt_min=-100.0,            # 合法高度下限（低空/地面目标可到 5m）
    alt_max=15000.0,
    alt_spike_m=1500.0,        # 相对邻点插值的高度残差
    spd_max=520.0,             # 合法速度上限（实测最大 469.7）
    spd_min_move=5.0,          # 速度为 0 但隐含速度大于该值 → 视为坏值
    gap_sec=300.0,             # 断档阈值
    split_min_jumps=3,         # 同航迹内 >50km/60s 跳变次数达到该值 → 拆分双序列
    split_dist_m=50000.0,
    split_dt_s=60.0,
    split_frac=0.30,           # 被判为尖峰的点占比超过该值 → 判为双序列交织并拆分
)


def hav(lon1, lat1, lon2, lat2):
    lon1 = np.asarray(lon1, dtype=float)
    lat1 = np.asarray(lat1, dtype=float)
    lon2 = np.asarray(lon2, dtype=float)
    lat2 = np.asarray(lat2, dtype=float)
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2.0) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2.0) ** 2)
    return 2.0 * R_EARTH * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def bearing(lon1, lat1, lon2, lat2):
    lon1 = np.radians(np.asarray(lon1, float))
    lat1 = np.radians(np.asarray(lat1, float))
    lon2 = np.radians(np.asarray(lon2, float))
    lat2 = np.radians(np.asarray(lat2, float))
    dl = lon2 - lon1
    y = np.sin(dl) * np.cos(lat2)
    x = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dl)
    return (np.degrees(np.arctan2(y, x)) + 360.0) % 360.0


def _fill(t, y, bad):
    """用非坏点的线性插值填补 bad 位置；坏点不足两个则原样返回。"""
    y = np.array(y, float, copy=True)
    good = ~bad & np.isfinite(y)
    if good.sum() >= 2 and (~good).any():
        y[~good] = np.interp(t[~good], t[good], y[good])
    return y


def _speed_thr(v):
    pos = v[v > 1.0]
    med = float(np.median(pos)) if len(pos) else 200.0
    return min(CFG["coord_speed"], max(150.0, 3.0 * med))


def _seg_speed(t, lon, lat):
    d = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
    dt = np.diff(t)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(dt > 0, d / np.where(dt > 0, dt, 1.0), 0.0)
    return v


def _repair_coord(t, lon, lat, flags):
    """定位并插值修复坐标离群段（支持 1~30 个连续点被整体平移的情况）。"""
    n = len(t)
    if n < 4:
        return lon, lat
    lon = lon.astype(float).copy()
    lat = lat.astype(float).copy()
    skipped = set()
    for _ in range(400):
        v = _seg_speed(t, lon, lat)
        thr = _speed_thr(v)
        cand = [int(j) for j in np.where(v > thr)[0] if j not in skipped]
        if not cand:
            break
        i = cand[0]
        if t[min(i + 1, n - 1)] - t[i] > 60.0:
            # 大间隔上的"速度过大"通常是时间轴异常，不动位置（避免伪造轨迹）
            skipped.add(i)
            skipped.add(min(i + 1, n - 1))
            continue
        best = None
        for a in range(max(1, i - 1), min(i + 2, n - 2) + 1):
            for b in range(max(a, i), min(a + 15, n - 2) + 1):
                t0, t1 = t[a - 1], t[b + 1]
                if t1 <= t0:
                    continue
                f = (t[a:b + 1] - t0) / (t1 - t0)
                plon = lon[a - 1] + (lon[b + 1] - lon[a - 1]) * f
                plat = lat[a - 1] + (lat[b + 1] - lat[a - 1]) * f
                dt1 = t[a] - t[a - 1]
                dt2 = t[b + 1] - t[b]
                if dt1 <= 0 or dt2 <= 0:
                    continue
                v1 = hav(lon[a - 1], lat[a - 1], plon[0], plat[0]) / dt1
                v2 = hav(plon[-1], plat[-1], lon[b + 1], lat[b + 1]) / dt2
                vmax = max(v1, v2)
                if vmax > thr * 1.05:
                    continue
                key = (b - a + 1, vmax)     # 优先"改动最少"的窗口
                if best is None or key < best[0]:
                    best = (key, a, b, plon, plat)
        if best is None:
            skipped.add(i)
            skipped.add(min(i + 1, n - 1))
            continue
        _, a, b, plon, plat = best
        lon[a:b + 1] = plon
        lat[a:b + 1] = plat
        flags[a:b + 1] |= F_COORD_SPIKE
    return lon, lat


def _alt_spikes(t, alt, alt_good):
    n = len(alt)
    bad = ~alt_good
    if n < 4:
        return bad
    dt1 = t[1:-1] - t[:-2]
    dt2 = t[2:] - t[1:-1]
    ok = (dt1 > 0) & (dt2 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(ok, dt1 / (dt1 + dt2), 0.5)
    pred = alt[:-2] + (alt[2:] - alt[:-2]) * f
    near = np.abs(alt[2:] - alt[:-2]) < 600.0     # 两侧一致 ⇒ 中间点若偏离就是尖峰
    bad[1:-1] |= ok & near & (np.abs(alt[1:-1] - pred) > CFG["alt_spike_m"])
    return bad


def _greedy_strands(t, lon, lat):
    """把时间重叠的多条序列按运动连续性拆开。"""
    n = len(t)
    strands = []
    last_t = []
    last_lon = []
    last_lat = []
    for i in range(n):
        best, best_cost = -1, float("inf")
        for s in range(len(strands)):
            dt = t[i] - last_t[s]
            if dt < -1e-6:
                continue
            d = float(hav(last_lon[s], last_lat[s], lon[i], lat[i]))
            lim = max(3000.0, 400.0 * max(dt, 0.0) + 1000.0)
            if d <= lim:
                cost = d / max(dt, 1e-3)
                if cost < best_cost:
                    best, best_cost = s, cost
        if best < 0:
            strands.append([i])
            last_t.append(t[i]); last_lon.append(lon[i]); last_lat.append(lat[i])
        else:
            strands[best].append(i)
            last_t[best] = t[i]; last_lon[best] = lon[i]; last_lat[best] = lat[i]
    return strands


def _clean_single(t, lon, lat, alt, spd):
    """单条（已保证物理连续）序列的清洗。返回清洗后数组、标记与保留点索引。"""
    n0 = len(t)
    keep_map = np.arange(n0)
    n = n0
    flags = np.zeros(n0, np.int32)

    # 1) 坐标离群（含 1~6 点的整体平移）
    lon, lat = _repair_coord(t, lon, lat, flags)

    # 2) 高度：越界 + 尖峰
    alt = np.asarray(alt, float)
    hard = ~np.isfinite(alt) | (alt < CFG["alt_min"]) | (alt > CFG["alt_max"])
    if hard.any():
        alt = _fill(t, alt, hard)
    soft = _alt_spikes(t, alt, np.ones(n, bool))
    soft &= ~hard
    if soft.any():
        alt = _fill(t, alt, soft)
    flags[hard | soft] |= F_ALT_SPIKE

    # 3) 速度：0 值但有运动、越界
    spd = np.asarray(spd, float)
    if n >= 2:
        d = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
        dt = np.diff(t)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(dt > 0, d / dt, 0.0)
        vv = np.empty(n)
        vv[0] = v[0] if n > 1 else 0.0
        vv[-1] = v[-1]
        if n > 2:
            vv[1:-1] = 0.5 * (v[:-1] + v[1:])
    else:
        vv = np.zeros(n)
    bad_spd = (~np.isfinite(spd)) | (spd > CFG["spd_max"])
    bad_spd |= (spd <= 0) & (vv > CFG["spd_min_move"])
    if bad_spd.any():
        flags[bad_spd] |= F_SPD_BAD
        spd = _fill(t, spd, bad_spd)

    # 4) 兜底：仍存在"物理不可能"的相邻跳变（dt 很小、位移巨大）时，剔除更离群的那个点
    for _ in range(20):
        n = len(t)
        if n < 5:
            break
        v = _seg_speed(t, lon, lat)
        dt = np.diff(t)
        bad = np.where((v > 1500.0) & (dt <= 10.0))[0]
        if len(bad) == 0:
            break
        i = int(bad[0])

        def dev_at(k):
            lo_i, hi_i = max(0, k - 2), min(n, k + 3)
            idx = [m for m in range(lo_i, hi_i) if m != k]
            if not idx:
                return 0.0
            mlon = float(np.median(lon[idx])); mlat = float(np.median(lat[idx]))
            return float(hav(lon[k], lat[k], mlon, mlat))

        j = i + 1 if dev_at(i + 1) >= dev_at(i) else i
        keep = np.ones(n, bool)
        keep[j] = False
        t, lon, lat, alt, spd, flags = t[keep], lon[keep], lat[keep], alt[keep], spd[keep], flags[keep]
        keep_map = keep_map[keep]

    # 5) 断档标记
    if n >= 2:
        gaps = np.diff(t)
        gap_idx = np.where(gaps > CFG["gap_sec"])[0]
        if len(gap_idx):
            flags[gap_idx + 1] |= F_GAP_GT300
    return t, lon, lat, alt, spd, flags, keep_map


def clean_track(t, lon, lat, alt, spd, hdg=None):
    """主入口。返回 dict：清洗后序列（可能只剩主序列）+ 标记 + 统计。"""
    t = np.asarray(t, float)
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    alt = np.asarray(alt, float)
    spd = np.asarray(spd, float)
    hdg = None if hdg is None else np.asarray(hdg, float)
    n_raw = len(t)
    order = np.lexsort((np.arange(n_raw), t))
    was_unsorted = bool(np.any(np.diff(t[order]) < 0))
    t, lon, lat, alt, spd = (a[order] for a in (t, lon, lat, alt, spd))
    if hdg is not None:
        hdg = hdg[order]
    orig = order.copy()

    # 完全重复行
    keep = np.ones(len(t), bool)
    if len(t) > 1:
        dup = ((np.diff(t) == 0) & (np.diff(lon) == 0) & (np.diff(lat) == 0)
               & (np.diff(alt) == 0) & (np.diff(spd) == 0))
        keep[1:] = ~dup
    n_dup = int((~keep).sum())
    t, lon, lat, alt, spd = (a[keep] for a in (t, lon, lat, alt, spd))
    if hdg is not None:
        hdg = hdg[keep]
    orig = orig[keep]

    # 检测"同刻两点相距较远"的重复时间戳（真实双序列的标志）
    dup_far = 0
    if len(t) > 1:
        same = np.diff(t) == 0
        if same.any():
            dd = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
            dup_far = int(np.sum(same & (dd > 2000.0)))
    jumps = 0
    if len(t) > 2:
        d = hav(lon[:-1], lat[:-1], lon[1:], lat[1:])
        dt = np.diff(t)
        jumps = int(np.sum((d > CFG["split_dist_m"]) & (dt < CFG["split_dt_s"])))

    if dup_far >= 3 and len(t) > 20:
        # 交织：按原始位置做运动连续性拆分
        strands = _greedy_strands(t, lon, lat)
        strands = [s for s in strands if len(s) >= 3] or strands
        parts = []
        for sid, ind in enumerate(strands):
            ind = np.asarray(ind, int)
            ind = ind[np.argsort(t[ind], kind="stable")]
            st, sl, sa, sh, ssp = t[ind], lon[ind], lat[ind], alt[ind], spd[ind]
            dup_in = 0
            if len(st) > 1:
                dd = np.zeros(len(st), bool)
                dd[1:] = np.diff(st) == 0
                if dd.any():
                    st, sl, sa, sh, ssp = st[~dd], sl[~dd], sa[~dd], sh[~dd], ssp[~dd]
                    ind = ind[~dd]
                    dup_in = int(dd.sum())
            c1, c2, c3, c4, c5, cf, ckeep = _clean_single(st, sl, sa, sh, ssp)
            if len(c1) >= 2:
                hd = bearing(c2[:-1], c3[:-1], c2[1:], c3[1:])
                hd = np.append(hd, hd[-1])
            else:
                hd = np.zeros(len(c1))
            parts.append(dict(t=c1, lon=c2, lat=c3, alt=c4, spd=c5, flags=cf, hdg_recalc=hd,
                              orig=orig[ind][ckeep], strand=sid, n_dup_time=dup_in))
        parts.sort(key=lambda p: (-len(p["t"]), p["t"][0] if len(p["t"]) else 0))
        split = True
    else:
        dd = np.zeros(len(t), bool)
        if len(t) > 1:
            dd[1:] = np.diff(t) == 0
        n_dupt = int(dd.sum())
        if n_dupt:
            t2, lon2, lat2, alt2, spd2, orig2 = (t[~dd], lon[~dd], lat[~dd], alt[~dd], spd[~dd], orig[~dd])
        else:
            t2, lon2, lat2, alt2, spd2, orig2 = t, lon, lat, alt, spd, orig
        tt, ll, aa, hh, ss, fl, fkeep = _clean_single(t2, lon2, lat2, alt2, spd2)
        if len(tt) >= 2:
            hd = bearing(ll[:-1], aa[:-1], ll[1:], aa[1:])
            hd = np.append(hd, hd[-1])
        else:
            hd = np.zeros(len(tt))
        parts = [dict(t=tt, lon=ll, lat=aa, alt=hh, spd=ss, flags=fl, hdg_recalc=hd,
                      orig=orig2[fkeep], strand=0, n_dup_time=n_dupt)]
        split = False

    # 主序列 = 点数最多（并列取最早开始）
    prim = parts[0]

    flags_all = np.zeros(n_raw, np.int32)
    if was_unsorted:
        flags_all[orig] |= F_UNSORTED
    for p in parts:
        flags_all[p["orig"]] |= p["flags"]
        if p is not prim:
            flags_all[p["orig"]] |= F_SECONDARY

    stats = dict(
        n_raw=n_raw, n_clean=len(prim["t"]), n_dropped=n_raw - len(prim["t"]),
        unsorted=was_unsorted, n_dup_row=n_dup,
        n_dup_time=int(sum(p["n_dup_time"] for p in parts)),
        jumps=jumps, split=split, n_strands=len(parts),
        secondary_points=int(sum(len(p["t"]) for p in parts[1:])),
        n_coord=int(np.sum((flags_all & F_COORD_SPIKE) > 0)),
        n_alt=int(np.sum((flags_all & F_ALT_SPIKE) > 0)),
        n_spd=int(np.sum((flags_all & F_SPD_BAD) > 0)),
        n_gap=int(np.sum((flags_all & F_GAP_GT300) > 0)),
        max_gap=float(np.max(np.diff(prim["t"]))) if len(prim["t"]) > 1 else 0.0,
        dur=float(prim["t"][-1] - prim["t"][0]) if len(prim["t"]) > 1 else 0.0,
    )
    prim["flags_all"] = flags_all
    prim["orig_index"] = prim["orig"]
    prim["parts"] = parts
    prim["stats"] = stats
    return prim


def point_in_poly(x, y, poly):
    """射线法，poly 为 [(lon,lat),...]；返回 bool 数组。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) if yj != yi else 1e-12) + xi)
        inside ^= cond
        j = i
    return inside


def densify(t, lon, lat, step=1.0, max_pts=200000):
    """按 step 秒线性加密，用于区域穿越判定。"""
    t = np.asarray(t, float)
    if len(t) < 2:
        return t.copy(), np.asarray(lon, float).copy(), np.asarray(lat, float).copy()
    dt = np.diff(t)
    reps = np.maximum(1, np.ceil(dt / step).astype(int))
    if reps.sum() + len(t) > max_pts:
        reps = np.maximum(1, np.floor(reps * max_pts / (reps.sum() + len(t))).astype(int))
    out_t, out_lon, out_lat = [t[:1]], [np.asarray(lon, float)[:1]], [np.asarray(lat, float)[:1]]
    for i in range(len(t) - 1):
        k = reps[i]
        if k <= 1:
            continue
        f = np.linspace(0, 1, k + 1)[1:]
        out_t.append(t[i] + dt[i] * f)
        out_lon.append(lon[i] + (lon[i + 1] - lon[i]) * f)
        out_lat.append(lat[i] + (lat[i + 1] - lat[i]) * f)
    return np.concatenate(out_t), np.concatenate(out_lon), np.concatenate(out_lat)

