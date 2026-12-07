# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLEAN, OUT, STAGE1, MODEL_DIR
"""task2 特征库 v4：窗口符号序列 + 秒级台阶检测（spd thr=1.5, alt thr=40）"""
import pandas as pd, numpy as np, io, json, time, warnings
t0t = time.time()
df = pd.read_csv(str(CLEAN / "task2_tracks.csv"), dtype={"航迹编号": str})
df["t"] = pd.to_datetime(df["时间戳"], format="mixed", utc=True).astype("datetime64[ns, UTC]").astype("int64") / 1e9
df = df.sort_values(["航迹编号", "t"]).reset_index(drop=True)
print("rows:", len(df), "tracks:", df["航迹编号"].nunique(), flush=True)

def medfilt(a, k):
    """Median filter that keeps missing observations missing."""
    a = np.asarray(a, dtype=float)
    if len(a) < k:
        return a.copy()
    pad = k // 2
    a2 = np.concatenate([np.full(pad, a[0]), a, np.full(pad, a[-1])])
    w = np.lib.stride_tricks.sliding_window_view(a2, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmedian(w, axis=1)
    return out


def safe_median(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) else None


def safe_percentile(a, q):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, q)) if len(a) else None


def finite_or_none(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def sanitize_json(value):
    if isinstance(value, dict):
        return {k: sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return finite_or_none(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value

def robust_slope(t, s, k=5):
    t = np.asarray(t, dtype=float)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(t) & np.isfinite(s)
    if ok.sum() < 6:
        return 0.0
    m = medfilt(s, k)
    ok = np.isfinite(t) & np.isfinite(m)
    if ok.sum() < 2:
        return 0.0
    return float(np.polyfit(t[ok], m[ok], 1)[0])

def stepsig(t, s, thr, tol):
    """台阶检测：返回 jumps(带符号), plats(秒), levels"""
    t = np.asarray(t, dtype=float)
    s = np.asarray(s, dtype=float)
    ok = np.isfinite(t) & np.isfinite(s)
    t = t[ok]
    s = s[ok]
    if len(s) < 2:
        return [], []
    m = medfilt(s, 3)
    n = len(m)
    jumps, plats = [], []
    cur = m[0]; seg_len = 1; seg_t0 = t[0]
    i = 1
    while i < n:
        if abs(m[i] - cur) <= tol:
            seg_len += 1
            i += 1
        else:
            d = m[i] - cur
            if abs(d) >= thr and seg_len >= 1:
                jumps.append(d)
                plats.append(t[i] - seg_t0)
                cur = m[i]; seg_len = 1; seg_t0 = t[i]
            else:
                cur = m[i]; seg_len = 1; seg_t0 = t[i]
            i += 1
    plats.append(t[-1] - seg_t0)
    return jumps, plats

def plane_label(tr):
    if len(tr) < 2:
        return "直线", 0.0, 0.0
    med = float(np.median(np.abs(tr)))
    nz = tr[tr != 0]
    if len(nz) == 0:
        same = 0.5
    elif np.sum(np.sign(nz)) != 0:
        same = float(np.mean(np.sign(nz) == np.sign(np.sum(np.sign(nz)))))
    else:
        same = float(np.mean(nz >= 0))
    if med > 0.5 and same > 0.6:
        return "盘旋绕飞", med, same
    if med <= 0.12:
        return "直线", med, same
    return "巡航", med, same

def win_feat(t, lon, lat, alt, spd):
    out = {"n": len(t)}
    alt = np.asarray(alt, dtype=float)
    spd = np.asarray(spd, dtype=float)
    lo = medfilt(lon, 5); la = medfilt(lat, 5)
    dlon = np.diff(lo); dlat = np.diff(la)
    course = np.degrees(np.arctan2(dlon, dlat)) % 360.0
    dc = np.diff(course); dc = (dc + 180.0) % 360.0 - 180.0
    dtt = np.diff(t)[1:]
    tr = dc / np.maximum(dtt, 1e-6)
    pl, med, same = plane_label(tr)
    out["plane"] = pl; out["turnr_med"] = med; out["same_ratio"] = same
    kalt = robust_slope(t, alt)
    jalt, palt = stepsig(t, alt, 40.0, 15.0)
    if len(jalt) >= 2 and (np.median(palt) if palt else 0.0) >= 8.0:
        al = "阶梯型上升" if np.sum(jalt) > 0 else "阶梯型下降"
        ad = {"rate": kalt, "n": len(jalt), "mean_step": float(np.mean(np.abs(jalt))),
              "plat_med": float(np.median(palt)) if palt else 0.0,
              "std": float(np.std(jalt))}
    elif kalt > 0.8:
        al, ad = "爬升", {"rate": kalt}
    elif kalt < -0.8:
        al, ad = "下降", {"rate": kalt}
    else:
        al, ad = "保持", {"rate": kalt}
    out["alt_lab"] = al; out["alt_feat"] = ad
    kspd = robust_slope(t, spd)
    spd_ok = np.isfinite(t) & np.isfinite(spd)
    if spd_ok.sum() >= 2:
        kk, bb = np.polyfit(t[spd_ok], spd[spd_ok], 1)
        detrend = spd - (kk * t + bb)
    else:
        detrend = np.full_like(spd, np.nan)
    sc = np.where(detrend[1:] * detrend[:-1] < 0)[0]
    amp = safe_percentile(np.abs(detrend), 95)
    mm3 = medfilt(spd, 3)
    diffs = np.abs(np.diff(mm3))
    diffs = diffs[np.isfinite(diffs)]
    eq_frac = float(np.mean(diffs <= 0.3)) if len(diffs) else 1.0
    jspd, pspd = stepsig(t, spd, 1.5, 0.7)
    if len(sc) >= 3 and amp is not None and 2.0 <= amp <= 25.0 and abs(kspd) < 1.0 and eq_frac < 0.35:
        sl, sd = "周期波动", {"slope": float(kspd), "cycles": len(sc), "amp": amp}
    elif len(jspd) >= 2 and abs(kspd) < 2.0:
        sl = "阶梯型加速" if np.sum(jspd) > 0 else "阶梯型减速"
        sd = {"slope": float(kspd), "n": len(jspd), "mean_step": float(np.mean(np.abs(jspd))),
              "plat_med": float(np.median(pspd)) if pspd else 0.0,
              "plat_max": float(np.max(pspd)) if pspd else 0.0,
              "std": float(np.std(jspd))}
    elif kspd > 0.5:
        sl, sd = "加速", {"slope": float(kspd)}
    elif kspd < -0.5:
        sl, sd = "减速", {"slope": float(kspd)}
    else:
        sl, sd = "保持", {"slope": float(kspd)}
    out["spd_lab"] = sl; out["spd_feat"] = sd
    out["spd_med"] = safe_median(spd); out["alt_med"] = safe_median(alt)
    out["spd_p2"] = safe_percentile(spd, 2); out["spd_p98"] = safe_percentile(spd, 98)
    _med = safe_median(spd)
    if _med is None:
        out["spd_rng_rob"] = None
    else:
        _keep = np.isfinite(spd) & (np.abs(spd - _med) <= 25.0)
        p2 = safe_percentile(spd[_keep], 2)
        p98 = safe_percentile(spd[_keep], 98)
        out["spd_rng_rob"] = (p98 - p2) if _keep.sum() >= 5 and p2 is not None and p98 is not None else None
    out["alt_p2"] = safe_percentile(alt, 2); out["alt_p98"] = safe_percentile(alt, 98)
    return out

feats = []
for i, (tid, g) in enumerate(df.groupby("航迹编号", sort=True)):
    t = g["t"].to_numpy(); lon = g["经度"].to_numpy(); lat = g["纬度"].to_numpy()
    alt = g["高度"].to_numpy(); spd = g["速度"].to_numpy()
    whole = win_feat(t, lon, lat, alt, spd)
    kalt = robust_slope(t, alt); kspd = robust_slope(t, spd)
    approach = bool(
        kalt < -0.8
        and whole["alt_p2"] is not None
        and whole["alt_p98"] is not None
        and whole["spd_p98"] is not None
        and whole["alt_p2"] < 1000
        and 2000 < whole["alt_p98"] < 4000
        and whole["spd_p98"] < 120
    )
    rec = {"tid": tid, "whole": whole, "approach": approach,
           "alt_slope": float(kalt), "spd_slope": float(kspd)}
    jalt, palt = stepsig(t, alt, 40.0, 15.0)
    jspd, pspd = stepsig(t, spd, 1.5, 0.7)
    rec["alt_steps"] = {"signs": [1 if j > 0 else -1 for j in jalt], "sizes": [abs(j) for j in jalt], "plats": palt}
    rec["spd_steps"] = {"signs": [1 if j > 0 else -1 for j in jspd], "sizes": [abs(j) for j in jspd], "plats": pspd}
    dur = t[-1] - t[0]
    if dur > 0:
        wlen = max(20.0, dur / 36.0)
        nw = max(4, int(np.ceil(dur / wlen)))
        ws = []
        for j in range(nw):
            a = t[0] + j * wlen; b = t[0] + (j + 1) * wlen
            m = (t >= a - 1e-9) & (t <= b + 1e-9)
            if m.sum() >= 5:
                ws.append(win_feat(t[m], lon[m], lat[m], alt[m], spd[m]))
            else:
                ws.append(None)
        rec["ws"] = ws
    feats.append(rec)
    if (i + 1) % 500 == 0:
        print("done", i + 1, "%.0fs" % (time.time() - t0t), flush=True)

with io.open(str(OUT / "t2_feat.jsonl"), "w", encoding="utf-8") as f:
    for r in feats:
            f.write(json.dumps(sanitize_json(r), ensure_ascii=False, allow_nan=False) + "\n")
print("saved", len(feats), "tracks in %.0fs" % (time.time() - t0t))
