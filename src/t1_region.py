# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLEAN, OUT, STAGE1, MODEL_DIR
"""task1 区域题求解器 v3：精确线段-多边形交点事件 + 多题型统一比对"""
import json, io, re
import numpy as np

RAW = str(CLEAN / "task1_region.jsonl")
arr = [json.loads(l) for l in io.open(RAW, encoding="utf-8") if l.strip()]
print("questions:", len(arr))

def parse_hms(s):
    s = re.sub(r"^\d+日", "", s.strip())
    m = re.match(r"(\d+)时(\d+)分([\d.]+)秒", s)
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None

def ray_point(x, y, poly):
    inside = False
    n = len(poly); j = n - 1
    for i in range(n):
        xi, yi = poly[i]; xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside

def exact_events(t, lon, lat, poly):
    """返回 intervals [(t_in,t_out)...], entries[], exits[]（插值精确时刻）"""
    poly = [tuple(map(float, p)) for p in poly]
    inside = ray_point(lon[0], lat[0], poly)
    cur_in = t[0] if inside else None
    intervals, entries, exits = [], [], []
    n = len(t)
    for i in range(n - 1):
        x0, y0 = lon[i], lat[i]; x1, y1 = lon[i + 1], lat[i + 1]
        dx, dy = x1 - x0, y1 - y0
        us = []
        for j in range(len(poly)):
            ax, ay = poly[j]; bx, by = poly[(j + 1) % len(poly)]
            ex, ey = bx - ax, by - ay
            denom = dx * ey - dy * ex
            if abs(denom) < 1e-15:
                continue
            u = ((ax - x0) * ey - (ay - y0) * ex) / denom
            if -1e-9 < u < 1 + 1e-9:
                v = ((ax - x0) * dy - (ay - y0) * dx) / denom
                if -1e-9 < v < 1 + 1e-9:
                    us.append(min(max(u, 0.0), 1.0))
        us = sorted(set(round(u, 12) for u in us))
        for u in us:
            tc = t[i] + u * (t[i + 1] - t[i])
            if inside:
                if cur_in is not None and tc - cur_in > 1e-6:
                    intervals.append((cur_in, tc)); exits.append(tc)
                cur_in = None; inside = False
            else:
                cur_in = tc; entries.append(tc); inside = True
    if cur_in is not None:
        intervals.append((cur_in, float(t[-1])))
    return intervals, entries, exits

def window_stats(intervals, entries, exits, T1, T2):
    eps = 0.01
    ent_w = [e for e in entries if T1 - eps <= e <= T2 + eps]
    ext_w = [x for x in exits if T1 - eps <= x <= T2 + eps]
    visited = any((a < T2 + eps and b > T1 - eps) for a, b in intervals)
    dwell = sum(max(0.0, min(b, T2) - max(a, T1)) for a, b in intervals)
    return {"entries": sorted(ent_w), "exits": sorted(ext_w),
            "visited": visited, "dwell": round(dwell, 2), "count": len(ent_w)}

def parse_block(seg):
    """单区域块的声明解析；返回 dict，键值 None 表示未声明"""
    out = {}
    if "到访过该区域" in seg or "有区域内活动" in seg:
        out["visited"] = True
    elif "未到访该区域" in seg or "无区域内活动" in seg:
        out["visited"] = False
    else:
        out["visited"] = None
    e = re.search(r"在([0-9日时秒分、.]+?)(?:从区外)?进入", seg)
    if e:
        out["entries"] = [parse_hms(x) for x in e.group(1).split("、")]
    elif "进入时刻为" in seg:
        e = re.search(r"进入时刻为([0-9日时秒分、.]+)", seg)
        out["entries"] = [parse_hms(x) for x in e.group(1).split("、")] if e else []
    elif "没有从区外进入事件" in seg or "未发生新的进入" in seg:
        out["entries"] = []
    x = re.search(r"离开时刻为([0-9日时秒分、.]+)", seg)
    if x:
        out["exits"] = [parse_hms(v) for v in x.group(1).split("、")]
    elif "未发生离开事件" in seg:
        out["exits"] = []
    d = re.search(r"累计停留([\d.]+)秒", seg) or re.search(r"总时长为([\d.]+)秒", seg)
    if d:
        out["dwell"] = round(float(d.group(1)), 2)
    c = re.search(r"从区外进入(\d+)次", seg)
    if c:
        out["count"] = int(c.group(1))
    return out

def parse_option(opt_text):
    """返回 {letter: block_claims}, order(list or None)"""
    info = {}
    for m in re.finditer(r"区域([a-i])：", opt_text):
        i = m.end()
        seg = opt_text[i:]
        nxt = re.search(r"区域[a-i]：|区域进入顺序", seg)
        if nxt:
            seg = seg[:nxt.start()]
        info[m.group(1)] = parse_block(seg)
    om = re.search(r"区域进入顺序为(.+?)。", opt_text)
    if om:
        order = re.findall(r"[a-i]", om.group(1))
    elif "无进入顺序" in opt_text:
        order = []
    else:
        order = None
    return info, order

def split_opts(text):
    opts = {}
    for om_ in re.finditer(r"(?<![a-z])([A-D])\.\s", text):
        i = om_.end()
        j = re.search(r"(?<![a-z])[A-D]\.\s", text[i:])
        seg = text[i:i + j.start()] if j else text[i:]
        opts[om_.group(1)] = seg
    return opts

def start_sod(iso):
    t = iso.split("T")[1]
    return int(t[:2]) * 3600 + int(t[3:5]) * 60 + int(t[6:8])

def rel(v, sod0):
    if v is None:
        return None
    r = v - sod0
    if r < -3600:
        r += 86400
    return r

def match_times(a, b, tol=0.55):
    if len(a) != len(b):
        return False
    for x, y in zip(sorted(a), sorted(b)):
        if abs(x - y) > tol:
            return False
    return True

results, detail = [], []
for r in arr:
    sid = r["样本编号"]
    text = r["文本指令"]
    pts = r["航迹数据"]["点位序列"]
    t = np.array([p["时间戳"] for p in pts], float)
    lon = np.array([p["经度"] for p in pts], float)
    lat = np.array([p["纬度"] for p in pts], float)
    sod0 = start_sod(r["航迹数据"]["起始时间"])
    regs = {z["区域编号"]: z["坐标"] for z in r["区域"]}
    letters = [z["区域编号"] for z in r["区域"]]
    opts = split_opts(text)
    mwin = re.search(r"相对时刻([\d.]+)至([\d.]+)秒", text)
    if mwin:
        T1, T2 = float(mwin.group(1)), float(mwin.group(2))
    else:
        T1, T2 = 0.0, float(t[-1])
    mpos = re.search(r"在相对时刻([\d.]+)秒，目标位于", text) or \
           re.search(r"请判断相对时刻([\d.]+)秒时，目标与", text)
    if mpos:
        # 位置判定题
        tq = float(mpos.group(1))
        x0 = float(np.interp(tq, t, lon)); y0 = float(np.interp(tq, t, lat))
        ins = [L for L in letters if ray_point(x0, y0, regs[L])]
        best, best_note = None, ""
        for letter, seg in opts.items():
            if "不在任何" in seg:
                claim = []
            else:
                m = re.search(r"位于区域(.+?)内", seg)
                claim = re.findall(r"[a-i]", m.group(1)) if m else None
            if claim is not None and sorted(claim) == sorted(ins):
                best, best_note = letter, f"t={tq:.1f} ins={ins}"
                break
        results.append((sid, best, 10))
        detail.append(f"{sid} [pos] -> {best} (score 10) {best_note}")
        continue
    # 事件题
    my = {}
    for L in letters:
        intervals, entries, exits = exact_events(t, lon, lat, regs[L])
        my[L] = window_stats(intervals, entries, exits, T1, T2)
    evs = []
    for L in letters:
        for e in my[L]["entries"]:
            evs.append((e, L))
    evs.sort(key=lambda z: (round(z[0], 2), letters.index(z[1])))
    my_order = "".join(x[1] for x in evs)
    oinfos = {letter: parse_option(seg) for letter, seg in opts.items()}
    union = set()
    for _, oorder in oinfos.values():
        if oorder:
            union |= set(oorder)
    my_f = "".join(x for x in my_order if x in union) if union else ""
    best, best_score, best_claims, best_note = None, -1, 0, ""
    for letter, seg in opts.items():
        oinfo, oorder = oinfos[letter]
        score, nclaims, notes = 0, 0, []
        for L in letters:
            o_ = oinfo.get(L)
            if o_ is None:
                continue
            m_ = my[L]
            for k in ("visited", "entries", "exits", "dwell", "count"):
                ov = o_.get(k)
                if ov is None:
                    continue
                nclaims += 1
                if k == "entries":
                    oe = [rel(v, sod0) for v in ov if v is not None]
                    if match_times(oe, m_["entries"]):
                        score += 1
                    else:
                        notes.append(f"{L}.{k} opt={sorted(oe)} my={m_['entries']}")
                elif k == "exits":
                    oe = [rel(v, sod0) for v in ov if v is not None]
                    if match_times(oe, m_["exits"]):
                        score += 1
                    else:
                        notes.append(f"{L}.{k} opt={sorted(oe)} my={m_['exits']}")
                elif k == "dwell":
                    if abs(ov - m_["dwell"]) <= 0.55:
                        score += 1
                    else:
                        notes.append(f"{L}.{k} opt={ov} my={m_['dwell']}")
                elif k == "count":
                    if ov == m_["count"]:
                        score += 1
                    else:
                        notes.append(f"{L}.{k} opt={ov} my={m_['count']}")
                elif k == "visited":
                    if ov == m_["visited"]:
                        score += 1
                    else:
                        notes.append(f"{L}.{k} opt={ov} my={m_['visited']}")
        if oorder is not None:
            nclaims += 1
            if "".join(oorder) == my_f:
                score += 2
            else:
                notes.append(f"order opt={oorder} my={my_f}")
        if score > best_score or (score == best_score and nclaims > best_claims):
            best, best_score, best_claims, best_note = letter, score, nclaims, ";".join(notes[:4])
    results.append((sid, best, best_score))
    detail.append(f"{sid} [win {T1:.1f}-{T2:.1f}] -> {best} (score {best_score}, claims {best_claims}) {best_note} | my_order={my_order}")

with io.open(str(OUT / "t1_region_answers.jsonl"), "w", encoding="utf-8", newline="\n") as f:
    for sid, ans, sc in results:
        f.write(json.dumps({"样本编号": sid, "结果": ans}, ensure_ascii=False) + "\n")
io.open(str(OUT / "region_solve_out.txt"), "w", encoding="utf-8").write("\n".join(detail))
scores = [sc for _, _, sc in results]
print("scores:", scores)
print("low:", [(s, a, sc) for s, a, sc in results if sc < 3])
