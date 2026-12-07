# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLEAN, OUT, STAGE1, MODEL_DIR
"""task1 分段题求解器 v2（stage2 叙述型选项）。

stage2 的选项是“带时间/高度/速度/方向/事件的长句描述”，v1 直接把这些长句当阶段标签查表，
导致四个选项全部 0 分。v2 做三件事：
  1. 阶段词映射：把“航路爬升/平飞巡航/进近/接地…”映射到 滑行/起飞/爬升/巡航/下降/进近/着陆；
  2. 数值断言核验：解析选项里的时间区间、速度区间、高度、距离、方向、事件，逐条与航迹比对，
     作为主得分（没有可核验断言的选项才会落到 0 分）；
  3. 平局打破：DP 阶段分相同/接近时，用“数值断言得分 → 阶段序列相似度 → 高度变化率/速度区间/航向变化”依次比较。
"""
import json, io, re, math
import numpy as np

P = str(CLEAN / "task1_segment.jsonl")

PLANE = {"直线飞行", "巡航", "跑道巡逻", "盘旋绕飞", "八字绕飞", "往返巡航", "滑行", "起飞"}
ALT = {"爬升", "下降", "巡航保持", "阶梯型上升", "阶梯型下降", "高度周期波动"}
SPD = {"加速", "减速", "速度保持", "阶梯型加速", "阶梯型减速", "速度周期波动"}
EXT = {"进近", "着陆"}

# 阶段词 → 内部标签（长词优先，避免“航路爬升”先命中“爬升”以外的词）
STAGE_SYN = [
    ("着陆", ["着陆", "落地", "接地", "拉平"]),
    ("进近", ["进近", "五边"]),
    ("滑行", ["滑行", "滑跑", "地面滑行", "地面往返"]),
    ("起飞", ["起飞", "离地", "升空"]),
    ("阶梯型上升", ["阶梯型上升", "阶梯上升"]),
    ("阶梯型下降", ["阶梯型下降", "阶梯下降"]),
    ("高度周期波动", ["高度周期波动", "高度上下波动", "高度波动"]),
    ("巡航保持", ["巡航保持", "高度保持", "高度稳定", "定高"]),
    ("爬升", ["航路爬升", "持续爬升", "爬升", "上升", "爬高", "高度上升", "高度增加"]),
    ("下降", ["航路下降", "持续下降", "下降", "下高", "高度下降", "高度降低"]),
    ("巡航", ["航路巡航", "平飞巡航", "巡航", "平飞"]),
    ("盘旋绕飞", ["盘旋", "绕飞", "盘旋机动"]),
    ("八字绕飞", ["8字", "八字"]),
    ("加速", ["加速", "速度增大", "速度增加", "速度上升"]),
    ("减速", ["减速", "速度减小", "速度降低", "速度下降"]),
    ("速度保持", ["速度保持", "速度稳定", "匀速", "速度不变"]),
    ("速度周期波动", ["速度周期波动", "速度反复波动", "速度波动"]),
]


def unwrap(h):
    h = np.asarray(h, float)
    out = np.empty_like(h)
    out[0] = h[0]
    for i in range(1, len(h)):
        d = h[i] - h[i - 1]
        d = (d + 180) % 360 - 180
        out[i] = out[i - 1] + d
    return out


def clip(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


# 内部标签全集（含 stage1 的联合标签），用于箭头型选项的精确切分
ALL_LABELS = sorted(set(PLANE) | set(ALT) | set(SPD) | set(EXT) | {
    "加速平飞", "减速平飞", "定速直线下降", "定速直线爬升", "定速盘旋下降",
    "定速盘旋爬升", "定高定速跑道巡逻", "定高定速八字绕飞", "减速爬升",
}, key=len, reverse=True)


def label_of(fragment):
    """把选项片段映射到内部阶段标签：先精确/包含匹配，再走同义词表。"""
    f = fragment.strip()
    if not f:
        return None
    for L in ALL_LABELS:
        if f == L:
            return L
    for L in ALL_LABELS:
        if L in f:
            return L
    for kw, syns in STAGE_SYN:
        if any(s in f for s in syns):
            return kw
    return None


# stage2 纯标签型选项的分隔符：箭头/破折号（含全角）以及“阶段1：”前缀
SEP = re.compile(r"[→\-—－–>＞]+|阶段\s*\d+\s*[：:．.、，,]")


def parse_options(text):
    """返回 {letter: [stage_labels]}，同时兼容箭头型（标签序列）和叙述型长句。

    stage2 的选项有两种：
      A) 纯标签序列：“盘旋绕飞—八字绕飞—直线飞行”“阶段1：爬升；阶段2：下降”
      B) 叙述长句：“17时00分至17时06分速度平稳维持在240~249 m/s…”
    这里先按分隔符切段并逐段映射标签；只有“大部分片段都能映射成阶段词”时才认定为 A 型，
    否则回退到按出现位置抽阶段词，避免把叙述句里的连字符误当分隔符。
    """
    opts = {}
    lines = [l.strip() for l in text.replace("\r", "").split("\n") if l.strip()]
    for ln in lines:
        m = re.match(r"^([A-D])[\.、．:：]\s*(.*)$", ln)
        if not m:
            continue
        L, body = m.group(1), m.group(2)
        # 1) 纯标签型：切段 → 映射阶段词
        frags = [x.strip() for x in SEP.split(body) if x and x.strip()]
        seq = [label_of(x) for x in frags]
        mapped = [x for x in seq if x]
        if len(frags) >= 2 and len(mapped) >= 2 and len(mapped) >= 0.6 * len(frags):
            opts[L] = mapped
            continue
        # 2) 叙述型：先按出现位置收集“完整标签词”（直线飞行/跑道巡逻等），再补充同义词
        #    这里用 finditer 收集“全部出现位置”：同一句里“往返巡航 … 最后巡航”的第二个“巡航”
        #    此前会被 find 只取首处而漏掉，导致阶段序列被压短、四个选项退化成同一个序列。
        hits = []
        for lab in ALL_LABELS:                    # ALL_LABELS 已按长度降序，长词优先
            for mm in re.finditer(re.escape(lab), body):
                hits.append((mm.start(), lab))
        for kw, syns in STAGE_SYN:
            for syn in syns:
                for mm in re.finditer(re.escape(syn), body):
                    hits.append((mm.start(), kw))
        hits.sort(key=lambda x: (x[0], -len(x[1])))
        labels, used = [], []
        for p, lab in hits:
            span = (p, p + len(lab))
            # 去掉位置重叠的短词（例：“往返巡航”命中后不再单独记“巡航”）
            if any(not (span[1] <= a or span[0] >= b) for a, b in used):
                continue
            # 同义重复合并：同名阶段若与上一个位置相邻（<6 字）视为同一次描述；
            # 但句尾再次出现的同名阶段（如“先巡航…最后巡航”）要保留，否则序列会被压短。
            if labels and labels[-1][1] == lab and p - labels[-1][0] < 6:
                used.append(span)
                continue
            used.append(span)
            labels.append((p, lab))
        labels.sort()
        opts[L] = [x for _, x in labels]
    return opts


def windows(t, K):
    n = len(t); out = []; a = 0
    while a < n:
        b = min(a + K - 1, n - 1)
        if b - a < 1 and out:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
        if b >= n - 1: break
        a = b + 1
    return out


def feat(pts, t, lon, lat, alt, spd, hu, a, b):
    seg = slice(a, b + 1)
    dt = np.diff(t[seg]); dh = np.diff(hu[seg])
    tot = float(np.sum(np.abs(dh))); sgn = float(hu[b] - hu[a])
    cons = abs(sgn) / max(tot, 1e-9)
    turnr = float(np.mean(np.abs(dh) / np.maximum(dt, 1e-9)))
    h180 = hu[seg] % 180.0
    sd180 = math.degrees(float(np.std(np.deg2rad(h180 * 2)))) / 2
    s = np.sign(dh); s = s[s != 0]
    nsign_h = int(np.sum(np.diff(s) != 0)) if len(s) > 1 else 0
    latm = math.radians(float(np.mean(lat[seg])))
    x = (lon[seg] - lon[a]) * 111320.0 * math.cos(latm)
    y = (lat[seg] - lat[a]) * 111320.0
    path = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
    net = float(math.hypot(x[-1], y[-1]))
    strr = net / path if path > 0 else 0
    r = np.diff(alt[seg]) / np.maximum(dt, 1e-9)
    rate = float(np.median(r)); alt_net = float(alt[b] - alt[a])
    tv_alt = float(np.sum(np.abs(np.diff(alt[seg]))))
    lvl = float(np.mean(np.abs(r) < 3)); clf = float(np.mean(r > 2)); dsf = float(np.mean(r < -2))
    s = np.sign(r); s = s[s != 0]
    nsign_r = int(np.sum(np.diff(s) != 0)) if len(s) > 1 else 0
    ac = np.diff(spd[seg]) / np.maximum(dt, 1e-9)
    acc = float(np.median(ac)); spd_net = float(spd[b] - spd[a])
    tv_spd = float(np.sum(np.abs(np.diff(spd[seg]))))
    kpf = float(np.mean(np.abs(ac) < 0.3)); upf = float(np.mean(ac > 0.2)); dnf = float(np.mean(ac < -0.2))
    s = np.sign(ac); s = s[s != 0]
    nsign_a = int(np.sum(np.diff(s) != 0)) if len(s) > 1 else 0
    spdm = float(np.mean(spd[seg]))
    return dict(turnr=turnr, sd180=sd180, str=strr, sgn=sgn, cons=cons,
                nsign_h=nsign_h, spd=spdm, rate=rate, alt_net=alt_net, alt_med=float(np.median(alt[seg])),
                tv_alt=tv_alt, lvl=lvl, clf=clf, dsf=dsf, nsign_r=nsign_r,
                acc=acc, spd_net=spd_net, tv_spd=tv_spd, kpf=kpf, upf=upf,
                dnf=dnf, nsign_a=nsign_a, path=path, net=net)


def scores(f, alt_scale=4.0, spd_scale=0.4, alt_tv=300.0, spd_tv=12.0):
    """窗口 → 各阶段得分 0..1。

    stage2 的航迹机动幅度普遍很小（高度变化率常 <1 m/s、速度斜率常 <0.4 m/s²），
    若沿用固定阈值，“爬升/下降/加速/减速”会全部判成 0，四个选项因此同分。
    这里引入按航迹自身分位数得到的尺度（alt_scale/spd_scale/alt_tv/spd_tv），
    把“方向”判断变成相对该航迹的强弱判断；再用 cons（净变化/总变化）抑制噪声型漂移。
    """
    s = {}
    tr, sd, st, cs = f["turnr"], f["sd180"], f["str"], f["cons"]
    rate, acc, spd = f["rate"], f["acc"], f["spd"]
    # 方向一致性：净变化占总变化的比例；抖动型数据该值很小
    alt_cons = abs(f["alt_net"]) / max(f["tv_alt"], 1e-9)
    spd_cons = abs(f["spd_net"]) / max(f["tv_spd"], 1e-9)
    s["直线飞行"] = clip(1 - tr / 0.15) ** 2 * clip(1 - sd / 12)
    s["巡航"] = clip(1 - tr / 0.45) * (0.3 + 0.7 * clip(1 - abs(rate) / 8)) * (0.25 + 0.75 * clip(tr / 0.15))
    s["盘旋绕飞"] = clip((tr - 0.10) / 0.35) * (0.5 + 0.5 * cs) * (0.55 + 0.45 * clip(abs(rate) / 10))
    s["八字绕飞"] = clip((tr - 0.4) / 0.9) * (1 - cs) * (0.7 + 0.3 * clip(f["nsign_h"] / 3))
    s["跑道巡逻"] = clip((tr - 0.25) / 0.7) * (0.5 + 0.5 * cs) * clip((st - 0.15) / 0.4)
    s["往返巡航"] = clip(1 - sd / 25) * (0.5 + 0.5 * clip(tr / 0.3)) * clip((st - 0.55) / 0.4)
    s["滑行"] = clip(1 - spd / 15)
    s["起飞"] = clip(acc / 0.8) * clip(rate / 2) * clip(1 - spd / 100)
    # 高度方向：相对尺度 + 方向一致性
    s["爬升"] = clip(rate / alt_scale) * clip(alt_cons / 0.5)
    s["下降"] = clip(-rate / alt_scale) * clip(alt_cons / 0.5)
    s["巡航保持"] = clip(1 - abs(rate) / (alt_scale * 1.5)) * f["lvl"]
    s["阶梯型上升"] = clip(f["alt_net"] / alt_tv) * clip(f["nsign_r"] / 2)
    s["阶梯型下降"] = clip(-f["alt_net"] / alt_tv) * clip(f["nsign_r"] / 2)
    s["高度周期波动"] = clip(f["tv_alt"] / (alt_tv * 1.2)) * clip(f["nsign_r"] / 2) * clip(1 - abs(f["alt_net"]) / max(f["tv_alt"] * 0.7, 1))
    # 速度方向：同上
    s["加速"] = clip(acc / spd_scale) * clip(spd_cons / 0.5)
    s["减速"] = clip(-acc / spd_scale) * clip(spd_cons / 0.5)
    s["速度保持"] = clip(1 - abs(acc) / (spd_scale * 1.5)) * f["kpf"]
    s["阶梯型加速"] = clip(f["spd_net"] / spd_tv) * clip(f["nsign_a"] / 2)
    s["阶梯型减速"] = clip(-f["spd_net"] / spd_tv) * clip(f["nsign_a"] / 2)
    s["速度周期波动"] = clip(f["tv_spd"] / (spd_tv * 1.2)) * clip(f["nsign_a"] / 2) * clip(1 - abs(f["spd_net"]) / max(f["tv_spd"] * 0.7, 1))
    # stage2 新增：进近（低空下降）与着陆（贴地低速）
    s["进近"] = clip((-rate - 0.5) / 3) * clip(1 - f["alt_med"] / 3000) * clip(1 - spd / 220)
    s["着陆"] = clip(1 - f["alt_med"] / 500) * clip(1 - spd / 90) * clip((-rate) / 1.0)
    const = clip(1 - abs(acc) / 0.5)
    s["加速平飞"] = 0.5 * s["加速"] + 0.4 * s["巡航保持"] + 0.1 * max(s["直线飞行"], s["巡航"])
    s["减速平飞"] = 0.5 * s["减速"] + 0.4 * s["巡航保持"] + 0.1 * max(s["直线飞行"], s["巡航"])
    s["定速直线下降"] = 0.3 * s["直线飞行"] + 0.3 * s["下降"] + 0.4 * const
    s["定速直线爬升"] = 0.3 * s["直线飞行"] + 0.3 * s["爬升"] + 0.4 * const
    s["定速盘旋下降"] = 0.3 * s["盘旋绕飞"] + 0.3 * s["下降"] + 0.4 * const
    s["定速盘旋爬升"] = 0.3 * s["盘旋绕飞"] + 0.3 * s["爬升"] + 0.4 * const
    s["定高定速跑道巡逻"] = 0.4 * s["跑道巡逻"] + 0.25 * s["巡航保持"] + 0.35 * const
    s["定高定速八字绕飞"] = 0.4 * s["八字绕飞"] + 0.25 * s["巡航保持"] + 0.35 * const
    s["减速爬升"] = 0.5 * s["减速"] + 0.5 * s["爬升"]
    return s


def solve(pts):
    t = np.array([p["时间戳"] for p in pts], float)
    lon = np.array([p["经度"] for p in pts], float)
    lat = np.array([p["纬度"] for p in pts], float)
    alt = np.array([p["高度"] for p in pts], float)
    spd = np.array([p["速度"] for p in pts], float)
    hdg = np.array([p["航向角"] for p in pts], float)
    hu = unwrap(hdg)
    n = len(t); K = int(np.clip(n // 40, 5, 30))
    ws = windows(t, K)
    F = [feat(pts, t, lon, lat, alt, spd, hu, a, b) for a, b in ws]
    # 按航迹自身分位数标定“方向类”阶段的分辨尺度（见 scores 注释）
    alt_scale = max(0.5, float(np.percentile([abs(f["rate"]) for f in F], 75)))
    spd_scale = max(0.12, float(np.percentile([abs(f["acc"]) for f in F], 75)))
    alt_tv = max(25.0, float(np.percentile([f["tv_alt"] for f in F], 75)))
    spd_tv = max(5.0, float(np.percentile([f["tv_spd"] for f in F], 75)))
    SC = [scores(f, alt_scale, spd_scale, alt_tv, spd_tv) for f in F]
    return F, SC, ws, K


def dp_best(stages, SC, W, MINW=2):
    k = len(stages); NEG = -1e9
    if W < k * MINW: MINW = 1
    dp = np.full((k, W), NEG); back = np.full((k, W), -1, dtype=int)
    stage_sc = np.zeros((k, W))
    for s in range(k):
        for i in range(W):
            stage_sc[s, i] = SC[i].get(stages[s], 0.0)
    for i in range(MINW - 1, W):
        dp[0, i] = np.sum(stage_sc[0, :i + 1])
    for s in range(1, k):
        for i in range(s * MINW + (MINW - 1), W):
            best = NEG; bj = -1; acc = 0.0
            for j in range(i, s * MINW - 1, -1):
                acc += stage_sc[s, j]
                cand = dp[s - 1, j - 1] + acc if j > 0 else NEG
                if cand > best: best, bj = cand, j
            dp[s, i] = best; back[s, i] = bj
    bounds = [0] * k; idx = W - 1
    for s in range(k - 1, -1, -1):
        j = back[s, idx] if s > 0 else 0
        bounds[s] = (j, idx); idx = j - 1
    return dp[k - 1, W - 1], bounds


# ---------------- 叙述型选项的数值断言核验 ----------------
CLK = re.compile(r"(\d{2})时(\d{1,2})分(\d{1,2}(?:\.\d+)?)秒")


def _abs_time(clock, t_off):
    h, m, s = clock
    return t_off + h * 3600 + m * 60 + s


def verify_claims(body, t, alt, spd, lon, lat, hu, t_off=0.0, spd_div=1.0):
    """返回 (得分0..1, 可核验断言数)。断言覆盖：时间区间、速度、高度、距离、方向、事件。

    关键修正（stage2）：
      * t_off：把选项里的“17时00分0秒”换算到航迹自身的相对时间轴（航迹时间戳从 0 开始），
        否则所有时间区间都落在航迹之外，断言被迫退化到“整条航迹”判定而必然失败；
      * spd_div：题面速度按 km/h 书写却标成 m/s（约 3.6 倍），这里统一折算回 m/s 再比对。
    """
    checks = 0; hits = 0.0

    # —— 时间窗：按分句（；。为界）划分 ——
    # 每个分句内取“最早时刻 → 最晚时刻”作为该分句的时间窗，分句内的数值断言只在该窗内核对。
    # 这样既避免“T1至T2”两个端点被重复配对成 1 点窗口，也避免分句末尾的数值被错误套到
    # 下一个分句的窗口上（此前正是这两点导致正确选项的断言也判错）。
    clause_win = []   # (起, 止, mask|None)
    for cm in re.finditer(r"[^；;。]+", body):
        s0, e0 = cm.start(), cm.end()
        cl = [(int(x.group(1)), int(x.group(2)), float(x.group(3))) for x in CLK.finditer(cm.group(0))]
        if len(cl) < 2:
            clause_win.append((s0, e0, None)); continue
        a = _abs_time(cl[0], t_off); b = _abs_time(cl[-1], t_off)
        if b < a:      # 跨零点
            b += 86400
        m = (t >= a) & (t <= b)
        clause_win.append((s0, e0, m if m.sum() >= 3 else None))

    def slice_at(pos):
        """取 pos 所在分句的时间窗；该分句没有可用时间窗时退回整条航迹。"""
        for s0, e0, m in clause_win:
            if s0 <= pos < e0:
                return m if m is not None else np.ones(len(t), bool)
        return np.ones(len(t), bool)

    # 速度：区间 / 由 A 变到 B / 单值；数值统一除以 spd_div 折算回 m/s
    used = set()
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:至|-|~)\s*(\d+(?:\.\d+)?)\s*m/s", body):
        lo, hi = float(m.group(1)) / spd_div, float(m.group(2)) / spd_div
        sl = slice_at(m.start())
        if sl.sum() < 3: continue
        med = float(np.median(spd[sl])); checks += 1
        if lo - 6 <= med <= hi + 6: hits += 1.0
        used.add((m.start(), m.end()))
    # “由238.5 m/s降至138.5 m/s”“回升至193.2 m/s”：核对区间首尾速度
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*m/s[^。；;，,]{0,10}?(?:降至|降到|下降至|上升至|升至|回落至|回升至|加速至|减速至)\s*(\d+(?:\.\d+)?)\s*m/s", body):
        a0, b0 = float(m.group(1)) / spd_div, float(m.group(2)) / spd_div
        sl = slice_at(m.start()); idx = np.flatnonzero(sl)
        if len(idx) < 3: continue
        checks += 1
        if abs(float(spd[idx[0]]) - a0) <= max(12.0, a0 * 0.25) and abs(float(spd[idx[-1]]) - b0) <= max(12.0, b0 * 0.25):
            hits += 1.0
        used.add((m.start(), m.end()))
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*m/s", body):
        if any(a <= m.start() < b for a, b in used): continue
        v = float(m.group(1)) / spd_div; sl = slice_at(m.start())
        if sl.sum() < 3: continue
        med = float(np.median(spd[sl])); checks += 1
        if abs(med - v) <= max(10.0, v * 0.12): hits += 1.0
    # “不超过/不低于 X m/s”“大于/小于 X m/s”
    for m in re.finditer(r"(不超过|不高于|大于|超过|不低于|不小于|小于)\s*(\d+(?:\.\d+)?)\s*m/s", body):
        op, v = m.group(1), float(m.group(2)) / spd_div; sl = slice_at(m.start())
        if sl.sum() < 3: continue
        checks += 1
        mx, mn = float(np.percentile(spd[sl], 98)), float(np.percentile(spd[sl], 2))
        if op in ("不超过", "不高于", "小于") and mx <= v * 1.12: hits += 1.0
        if op in ("不低于", "不小于", "大于", "超过") and mn >= v * 0.88: hits += 1.0

    # 高度：区间 / 由 A 变到 B / 单值
    alt_used = []
    for m in re.finditer(r"高度[^。；;，,]{0,12}?(\d+)\s*米?\s*至\s*(\d+)\s*米", body):
        lo, hi = int(m.group(1)), int(m.group(2)); sl = slice_at(m.start())
        if sl.sum() < 3: continue
        checks += 1
        if float(np.percentile(alt[sl], 2)) >= lo - 200 and float(np.percentile(alt[sl], 98)) <= hi + 200:
            hits += 1.0
        alt_used.append((m.start(), m.end()))
    # “高度由约2240米持续降至175米” / “由…升至…”：核对区间首尾高度
    for m in re.finditer(r"(\d+)\s*米[^。；;，,]{0,10}?(?:降至|降到|降至约|上升至|升至|变到)\s*(\d+)\s*米", body):
        a0, b0 = int(m.group(1)), int(m.group(2)); sl = slice_at(m.start())
        if sl.sum() < 3: continue
        idx = np.flatnonzero(sl)
        checks += 1
        if abs(float(alt[idx[0]]) - a0) <= max(500, a0 * 0.2) and abs(float(alt[idx[-1]]) - b0) <= max(500, b0 * 0.3):
            hits += 1.0
        alt_used.append((m.start(), m.end()))
    for m in re.finditer(r"(\d+)\s*米", body):
        if any(a <= m.start() < b for a, b in alt_used):
            continue
        if re.search(r"(\d+)\s*米?\s*至\s*(\d+)\s*米", body[max(0, m.start() - 12):m.end() + 12]):
            continue
        v = int(m.group(1)); sl = slice_at(m.start())
        if sl.sum() < 3: continue
        med = float(np.median(alt[sl])); checks += 1
        if abs(med - v) <= max(250, v * 0.10): hits += 1.0

    # 时长类断言：“约13分钟”“持续约5分钟”
    for m in re.finditer(r"(?:约|持续约|约持续)?(\d+(?:\.\d+)?)\s*分钟", body):
        dmin = float(m.group(1)); sl = slice_at(m.start())
        idx = np.flatnonzero(sl)
        if len(idx) < 6: continue
        span = (float(t[idx[-1]]) - float(t[idx[0]])) / 60.0
        checks += 1
        if abs(span - dmin) <= max(2.0, dmin * 0.35): hits += 1.0

    # 距离
    for m in re.finditer(r"([\d.]+)\s*公里", body):
        d = float(m.group(1)); sl = slice_at(m.start())
        if sl.sum() < 3: continue
        idx = np.flatnonzero(sl)
        latm = math.radians(float(np.mean(lat[idx])))
        x = (lon[idx] - lon[idx][0]) * 111320.0 * math.cos(latm)
        y = (lat[idx] - lat[idx][0]) * 111320.0
        km = float(np.sum(np.hypot(np.diff(x), np.diff(y)))) / 1000.0
        checks += 1
        if abs(km - d) <= max(0.6, d * 0.35): hits += 1.0

    # 方向
    DIR = {"东": 90, "西": 270, "南": 180, "北": 0}
    for m in re.finditer(r"[向朝]([东南西北])(?:偏([东南西北]))?", body):
        base = DIR[m.group(1)]
        sl = slice_at(m.start())
        if sl.sum() < 8: continue
        idx = np.flatnonzero(sl)
        hd = hu[idx]
        had = float(np.median(hd)) % 360
        diff = abs((had - base + 180) % 360 - 180)
        checks += 1
        if diff <= 60 or diff >= 120:  # 允许相邻象限/反向描述（往返类）
            hits += 1.0

    # 转向断言：“左转/右转”（航向净变化为负=左转，为正=右转）
    for m in re.finditer(r"(左转|右转)", body):
        sl = slice_at(m.start()); idx = np.flatnonzero(sl)
        if len(idx) < 8: continue
        dh = float(hu[idx[-1]] - hu[idx[0]])
        checks += 1
        if (m.group(1) == "左转" and dh < 0) or (m.group(1) == "右转" and dh > 0):
            hits += 1.0

    # 事件
    EV = [("滑行", lambda m: np.median(spd[m]) < 60 and np.median(alt[m]) < 600),
          ("静止|停放", lambda m: np.percentile(spd[m], 90) < 3),
          ("离地|起飞", lambda m: alt[m].max() > 300 and alt[m].min() < 200),
          ("爬升", lambda m: np.median(np.diff(alt[m])) > 0.5),
          ("下降", lambda m: np.median(np.diff(alt[m])) < -0.5),
          ("平飞|巡航", lambda m: abs(np.median(np.diff(alt[m]))) < 3),
          ("进近", lambda m: np.median(alt[m]) < 3500 and np.median(np.diff(alt[m])) < 0),
          ("接地|着陆", lambda m: alt[m].min() < 80 and spd[m][-1] < 100),
          ("盘旋", lambda m: np.mean(np.abs(np.diff(hu[m]))) > 0.02),
          ("低速移动", lambda m: np.percentile(spd[m], 90) < 60)]
    for kw, fn in EV:
        mm = re.search(kw, body)
        if not mm: continue
        sl = slice_at(mm.start())
        idx = np.flatnonzero(sl)
        if len(idx) < 6: continue
        checks += 1
        try:
            if fn(idx): hits += 1.0
        except Exception:
            pass
    if checks == 0:
        return 0.0, 0
    return hits / checks, checks


def seq_similarity(stage_seq, track_seq):
    """选项阶段序列与航迹逐窗主导标签序列的最长公共子序列覆盖率。"""
    if not stage_seq or not track_seq: return 0.0
    dp = [[0] * (len(track_seq) + 1) for _ in range(len(stage_seq) + 1)]
    for i in range(1, len(stage_seq) + 1):
        for j in range(1, len(track_seq) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if stage_seq[i - 1] == track_seq[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1] / len(stage_seq)


def main():
    arr = [json.loads(l) for l in io.open(P, encoding="utf-8") if l.strip()]
    rep, answers = [], {}
    for r in arr:
        sid = r["样本编号"]
        pts = r["航迹数据"]["点位序列"]
        text = r["文本指令"]
        opts = parse_options(text)
        if not opts:
            rep.append(f"{sid}: 选项解析失败")
            continue
        t = np.array([p["时间戳"] for p in pts], float)
        lon = np.array([p["经度"] for p in pts], float)
        lat = np.array([p["纬度"] for p in pts], float)
        alt = np.array([p["高度"] for p in pts], float)
        spd = np.array([p["速度"] for p in pts], float)
        hdg = np.array([p["航向角"] for p in pts], float)
        hu = unwrap(hdg)
        # 逐选项：数值断言核验（主）+ DP 阶段分（辅）
        res = {}
        bodies = {}
        for ln in text.split("\n"):
            m = re.match(r"^([A-D])[\.、．:：]\s*(.*)$", ln.strip())
            if m: bodies[m.group(1)] = m.group(2)
        F, SC, ws, K = solve(pts)
        W = len(ws)
        # 题面单位对齐：选项时刻通常是“当天几点几分”，而航迹时间戳从 0 开始，
        # 因此用“全文最早时刻 ↔ 航迹起点”求平移量；速度若整体比航迹大 ~3.6 倍则按 km/h 折算。
        clk_all = [int(x.group(1)) * 3600 + int(x.group(2)) * 60 + float(x.group(3))
                   for x in CLK.finditer(text)]
        t_off = float(t[0]) - min(clk_all) if clk_all else 0.0
        nums = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*m/s", text)]
        p98 = float(np.percentile(spd, 98))
        spd_div = 3.6 if (nums and p98 > 5 and 2.8 <= max(nums) / p98 <= 4.6) else 1.0
        rep.append(f"{sid}: t_off={t_off:.0f}s spd_div={spd_div} 阶段序列={opts}")
        for L, stages in opts.items():
            stages = stages or ["巡航"]  # 选项若没有阶段词，仍用数值断言打分
            stage_sc, bounds = dp_best(stages, SC, W)
            stage_norm = stage_sc / max(1, W)  # 归一到 0..1，便于与数值分融合
            num, nchk = verify_claims(bodies.get(L, ""), t, alt, spd, lon, lat, hu, t_off, spd_div)
            sim = seq_similarity(stages, [max(SC[i], key=SC[i].get) for i in range(W)])
            # 有可核验断言时以数值为主（2 条起就足以区分错误选项），否则退回阶段分
            final = 0.80 * num + 0.12 * stage_norm + 0.08 * sim if nchk >= 2 else 0.65 * stage_norm + 0.35 * sim
            res[L] = (final, num, nchk, stage_norm, sim, bounds, stages)
            rep.append(f"{sid} 选项{L}: 数值={num:.2f}({nchk}条) 阶段={stage_norm:.2f} 序列={sim:.2f} -> {final:.2f}")
        # 平局打破：阶段覆盖度（每个阶段在窗口上的最佳得分）与“重复阶段”惩罚。
        # 说明：DP 分相同往往因为选项里含重复阶段（如“跑道巡逻…跑道巡逻”），
        # 这些键只在主分与数值分完全相同的情况下才起作用，避免最终排序退化成字典顺序而默认选 A。
        cover, rep_cnt = {}, {}
        for L, v in res.items():
            stg = v[6]
            cover[L] = float(np.mean([max(SC[i].get(x, 0.0) for i in range(W)) for x in stg])) if stg else 0.0
            rep_cnt[L] = len(stg) - len(set(stg))
        order = sorted(res.items(),
                       key=lambda kv: (-kv[1][0], -kv[1][1], rep_cnt[kv[0]], -cover[kv[0]], -kv[1][4], kv[0]))
        ans = order[0][0]
        answers[sid] = ans
        margin = order[0][1][0] - order[1][1][0] if len(order) > 1 else order[0][1][0]
        rep.append(f"=> {sid} 答案={ans} margin={margin:.3f} 张量: " +
                   " ".join(f"{L}:{v[0]:.2f}" for L, v in sorted(res.items())))
    with io.open(str(OUT / "seg_solve_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(rep))
    with io.open(str(OUT / "seg_answers.json"), "w", encoding="utf-8") as fh:
        json.dump(answers, fh, ensure_ascii=False, indent=1)
    print("\n".join(rep[-20:]))
    print("\nTOTAL", len(answers))


if __name__ == "__main__":
    main()
