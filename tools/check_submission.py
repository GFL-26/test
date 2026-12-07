#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B01 初赛提交文件自检工具（stage1 / stage2 通用）。

用法：
    python check_submission.py submission.jsonl
    python check_submission.py submission.jsonl --base "D:\\B01\\stage2\\B01-初赛A榜打榜数据-发布版"
    python check_submission.py submission.jsonl --zip submission.zip

检查项：
    1. 文件能否按 UTF-8 逐行解析成 JSON 对象
    2. 样本编号是否与题目文件完全一一对应（不重、不漏、不多）
    3. task1 是否只填了 A/B/C/D
    4. task2 的序号是否从 1 连续递增、航迹编号是否存在于航迹库、是否重复
    5. task2 返回条数是否严格等于 top_k（平台硬校验，不符会整份驳回）
    6. 可选 --zip：校验压缩包内只有一个同名 jsonl 且内容一致
"""
import argparse
import csv
import io
import json
import os
import sys
import zipfile


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append((i, json.loads(line)))
            except json.JSONDecodeError as e:
                raise SystemExit(f"[错误] 第 {i} 行不是合法 JSON：{e}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--base", default=os.environ.get("B01_DATASET", ""))
    ap.add_argument("--zip", default=None, help="可选：同时校验结果压缩包")
    args = ap.parse_args()
    if not args.base:
        raise SystemExit("缺少 --base，或设置 B01_DATASET 环境变量")

    seg = load_jsonl(os.path.join(args.base, "task1", "01_segment_questions.jsonl"))
    reg = load_jsonl(os.path.join(args.base, "task1", "02_region_questions.jsonl"))
    ret = load_jsonl(os.path.join(args.base, "task2", "01_retrieval_questions.jsonl"))

    expect = {}
    for _, r in seg:
        expect[r["样本编号"]] = ("choice", None)
    for _, r in reg:
        expect[r["样本编号"]] = ("choice", None)
    for _, r in ret:
        expect[r["样本编号"]] = ("rank", r["top_k"])

    with open(os.path.join(args.base, "task2", "02_tracks.csv"), encoding="utf-8", newline="") as f:
        track_ids = {row["航迹编号"] for row in csv.DictReader(f)}

    rows = load_jsonl(args.submission)
    errors, warns = [], []
    seen = set()

    for lineno, obj in rows:
        sid = obj.get("样本编号")
        if sid is None:
            errors.append(f"第 {lineno} 行缺少「样本编号」")
            continue
        if sid in seen:
            errors.append(f"第 {lineno} 行样本编号重复：{sid}")
        seen.add(sid)
        if sid not in expect:
            errors.append(f"第 {lineno} 行样本编号不在题目中：{sid}")
            continue

        kind, top_k = expect[sid]
        if kind == "choice":
            ans = obj.get("结果", obj.get("选项"))
            if "结果" not in obj and "选项" in obj:
                warns.append(f"{sid} 用的是「选项」字段（官方补充说明要求「结果」），建议改名")
            if not isinstance(ans, str) or ans.strip().upper()[:1] not in {"A", "B", "C", "D"}:
                errors.append(f"{sid} 选项非法：{ans!r}")
        else:
            res = obj.get("结果")
            if not isinstance(res, list) or not res:
                errors.append(f"{sid} 的「结果」必须是非空数组")
                continue
            seq = []
            seen_tid = set()
            for item in res:
                if not isinstance(item, dict):
                    errors.append(f"{sid} 结果元素不是对象：{item!r}")
                    continue
                idx, tid = item.get("序号"), item.get("航迹编号")
                if not isinstance(idx, int):
                    errors.append(f"{sid} 序号不是整数：{idx!r}")
                else:
                    seq.append(idx)
                if tid in seen_tid:
                    errors.append(f"{sid} 航迹编号重复：{tid!r}")
                seen_tid.add(tid)
                if tid not in track_ids:
                    errors.append(f"{sid} 航迹编号不存在于航迹库：{tid!r}")
            if seq != list(range(1, len(seq) + 1)):
                errors.append(f"{sid} 序号必须从 1 开始连续递增，实际：{seq}")
            if top_k and len(res) != top_k:
                # 平台是硬校验：条数不符直接整份驳回（实测报错「要求 11 条，实际 9 条」）
                errors.append(f"{sid} 返回 {len(res)} 条，题面 top_k={top_k}，条数不符会被整份驳回")
            if len(res) < 10:
                warns.append(f"{sid} 返回 {len(res)} 条，少于评分需要的 10 条（nDCG@10）")

    missing = set(expect) - seen
    if missing:
        errors.append(f"缺少 {len(missing)} 个样本：{sorted(missing)[:10]} ...")

    # 结果包结构校验：平台按 ZIP 收件，包内应当只有一个 jsonl，且与单独文件内容一致
    if args.zip:
        if not os.path.exists(args.zip) or not zipfile.is_zipfile(args.zip):
            errors.append(f"结果包不是合法 ZIP：{args.zip}")
        else:
            with zipfile.ZipFile(args.zip) as z:
                names = [n for n in z.namelist() if not n.endswith("/")]
                if len(names) != 1:
                    errors.append(f"ZIP 内应只有一个文件，实际 {len(names)} 个：{names[:5]}")
                else:
                    raw_zip = z.read(names[0])
                    raw_file = open(args.submission, "rb").read()
                    if raw_zip != raw_file:
                        errors.append("ZIP 内 jsonl 与独立 jsonl 内容不一致")
                    if os.path.basename(names[0]) != os.path.basename(args.submission):
                        warns.append(f"ZIP 内文件名为 {os.path.basename(names[0])}，"
                                     f"与提交文件名 {os.path.basename(args.submission)} 不同")

    print(f"读入 {len(rows)} 行 / 题目应有 {len(expect)} 行")
    for w in warns[:20]:
        print("[提示]", w)
    if len(warns) > 20:
        print(f"[提示] ... 另有 {len(warns) - 20} 条同类提示")
    if errors:
        print(f"\n[不通过] 共 {len(errors)} 个错误：")
        for e in errors[:30]:
            print("  -", e)
        if len(errors) > 30:
            print(f"  ... 另有 {len(errors) - 30} 个错误")
        sys.exit(1)
    print("\n[通过] 格式检查未发现问题，可以提交。")


if __name__ == "__main__":
    main()
