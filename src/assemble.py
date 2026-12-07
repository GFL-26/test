# -*- coding: utf-8 -*-
"""把三个子任务的答案合成为官方要求的 JSONL（并打包 ZIP）。

stage2（A 榜）README 规定文件名为 submission.jsonl；stage1 时代为 traj_result.jsonl。
文件名由 config.SUB_NAME / 环境变量 B01_SUB_NAME 控制，默认 submission.jsonl。
"""
import io, json, zipfile
from config import OUT, STAGE1, SUB_NAME


def read_jsonl(p):
    return [json.loads(l) for l in io.open(p, encoding="utf-8") if l.strip()]


def main():
    seg_q = read_jsonl(STAGE1 / "task1" / "01_segment_questions.jsonl")
    reg_q = read_jsonl(STAGE1 / "task1" / "02_region_questions.jsonl")
    ret_q = read_jsonl(STAGE1 / "task2" / "01_retrieval_questions.jsonl")

    seg = json.load(io.open(OUT / "seg_answers.json", encoding="utf-8"))
    reg = {r["样本编号"]: r["结果"] for r in read_jsonl(OUT / "t1_region_answers.jsonl")}
    ret = json.load(io.open(OUT / "t2_results.json", encoding="utf-8"))

    rows = []
    for q in seg_q:
        rows.append({"样本编号": q["样本编号"], "结果": seg[q["样本编号"]]})
    for q in reg_q:
        rows.append({"样本编号": q["样本编号"], "结果": reg[q["样本编号"]]})
    for q in ret_q:
        tids = ret[q["样本编号"]]
        # 硬校验：平台按题面 top_k 逐题比对条数，多一条/少一条都会整份驳回。
        # 依据：官方补充说明示例（top_k=10 → 10 条）+ 平台实测报错「要求 11 条，实际 9 条」。
        if len(tids) != int(q["top_k"]):
            raise SystemExit(
                f"{q['样本编号']} 返回 {len(tids)} 条，题面 top_k={q['top_k']}，条数不符会被整份驳回")
        rows.append({"样本编号": q["样本编号"],
                     "结果": [{"序号": i + 1, "航迹编号": t} for i, t in enumerate(tids)]})

    jl = OUT / SUB_NAME
    with io.open(jl, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    zp = OUT / "submission.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(jl, arcname=SUB_NAME)
    print(f"写出 {len(rows)} 行 -> {jl}")
    print(f"打包 -> {zp}")


if __name__ == "__main__":
    main()
