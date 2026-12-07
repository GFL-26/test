# -*- coding: utf-8 -*-
"""与已上传的结果包同源校验：比对 submission.jsonl 的 SHA256。

用法：
    python verify_same_source.py <OUT_DIR>/submission.jsonl
退出码 0 = 一致；1 = 不一致（说明代码包与结果包不同源）。
"""
import hashlib, io, os, sys

EXPECTED = "16F1FDF1E8FCD5EB4C744DC87473D0E6D8039B9537C5AF153B2C851F3D48B3FC"


def sha256(p):
    h = hashlib.sha256()
    with io.open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def main():
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join("runtime", "submission.jsonl")
    if not os.path.exists(p):
        print("找不到文件:", p); sys.exit(2)
    got = sha256(p)
    exp = EXPECTED
    ef = os.path.join(os.path.dirname(os.path.abspath(__file__)), "EXPECTED_SHA256.txt")
    if os.path.exists(ef):
        exp = io.open(ef, encoding="utf-8").read().strip().split()[0].upper()
    print("文件:", p)
    print("实际:", got)
    print("期望:", exp)
    if got == exp:
        print("[一致] 与已提交的结果包同源。")
    else:
        print("[不一致] 代码包与结果包不同源，请检查数据版本或清洗目录。")
        sys.exit(1)


if __name__ == "__main__":
    main()
