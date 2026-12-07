# -*- coding: utf-8 -*-
"""一键流水线：清洗 -> task1 分段 -> task1 区域 -> task2 特征/区域/检索 -> 合成提交。

用法：
    python run_all.py                # 全部步骤（默认跳过清洗，复用 data/clean）
    python run_all.py --clean        # 用当前最佳 v1.1 清洗重新生成
    python run_all.py --clean-v2     # 生成并运行 clean-v2 实验分支
    python run_all.py --skip-clean   # 显式跳过清洗（默认行为）
"""
import argparse, os, subprocess, sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
SRC = PKG / "src"


def run(script, *args):
    env = dict(os.environ)
    # 根目录供 `from config import ...`，src 目录供 `from cleanlib import ...`
    env["PYTHONPATH"] = os.pathsep.join([str(PKG), str(SRC), env.get("PYTHONPATH", "")])
    cmd = [sys.executable, str(SRC / script), *args]
    print(f"\n>>> {script} {' '.join(args)}", flush=True)
    r = subprocess.run(cmd, cwd=str(PKG), env=env)
    if r.returncode != 0:
        raise SystemExit(f"{script} 失败，返回码 {r.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true", help="重新清洗原始数据")
    ap.add_argument("--clean-v2", action="store_true", help="生成并运行 clean-v2 实验数据")
    ap.add_argument("--skip-clean", action="store_true", help="跳过清洗（默认）")
    ap.add_argument("--dataset", default=None,
                    help="数据集目录；打 A 榜时指向 stage2 解压目录")
    ap.add_argument("--clean-dir", default=None,
                    help="清洗产物目录；未指定时由 B01_CLEAN 环境变量决定")
    ap.add_argument("--out", default=None, help="运行产物目录（默认 code_b01/runtime）")
    a = ap.parse_args()

    # 通过环境变量传给所有子脚本，避免在代码里硬编码 stage2 路径
    if a.dataset:
        os.environ["B01_DATASET"] = a.dataset
    else:
        os.environ.setdefault(
            "B01_DATASET",
            str(PKG / "stage1" / "B01-初赛数据集-stage1-发布版"),
        )
    if a.clean_dir:
        os.environ["B01_CLEAN"] = a.clean_dir
    elif a.clean_v2 and not os.environ.get("B01_CLEAN"):
        os.environ["B01_CLEAN"] = str(PKG / "data" / "clean_v2" / "v21" / "clean")
    if a.out:
        os.environ["B01_OUT"] = a.out

    if a.clean_v2:
        run("clean_v2.py")
    elif a.clean:
        run("clean.py")

    run("t1_segment.py")
    run("t1_region.py")
    run("t2_features.py")
    run("t2_regions.py")
    run("t2_retrieval.py")
    run("assemble.py")
    out = os.environ.get("B01_OUT", str(PKG / "runtime"))
    print("\n完成。提交文件：", os.path.join(out, "submission.zip"))


if __name__ == "__main__":
    main()
