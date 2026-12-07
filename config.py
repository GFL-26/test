# -*- coding: utf-8 -*-
"""全局路径配置：所有路径都可被环境变量覆盖，便于在评测环境复现。"""
import os
from pathlib import Path

# 项目根；仓库内不放比赛数据，clone 后通过 B01_DATASET / B01_DATA 指向外部数据。
BASE = Path(os.environ.get("B01_BASE", str(Path(__file__).resolve().parent)))
# 数据集目录：默认 stage1 练习集；打 A 榜时用 B01_DATASET 指向 stage2 解压目录
STAGE1 = Path(os.environ.get("B01_DATASET", str(BASE / "stage1" / "B01-初赛数据集-stage1-发布版")))
DATA = Path(os.environ.get("B01_DATA", str(BASE / "data")))
# 清洗产物目录：stage2 用 B01_CLEAN 指定独立目录，避免覆盖 stage1 的 clean
CLEAN = Path(os.environ.get("B01_CLEAN", str(DATA / "stage2" / "clean")))
# 提交文件名：stage2 README 要求 submission.jsonl（stage1 时代为 traj_result.jsonl）
SUB_NAME = os.environ.get("B01_SUB_NAME", "submission.jsonl")

# 运行产物目录（不写入数据集目录）
OUT = Path(os.environ.get("B01_OUT", str(Path(__file__).resolve().parent / "runtime")))
OUT.mkdir(parents=True, exist_ok=True)

# 本地开源模型目录（Qwen2.5-0.5B-Instruct / 1.5B-Instruct 等）
MODEL_DIR = Path(os.environ.get("B01_MODEL", str(Path(__file__).resolve().parent / "models")))

# 语义裁决层开关：1=启用模型，0=仅确定性算法
USE_LLM = os.environ.get("B01_USE_LLM", "0") == "1"
LLM_MODEL = os.environ.get("B01_LLM_MODEL", "Qwen/Qwen3-4B-AWQ")

# 开发联调网关。提交包中保持 Base URL 和 Key 为空，由评测方替换。
LLM_BASE_URL = os.environ.get("B01_LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.environ.get("B01_LLM_API_KEY", "")
LLM_TIMEOUT = float(os.environ.get("B01_LLM_TIMEOUT", "60"))
LLM_MAX_CONCURRENCY = int(os.environ.get("B01_LLM_MAX_CONCURRENCY", "2"))
