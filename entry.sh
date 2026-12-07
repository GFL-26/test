#!/usr/bin/env bash
# ============================================================================
# B01 初赛 A 榜 · 统一启动脚本
#   数据路径由环境变量注入，未设置时使用容器内约定路径：
#     B01_DATASET=/data       数据集根（含 task1/、task2/）
#     B01_CLEAN=/work/clean   清洗产物（自动创建）
#     B01_OUT=/work/out       提交产物（自动创建）
#   产物：$B01_OUT/submission.jsonl 与 submission.zip
# ============================================================================
set -uo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

DATA_ROOT="${B01_DATASET:-/data}"
CLEAN_DIR="${B01_CLEAN:-/work/clean}"
OUT_DIR="${B01_OUT:-/work/out}"
export B01_DATASET="$DATA_ROOT" B01_CLEAN="$CLEAN_DIR" B01_OUT="$OUT_DIR"

echo "[entry] 数据集: $DATA_ROOT"
echo "[entry] 清洗目录: $CLEAN_DIR"
echo "[entry] 产物目录: $OUT_DIR"

mkdir -p "$CLEAN_DIR" "$OUT_DIR"

# 依赖兜底：镜像内已预装；若在裸环境直接运行则尝试安装
python - <<'PY' 2>/dev/null || pip install --no-cache-dir -r requirements.txt
import numpy, pandas, pyarrow, polars, great_expectations  # noqa: F401
PY

# 主流程：清洗 + task1 分段/区域 + task2 特征/区域/检索 + 合成
python run_all.py --clean
rc=$?
if [ "$rc" -ne 0 ]; then
  echo "[entry] 流水线失败，返回码 $rc" >&2
  exit "$rc"
fi

# 同源校验：与随包记录的基准哈希比对（数据版本不同时会给出告警，不阻断出包）
python verify_same_source.py "$OUT_DIR/submission.jsonl" || \
  echo "[entry] 警告：产物哈希与基准不一致，请确认数据集版本是否一致"

if [ -f "$OUT_DIR/submission.zip" ]; then
  echo "[entry] 完成：$OUT_DIR/submission.zip"
else
  echo "[entry] 未找到 submission.zip，请检查上方日志" >&2
  exit 3
fi
