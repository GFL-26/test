# B01 初赛 A 榜求解流水线（CPU，无模型权重，无网络）
# 构建：docker build -t b01-solver .
# 运行：docker run --rm -v <数据集根>:/data -v <产物目录>:/work/out b01-solver
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# 依赖单独一层，便于缓存
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# 代码本体（不含数据与运行产物）
COPY . .

# 运行时路径约定：/data 挂载数据集根，/work/clean 为清洗产物，/work/out 为提交产物
ENV B01_DATASET=/data \
    B01_CLEAN=/work/clean \
    B01_OUT=/work/out

RUN chmod +x /app/entry.sh /app/run.sh

# 统一入口：清洗 → 三个任务 → 合成 → 同源校验
ENTRYPOINT ["/bin/bash", "/app/entry.sh"]
