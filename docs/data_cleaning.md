# 数据与清洗说明

## 1. 仓库不包含数据

比赛原始数据、清洗后的 CSV/JSONL/Parquet 和模型权重均不进入 Git 仓库。

请从比赛平台下载官方数据，并通过 `B01_DATASET`、`B01_CLEAN` 指向本地目录。

## 2. 当前最佳数据版本

当前 A 榜最佳是 clean-v1.1：

| 版本 | A 榜得分 | 使用建议 |
|---|---:|---|
| clean-v1.1 | 31.51 | 当前默认基线 |
| clean-v2 | 31.15 | 实验分支，不设为默认 |

clean-v2 数据质量更好，但 task2 排序发生变化，最终得分低于 v1.1。

## 3. 数据常识

- stage1 与 stage2 是两套题、两套航迹库和不同字段，不能用 stage1 分数推断 A 榜。
- stage2 时间戳存在乱序、重复和跳变。
- 航迹位置存在异常跳点。
- task2 高度/速度可能存在空单元格，表示无观测，不要擅自插值。
- task1 分段题点位时间戳是相对秒。
- task2 时间戳是 UTC 绝对时间。

## 4. 清洗命令

### clean-v1.1

```powershell
$env:B01_DATASET = "<stage2 数据根目录>"
$env:B01_CLEAN   = "<v1.1 输出目录>"
python run_all.py --clean --dataset "$env:B01_DATASET" --clean-dir "$env:B01_CLEAN"
```

### clean-v2 实验分支

```powershell
$env:B01_DATASET = "<stage2 数据根目录>"
$env:B01_CLEAN   = "<clean-v2 的 v21/clean 目录>"
python src/clean_v2.py --dataset "$env:B01_DATASET" --out "<clean-v2 根目录>"
```

clean-v2 会额外生成：

- `canonical/points.parquet`
- `v21/repair_events.parquet`
- `v21/dropped_points.parquet`
- `validation/great_expectations.json`
- `reports/report.md`

## 5. clean-v2 原则

- 先建立无损层，保留原值和空值。
- 只做高置信、短跨度、锚点一致的坐标修复。
- task2 高度/速度缺失保留为空，不插值。
- 错误零速点只在能由位置差分安全推导时回填。
- 所有修复和删除点都记录原因。

## 6. 为什么 clean-v2 没有成为默认

clean-v2 本地质量指标更好，但 A 榜得分从 31.51 降到 31.15。当前无法证明其规则带来正收益，因此不能覆盖最佳基线。

下一步应进行清洗消融，而不是继续叠加规则。
