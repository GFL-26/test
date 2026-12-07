# B01 多模态数据语义理解比赛交接包

本仓库用于队员之间交接 B01 比赛代码、数据清洗说明、求解器状态和远程模型联调方法。

## 当前结论

- 当前 A 榜最佳数据基线是 **clean-v1.1**，得分 **31.51**。
- clean-v2 已实现并通过本地校验，但 A 榜得分为 **31.15**，比最佳基线低 0.36 分，因此仅作为实验分支保留。
- 当前主求解器仍以确定性算法为主，模型适配器和远程联调客户端已加入，但模型尚未真正进入最终答案裁决链路。
- 比赛原始数据、提交结果、模型权重、API Key、Tailscale 私网地址不在仓库中。

## 目录

```text
.
├─ src/                      求解器、清洗器和远程模型客户端
├─ tools/                    远程模型冒烟测试、提交文件自检
├─ docs/                     交接文档、数据说明、模型测试和验收要求
├─ config.py                 路径与模型环境变量
├─ run_all.py                一键求解流水线
├─ entry.sh                  Docker 入口
├─ Dockerfile
├─ requirements.txt
└─ requirements-clean-v2.txt
```

## 先读什么

1. [朋友快速开始](docs/friend_quickstart.md)
2. [远程模型测试](docs/remote_model_testing.md)
3. [数据与清洗说明](docs/data_cleaning.md)
4. [求解器现状与已知问题](docs/solver_status.md)
5. [团队规则和提交前检查](docs/team_rules_and_checklist.md)

## 快速开始

### 1. 准备 Python

推荐 Python 3.12，然后安装依赖：

```powershell
python -m pip install -r requirements.txt
```

### 2. 获取比赛数据

仓库不包含官方数据。请从比赛平台下载并解压 stage2 数据，然后设置：

```powershell
$env:B01_DATASET = "<stage2 数据根目录>"
$env:B01_CLEAN   = "<清洗后的求解数据目录>"
$env:B01_OUT     = "<运行输出目录>"
```

如果使用当前最佳 v1.1 清洗产物，`B01_CLEAN` 应指向包含以下文件的目录：

```text
task1_segment.jsonl
task1_region.jsonl
task2_tracks.csv
```

### 3. 运行完整流水线

已有清洗产物时：

```powershell
python run_all.py --skip-clean
```

重新生成 clean-v1.1：

```powershell
python run_all.py --clean
```

生成 clean-v2 实验分支：

```powershell
python run_all.py --clean-v2
```

### 4. 检查提交文件

```powershell
python tools/check_submission.py `
  "$env:B01_OUT\submission.jsonl" `
  --base "$env:B01_DATASET" `
  --zip "$env:B01_OUT\submission.zip"
```

## 远程模型联调

远程模型只用于开发联调，不能写入提交包。评测时提交包只填写白名单模型名，Base URL 和 API Key 由评测网关替换。

向队长或基础设施负责人获取以下信息，但不要提交到 Git：

- Tailscale 网络邀请
- `B01_LLM_BASE_URL`
- `B01_LLM_API_KEY`
- 可用模型名

配置后运行：

```powershell
python tools/remote_model_smoke.py
```

详细步骤见 [远程模型测试](docs/remote_model_testing.md)。

## 重要限制

- 不要把 API Key、Tailscale IP、内网域名、真实数据或模型权重提交到本仓库。
- 远程服务最多同时 2 路请求，`max_tokens` 不超过 512。
- Qwen3 必须关闭思考链，裁决请求使用 `temperature=0`。
- 评价模型是否真正参与主链，必须验证关闭模型后效果明显下降，不能只看“配置文件里写了模型”。
- 当前代码尚不能宣称“已完成模型化改造”，下一步必须先完成 task1/task2 的模型接线与消融验证。

## 当前代码对应成绩

| 版本 | A 榜得分 | 状态 |
|---|---:|---|
| clean-v1.1 + 当前求解器 | 31.51 | 当前最佳，作为默认基线 |
| clean-v2 + 当前求解器 | 31.15 | 实验分支，不设为默认 |

## 安全

本仓库是公开仓库。任何连接信息都必须通过私下渠道传递。若误提交密钥，应立即作废并重新生成。
