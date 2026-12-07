# 朋友快速开始

本文假设你已经拿到仓库，并且队长已经私下提供比赛数据和远程模型连接信息。

## 1. 克隆仓库

```bash
git clone https://github.com/GFL-26/test.git
cd test
```

公开仓库只包含代码和文档，不包含比赛数据。

## 2. 环境和依赖

推荐 Python 3.12：

```powershell
python --version
python -m pip install -r requirements.txt
```

只做求解、不重新生成 clean-v2 时，可以只安装：

```powershell
python -m pip install numpy pandas pyarrow
```

## 3. 准备路径

把官方 stage2 数据放到任意目录，例如：

```text
D:\B01-data\stage2-release
```

设置环境变量：

```powershell
$env:B01_DATASET = "D:\B01-data\stage2-release"
$env:B01_CLEAN   = "D:\B01-data\stage2-clean-v11"
$env:B01_OUT     = "D:\B01-data\runtime"
```

`B01_CLEAN` 目录至少需要：

```text
task1_segment.jsonl
task1_region.jsonl
task2_tracks.csv
```

## 4. 先跑格式自检

```powershell
python tools/check_submission.py `
  "$env:B01_OUT\submission.jsonl" `
  --base "$env:B01_DATASET" `
  --zip "$env:B01_OUT\submission.zip"
```

如果提交文件还不存在，这一步会报文件不存在，属于正常情况。

## 5. 跑当前最佳基线

```powershell
python run_all.py --skip-clean
```

完成后检查：

```text
$env:B01_OUT\submission.jsonl
$env:B01_OUT\submission.zip
```

## 6. 跑远程模型冒烟测试

先阅读 [remote_model_testing.md](remote_model_testing.md)，然后执行：

```powershell
python tools/remote_model_smoke.py
```

通过后应满足：

- `/v1/models` 返回 200。
- 白名单模型存在。
- 最小对话返回 `OK`。
- A/B/C/D 测试返回 `A`。
- 严格 JSON 测试可以解析。
- 报告中没有真实 Key。

## 7. 当前不要做的事

- 不要把 clean-v2 当成当前最佳数据基线。
- 不要在没有验证的情况下宣称模型已经进入最终答案链路。
- 不要修改测试或放宽校验器来让结果变绿。
- 不要在公开仓库粘贴 Tailscale IP、API Key 或真实数据。
