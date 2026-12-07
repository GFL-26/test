# Tailscale 远程模型测试

本机远程模型只用于开发联调。比赛提交不会连接个人电脑，评测方会替换为官方模型网关。

## 1. 安全边界

公开仓库不能出现：

- Tailscale 私网 IP
- Tailnet 内部域名
- `B01_LLM_API_KEY`
- 其他团队密钥

真实连接参数由队长或基础设施负责人私下提供。

## 2. 白名单模型

中枢模型只能从以下模型中选择：

- `Qwen/Qwen3-4B-AWQ`
- `Qwen/Qwen3-8B-AWQ`
- `tclf90/Qwen3.5-4B-AWQ`
- `tclf90/Qwen3.5-9B-AWQ`

开发联调默认使用 `Qwen/Qwen3-4B-AWQ`。

## 3. 获取 Tailscale 权限

1. 安装 Tailscale 并登录。
2. 请负责人把模型节点分享给你，或邀请你进入同一 Tailscale 网络。
3. 确认 Tailscale 状态中存在目标节点。

Windows：

```powershell
& "C:\Program Files\Tailscale\tailscale.exe" status
& "C:\Program Files\Tailscale\tailscale.exe" ping <目标TailscaleIP>
```

如果状态查询提示没有权限，需要以管理员权限运行，或在 Tailscale 图形界面中确认登录状态。

## 4. 配置环境变量

不要使用真实值创建 `.env` 并提交。只在当前终端设置：

```powershell
$env:B01_LLM_BASE_URL = "<负责人提供的 Base URL>"
$env:B01_LLM_API_KEY  = "<负责人提供的 Key>"
$env:B01_LLM_MODEL    = "Qwen/Qwen3-4B-AWQ"
$env:B01_LLM_TIMEOUT  = "60"
```

`B01_LLM_BASE_URL` 应包含 `/v1`。

## 5. 健康检查

```powershell
curl.exe "$env:B01_LLM_BASE_URL/models" `
  -H "Authorization: Bearer $env:B01_LLM_API_KEY"
```

要求：

- HTTP 200
- 返回 JSON
- `data` 中包含 `Qwen/Qwen3-4B-AWQ`

## 6. 项目冒烟测试

```powershell
python tools/remote_model_smoke.py
```

报告默认写到：

```text
runtime_remote_model/smoke.json
```

检查内容：

1. 模型列表
2. 最小对话
3. A/B/C/D 选项输出
4. 严格 JSON 输出
5. 延迟、token 用量和结束原因

## 7. Qwen3 调用要求

必须关闭思考链：

```json
{
  "chat_template_kwargs": {
    "enable_thinking": false
  }
}
```

裁决请求固定：

```json
{
  "temperature": 0,
  "max_tokens": 8
}
```

共享 8GB 显存服务建议同时最多 2 路请求，`max_tokens` 不超过 512。

## 8. 常见故障

### Tailscale 能 ping 通，但模型端口连不上

说明问题在模型服务或远程防火墙，不是 Tailscale 登录问题。

请远程机器负责人检查：

```powershell
curl.exe http://127.0.0.1:18001/v1/models `
  -H "Authorization: Bearer <本地Key>"

Get-NetTCPConnection -LocalPort 18001 -State Listen
```

如果本机可访问、远程不可访问，检查：

- 服务是否监听 `0.0.0.0`
- Windows 防火墙是否允许 Tailscale 网段
- 服务守护进程是否正在重启

按团队规则，不要自行重启 Docker 或杀死容器内进程。

### `/v1/models` 返回 401

检查 `B01_LLM_API_KEY` 是否来自私下渠道，是否复制了多余空格。

### 模型输出为空

确认已关闭 `enable_thinking`。不要通过增大 `max_tokens` 掩盖思考链问题。

## 9. 后续验收

冒烟测试只证明服务可用，不证明模型已经完成比赛集成。下一步必须验证：

- 日志中模型调用次数大于 0
- 调用失败数为 0
- 关闭模型裁决后 A 榜或本地验证结果明显下降
- task1/task2 实际样本有模型答案记录
