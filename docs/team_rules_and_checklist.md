# 团队规则和提交前检查

## 必须遵守

1. 中枢模型只能使用白名单模型。
2. 提交包只填写 `LLM_MODEL`，不填写本机 Base URL 和 API Key。
3. 不把密钥、Tailscale 私网地址、真实数据或权重提交到 Git。
4. 不用关键词表或正则表直接生成选项字母。
5. 不通过修改测试或放宽校验器让结果变绿。
6. 共享模型最多 2 路并发，`max_tokens` 不超过 512。
7. Qwen3 必须关闭思考链，裁决请求使用 `temperature=0`。

## 每次改动汇报四行

```text
改了什么：<文件 + 一句话>
为什么：<对应哪条约束/哪个问题>
验证证据：<命令 + 退出码 + 关键输出>
没做/假设/风险：<明确列出>
```

没有验证证据的改动不视为完成。

## 提交前检查

- [ ] 提交文件样本编号完整且不重复
- [ ] task1 结果只能是 A/B/C/D
- [ ] task2 每题条数严格等于 top_k
- [ ] task2 序号从 1 连续递增
- [ ] 航迹编号存在于官方航迹库
- [ ] top_k 内合规候选比例达到团队阈值
- [ ] 模型调用日志显示调用次数大于 0、失败数 0
- [ ] 关闭模型裁决后本地结果明显下降
- [ ] 人工抽查至少 10 题并记录
- [ ] 提交包不包含内网地址、Key 或真实数据
- [ ] 提交文件 SHA256 已记录

## 文件自检

```powershell
python tools/check_submission.py `
  "$env:B01_OUT\submission.jsonl" `
  --base "$env:B01_DATASET" `
  --zip "$env:B01_OUT\submission.zip"
```

## 远程模型冒烟测试

```powershell
python tools/remote_model_smoke.py
```

通过后才允许继续做实际题目抽样测试。
