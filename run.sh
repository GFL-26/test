#!/usr/bin/env bash
# 兼容只识别 run.sh 的评测环境：转调 entry.sh
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/entry.sh"
