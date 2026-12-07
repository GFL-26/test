# -*- coding: utf-8 -*-
"""Smoke-test the Tailscale development model.

Required environment variables:
    B01_LLM_BASE_URL
    B01_LLM_API_KEY
    B01_LLM_MODEL (optional, defaults to Qwen/Qwen3-4B-AWQ)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SRC = PKG / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from remote_llm import RemoteLLMClient, RemoteLLMError, client_from_env


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=PKG / "runtime_remote_model" / "smoke.json",
    )
    args = parser.parse_args()

    report: dict = {
        "checked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url_set": bool(os.environ.get("B01_LLM_BASE_URL")),
        "api_key_set": bool(os.environ.get("B01_LLM_API_KEY")),
        "tests": {},
        "ok": False,
    }
    try:
        client = client_from_env()
        report["model"] = client.model

        health = client.health()
        report["tests"]["health"] = health
        if not health["expected_model_present"]:
            raise RemoteLLMError(
                f"expected model {client.model!r} not in {health['models']!r}"
            )

        basic = client.chat(
            [{"role": "user", "content": "只回复 OK"}],
            max_tokens=16,
            temperature=0.0,
        )
        report["tests"]["basic"] = {
            "content": basic.content,
            "latency_s": round(basic.latency_s, 3),
            "usage": basic.usage,
            "finish_reason": basic.finish_reason,
        }
        if "OK" not in basic.content.upper():
            raise RemoteLLMError(f"basic response is not OK: {basic.content!r}")

        option = client.pick_option(
            "观测：前10分钟高度和速度稳定，无转弯。",
            "A. 巡航保持\nB. 盘旋绕飞\nC. 阶梯型爬升\nD. 加速下降",
        )
        letter = client.extract_option(option.content)
        report["tests"]["option"] = {
            "content": option.content,
            "parsed": letter,
            "latency_s": round(option.latency_s, 3),
            "usage": option.usage,
            "finish_reason": option.finish_reason,
        }
        if letter != "A":
            raise RemoteLLMError(f"option smoke test expected A, got {option.content!r}")

        json_resp = client.chat(
            [
                {
                    "role": "system",
                    "content": "只输出一个合法 JSON 对象，不要 Markdown，不要解释。",
                },
                {
                    "role": "user",
                    "content": '输出 {"status":"ok","source":"remote_model"}',
                },
            ],
            max_tokens=64,
            temperature=0.0,
        )
        try:
            parsed = json.loads(json_resp.content)
            json_ok = parsed.get("status") == "ok"
        except json.JSONDecodeError:
            parsed = None
            json_ok = False
        report["tests"]["json"] = {
            "content": json_resp.content,
            "parsed": parsed,
            "ok": json_ok,
            "latency_s": round(json_resp.latency_s, 3),
            "usage": json_resp.usage,
            "finish_reason": json_resp.finish_reason,
        }
        if not json_ok:
            raise RemoteLLMError(f"strict JSON smoke test failed: {json_resp.content!r}")

        report["ok"] = True
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
