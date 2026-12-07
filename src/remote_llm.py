# -*- coding: utf-8 -*-
"""OpenAI-compatible remote model client for development integration.

The remote endpoint is for local development only. Submission code must keep
B01_LLM_BASE_URL and B01_LLM_API_KEY empty; the evaluator replaces the gateway.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class RemoteLLMError(RuntimeError):
    pass


@dataclass
class ChatResult:
    content: str
    model: str
    latency_s: float
    usage: dict[str, Any]
    finish_reason: str | None


class RemoteLLMClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str = "Qwen/Qwen3-4B-AWQ",
        timeout: float = 60.0,
    ) -> None:
        if not base_url:
            raise RemoteLLMError("B01_LLM_BASE_URL is empty")
        if not api_key:
            raise RemoteLLMError("B01_LLM_API_KEY is empty")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = float(timeout)

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            method=method,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RemoteLLMError(f"HTTP {exc.code}: {detail[:1000]}") from exc
        except urllib.error.URLError as exc:
            raise RemoteLLMError(f"connection failed: {exc.reason}") from exc
        except TimeoutError as exc:
            raise RemoteLLMError(f"request timed out after {self.timeout:.0f}s") from exc
        latency = time.perf_counter() - started
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RemoteLLMError(f"invalid JSON response: {raw[:500]}") from exc
        data["_client_latency_s"] = latency
        return data

    def list_models(self) -> list[str]:
        data = self._request("GET", "/models")
        return [str(item.get("id")) for item in data.get("data", []) if item.get("id")]

    def health(self) -> dict[str, Any]:
        started = time.perf_counter()
        models = self.list_models()
        return {
            "ok": True,
            "models": models,
            "expected_model_present": self.model in models,
            "latency_s": round(time.perf_counter() - started, 3),
        }

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
    ) -> ChatResult:
        if max_tokens > 512:
            raise ValueError("max_tokens must be <= 512 for the shared 8GB development server")
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        data = self._request("POST", "/chat/completions", payload)
        choices = data.get("choices") or []
        if not choices:
            raise RemoteLLMError(f"response has no choices: {data}")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        return ChatResult(
            content=content.strip(),
            model=str(data.get("model", self.model)),
            latency_s=float(data.get("_client_latency_s", 0.0)),
            usage=dict(data.get("usage") or {}),
            finish_reason=choice.get("finish_reason"),
        )

    def pick_option(self, evidence: str, options: str) -> ChatResult:
        system = (
            "你是航迹语义裁决器。根据数值证据判断哪个选项最符合观测。"
            "只输出一个字母 A、B、C 或 D，不要解释，不要输出思考过程。"
        )
        user = f"证据：\n{evidence}\n\n候选：\n{options}\n\n只输出一个字母。"
        return self.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=8,
            temperature=0.0,
        )

    @staticmethod
    def extract_option(content: str) -> str | None:
        match = re.search(r"(?<![A-Za-z])[A-D](?![A-Za-z])", content.upper())
        return match.group(0) if match else None


def client_from_env(model: str = "Qwen/Qwen3-4B-AWQ", timeout: float = 60.0) -> RemoteLLMClient:
    import os

    return RemoteLLMClient(
        base_url=os.environ.get("B01_LLM_BASE_URL", ""),
        api_key=os.environ.get("B01_LLM_API_KEY", ""),
        model=os.environ.get("B01_LLM_MODEL", model),
        timeout=float(os.environ.get("B01_LLM_TIMEOUT", str(timeout))),
    )
