"""Thin OpenAI-compatible client for Meta's open-weight Muse Spark Open.

Any provider that serves `muse-spark-open` behind an OpenAI-compatible
endpoint works (Nebius Token Factory, Baseten, Fireworks, Modal, OpenRouter...).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

BASE_URL = os.getenv("MUSE_BASE_URL", "https://api.tokenfactory.nebius.com/v1")
MODEL = os.getenv("MUSE_MODEL", "meta-models/muse-spark-open")
API_KEY = os.getenv("MUSE_API_KEY", "")


class LLMError(RuntimeError):
    """Model failure with safe metadata; never include provider response bodies."""

    def __init__(self, code: str, upstream_status: int | None = None):
        self.code = code
        self.upstream_status = upstream_status
        super().__init__(code)


def chat(messages: list[dict[str, Any]], *, tools: list[dict] | None = None,
         max_tokens: int = 4096, temperature: float = 0.2,
         json_mode: bool = False, retries: int = 3) -> dict[str, Any]:
    """Call Muse Spark Open and return the assistant message dict."""
    body: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    headers = {"Content-Type": "application/json"}
    if not API_KEY.strip():
        raise LLMError("missing_api_key")
    headers["Authorization"] = f"Bearer {API_KEY}"
    last = LLMError("upstream_unavailable")
    for attempt in range(max(1, retries)):
        try:
            r = httpx.post(f"{BASE_URL}/chat/completions", json=body,
                           headers=headers, timeout=180)
        except (httpx.TimeoutException, httpx.TransportError):
            last = LLMError("upstream_connection")
        else:
            status = r.status_code
            if status in (401, 403):
                raise LLMError("upstream_auth", status)
            if status == 404:
                raise LLMError("upstream_not_found", status)
            if status == 429:
                last = LLMError("upstream_rate_limited", status)
            elif status >= 500:
                last = LLMError("upstream_unavailable", status)
            elif status >= 300:
                raise LLMError("upstream_rejected_request", status)
            else:
                try:
                    data = r.json()
                    msg = data["choices"][0]["message"]
                    if not isinstance(msg, dict):
                        raise TypeError("invalid message")
                    msg["_usage"] = data.get("usage", {})
                    msg["_finish"] = data["choices"][0].get("finish_reason")
                except (ValueError, KeyError, IndexError, TypeError):
                    raise LLMError("upstream_invalid_response", status) from None
                return msg
        if attempt + 1 < retries:
            time.sleep(1.5 * (attempt + 1))
    raise last


def extract_json(text: str) -> Any:
    """Pull the first JSON object out of a model reply (tolerates ``` fences)."""
    if not text:
        raise ValueError("empty reply")
    t = text.strip()
    if "```" in t:
        parts = t.split("```")
        for p in parts[1::2]:
            p = p.split("\n", 1)[1] if p.lstrip().startswith(("json", "JSON")) else p
            try:
                return json.loads(p)
            except json.JSONDecodeError:
                continue
    start = t.find("{")
    end = t.rfind("}")
    if start >= 0 and end > start:
        return json.loads(t[start:end + 1])
    raise ValueError("no JSON found")
