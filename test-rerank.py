#!/usr/bin/env python3
"""Small smoke test for the vLLM OpenAI-compatible rerank endpoint."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request


URL = os.getenv("RERANK_URL", "http://127.0.0.1:8001/v1/rerank")
MODEL = os.getenv("RERANK_MODEL", "qwen3-reranker-0.6b")

payload = {
    "model": MODEL,
    "query": "Thủ đô của Việt Nam là gì?",
    "documents": [
        "Python là một ngôn ngữ lập trình phổ biến.",
        "Hà Nội là thủ đô của Việt Nam.",
        "Thành phố Hồ Chí Minh là trung tâm kinh tế lớn.",
    ],
    "top_n": 3,
}

request = urllib.request.Request(
    URL,
    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    headers={
        "Accept": "application/json",
        "Content-Type": "application/json",
    },
    method="POST",
)

try:
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
except urllib.error.HTTPError as exc:
    print(exc.read().decode("utf-8", errors="replace"))
    raise SystemExit(f"HTTP {exc.code}") from exc
except urllib.error.URLError as exc:
    raise SystemExit(f"Cannot connect to {URL}: {exc.reason}") from exc

print(json.dumps(result, ensure_ascii=False, indent=2))
