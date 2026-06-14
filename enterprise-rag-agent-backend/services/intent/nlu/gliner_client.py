# -*- coding: utf-8 -*-
"""
GLiNER HTTP 客户端。

调用外部 GLiNER 服务（8005 端口）进行命名实体识别。
服务地址通过 Config.GLINER_URL 配置。
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

import httpx

from config import Config

logger = logging.getLogger(__name__)


class GLiNERClient:
    """GLiNER 服务的 HTTP 客户端。"""

    def __init__(self, base_url: str = "", timeout: float = 5.0):
        self.base_url = (base_url or Config.GLINER_URL).rstrip("/")
        self.timeout = timeout

    def extract(
        self,
        text: str,
        labels: Optional[List[str]] = None,
        threshold: float = 0.3,
    ) -> Dict[str, Any]:
        """
        调用 GLiNER 服务进行实体提取。

        Returns:
            {
                "text": str,
                "entities": [{"text": str, "label": str, "score": float, ...}],
                "latency_ms": int
            }
        """
        payload = {"text": text, "labels": labels or [], "threshold": threshold}
        url = f"{self.base_url}/v1/ner"
        start = time.time()
        try:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                logger.info("[GLiNERClient] POST %s payload=%r", url, payload)
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                logger.info("[GLiNERClient] extract response status=%d entities=%d", resp.status_code, len(data.get("entities", [])))
                logger.info("[GLiNERClient] raw_response=%r", data)
            latency_ms = int((time.time() - start) * 1000)
            entities = [
                {
                    "text": e.get("text", ""),
                    "label": e.get("label", ""),
                    "score": float(e.get("score", 0.0)),
                    "start": e.get("start", -1),
                    "end": e.get("end", -1),
                }
                for e in data.get("entities", [])
                if e.get("score", 0.0) >= threshold
            ]
            logger.debug("raw data entities: %r", data.get("entities", []))
            logger.debug(
                "[GLiNERClient] text=%r entities=%d latency=%dms",
                text[:50],
                len(entities),
                latency_ms,
            )
            return {"text": text, "entities": entities, "latency_ms": latency_ms}
        except (httpx.HTTPStatusError, httpx.RequestError, json.JSONDecodeError, KeyError) as exc:
            latency_ms = int((time.time() - start) * 1000)
            logger.warning("[GLiNERClient] error: %s (latency=%dms)", exc, latency_ms)
            return {"text": text, "entities": [], "latency_ms": latency_ms, "error": str(exc)}

    def health_check(self) -> bool:
        url = f"{self.base_url}/health"
        try:
            with httpx.Client(timeout=30.0, trust_env=False) as client:
                resp = client.get(url)
                logger.info("[GLiNERClient] health check: url=%s status=%d", url, resp.status_code)
                return resp.status_code == 200
        except (httpx.HTTPStatusError, httpx.RequestError, json.JSONDecodeError, KeyError) as exc:
            logger.warning("[GLiNERClient] health check failed: url=%s error=%s %s", url, type(exc).__name__, exc)
            return False


# 全局单例
gliner_client = GLiNERClient()
