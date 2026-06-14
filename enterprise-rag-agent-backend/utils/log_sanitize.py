# -*- coding: utf-8 -*-
"""日志与 trace 脱敏：手机号、身份证、长 query 截断。"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Union

# 11 位手机号（1 开头）
_PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
# 18 位身份证
_ID18_RE = re.compile(r"(?<!\d)(\d{17}[\dXx])(?!\d)")
# 15 位身份证
_ID15_RE = re.compile(r"(?<!\d)(\d{15})(?!\d)")

DEFAULT_QUERY_LOG_MAX = 120


def _mask_phones(text: str) -> str:
    return _PHONE_RE.sub(lambda m: m.group(1)[:3] + "****" + m.group(1)[-4:], text)


def _mask_ids(text: str) -> str:
    text = _ID18_RE.sub(lambda m: m.group(1)[:4] + "**********" + m.group(1)[-4:], text)
    return _ID15_RE.sub(lambda m: m.group(1)[:4] + "*******" + m.group(1)[-4:], text)


def sanitize_text(
    text: Optional[str],
    *,
    max_len: int = DEFAULT_QUERY_LOG_MAX,
) -> str:
    """单段文本脱敏并截断。"""
    if not text:
        return ""
    s = str(text).strip()
    s = _mask_phones(s)
    s = _mask_ids(s)
    if max_len > 0 and len(s) > max_len:
        return s[:max_len] + "…"
    return s


def sanitize_query_for_log(query: str, *, max_len: int = DEFAULT_QUERY_LOG_MAX) -> str:
    return sanitize_text(query, max_len=max_len)


def sanitize_history_for_log(
    history: Optional[List[dict]],
    *,
    max_items: int = 4,
    content_max: int = 80,
) -> List[dict]:
    """对话历史写入 prompt/日志前的脱敏副本。"""
    if not history:
        return []
    out: List[dict] = []
    for row in history[-max_items:]:
        if not isinstance(row, dict):
            continue
        copy = dict(row)
        for key in ("content", "query", "text", "message"):
            if key in copy and copy[key]:
                copy[key] = sanitize_text(str(copy[key]), max_len=content_max)
        out.append(copy)
    return out


def sanitize_record_for_log(record: Dict[str, Any]) -> Dict[str, Any]:
    """意图 trace 落盘前的脱敏副本。"""
    safe = dict(record)
    if "query" in safe:
        safe["query"] = sanitize_query_for_log(str(safe["query"]))
    stages = safe.get("stages")
    if isinstance(stages, list):
        safe["stages"] = [
            {
                **st,
                **{
                    k: sanitize_text(str(v), max_len=80)
                    for k, v in st.items()
                    if k in ("thought", "query", "error", "note") and v
                },
            }
            for st in stages
            if isinstance(st, dict)
        ]
    return safe
