# -*- coding: utf-8 -*-
"""出站回答 Guard（Phase 4 热路径）。"""
from __future__ import annotations

import re
from typing import Tuple

DEFAULT_MAX_OUTPUT_LENGTH = 32_000

FALLBACK_OUTPUT_MESSAGE = "抱歉，未能生成有效回答，请稍后重试。"

_CTRL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def sanitize_output(text: str, *, max_length: int = DEFAULT_MAX_OUTPUT_LENGTH) -> str:
    """裁剪长度并去除危险控制字符。"""
    if not text:
        return ""
    cleaned = _CTRL_CHARS.sub("", str(text))
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."


def validate_output(text: str, *, max_length: int = DEFAULT_MAX_OUTPUT_LENGTH) -> Tuple[bool, str]:
    """
    校验出站文本。

    Returns:
        (ok, reason)
    """
    if text is None:
        return False, "empty_output"
    if not str(text).strip():
        return False, "empty_output"
    if len(str(text)) > max_length:
        return False, "output_too_long"
    return True, "ok"


def guard_stream_delta(delta: str) -> str:
    """流式 SSE 单块：仅去除控制字符，不截断总长（由 finalize_output 收尾）。"""
    if not delta:
        return ""
    return _CTRL_CHARS.sub("", str(delta))


def finalize_output(
    text: str,
    *,
    max_length: int = DEFAULT_MAX_OUTPUT_LENGTH,
    fallback: str = FALLBACK_OUTPUT_MESSAGE,
) -> Tuple[str, bool, str]:
    """
    出站热路径：sanitize + validate；失败时返回 fallback。

    Returns:
        (text, ok, reason)
    """
    cleaned = sanitize_output(text, max_length=max_length)
    ok, reason = validate_output(cleaned, max_length=max_length)
    if ok:
        return cleaned, True, reason
    return fallback, False, reason
