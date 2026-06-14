# -*- coding: utf-8 -*-
"""入站 query 校验（ind-11 Phase C：Guard 统一入口）。"""
from __future__ import annotations

from constants import MAX_QUERY_LENGTH


class QueryValidationError(ValueError):
    """query 不合法。"""

    def __init__(self, message: str, *, code: str = "query_invalid"):
        super().__init__(message)
        self.code = code


def validate_query(query: str, *, max_length: int = MAX_QUERY_LENGTH) -> str:
    """
    规范化并校验用户 query。

    Raises:
        QueryValidationError: 空或过长
    """
    q = (query or "").strip()
    if not q:
        raise QueryValidationError("问题不能为空", code="query_empty")
    if len(q) > max_length:
        raise QueryValidationError(
            f"问题长度不能超过 {max_length} 字（当前 {len(q)} 字）",
            code="query_too_long",
        )
    return q
