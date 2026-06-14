# -*- coding: utf-8 -*-
"""
意图/槽位解析用的「今天」锚点。

pytest session fixture 注入固定日期（如 2026-05-25），避免 CI 跨日导致 flaky。
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Optional, Union

_ReferenceInput = Union[date, str, None]

_REFERENCE: Optional[date] = None


def set_reference_date(value: _ReferenceInput) -> None:
    """设置解析基准日；传 None 恢复为系统当前日期。"""
    global _REFERENCE
    if value is None:
        _REFERENCE = None
        return
    if isinstance(value, str):
        _REFERENCE = datetime.strptime(value.strip()[:10], "%Y-%m-%d").date()
        return
    _REFERENCE = value


def get_reference_date() -> Optional[date]:
    return _REFERENCE


def today() -> date:
    ref = _REFERENCE
    if ref is not None:
        return ref
    return datetime.now().date()


def now() -> datetime:
    """与 today() 对齐的 datetime（保留当前时分秒，仅替换年月日）。"""
    base = datetime.now()
    return base.replace(year=today().year, month=today().month, day=today().day)
