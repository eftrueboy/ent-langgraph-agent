# -*- coding: utf-8 -*-
"""
工具意图判断谓词函数（无 BaseToolHandler 依赖）。

【设计原则】
- 所有函数均为无状态纯函数，不依赖任何 Handler 实例
- 本模块作为 intent 核心模块与 handlers 之间的边界
- 用于 type_rules、embedding_fallback、splitter 等模块，
  避免这些模块直接导入 handlers 子模块

【使用方式】
```python
from services.intent.handlers.checkers import is_leave_submit_request
```
"""
from __future__ import annotations

import re
from typing import List


# ---------------------------------------------------------------------------
# 请假意图模式（与 leave_handler.py 中的 LEAVE_SUBMIT_PATTERNS 保持同步）
# ---------------------------------------------------------------------------

_LEAVE_SUBMIT_PATTERNS: List[re.Pattern] = [
    re.compile(r"帮(?:我|忙)?请\s*\d+\s*天"),
    re.compile(r"帮(?:我|忙)?请\s*\d+\s*天(?:的)?(?:年|事|病|婚|产)?假"),
    re.compile(r"请\s*\d+\s*天(?:的)?(?:年|事|病|婚|产)?假"),
    re.compile(r"请(?:年|事|病|婚|产)?假\s*\d+\s*天"),
    re.compile(r"帮(?:我|忙)?(?:请|安排|提交).{0,12}(?:年假|病假|事假|婚假|产假)"),
    re.compile(r"(?:提交|申请).{0,8}(?:请假|休假)"),
    re.compile(r"发起.{0,4}请假.{0,4}审批"),
    re.compile(r"创建.{0,4}请假.{0,4}工单"),
    re.compile(r"申请.{0,4}(?:年|事|病|婚|产)?假\s*(?:两|二|\d+)\s*天"),
    re.compile(r"帮(?:我|忙)?申请.{0,6}(?:年假|病假|事假|婚假|产假)"),
    re.compile(r"^(?:今天|明天)请假$"),
    # 补漏: 帮<name>提交<天数><假期类型>（帮孙攻提交1天年假申请）
    re.compile(r"帮[\u4e00-\u9fa5]{2,4}提交\s*\d+\s*天.{0,10}假"),
]


# ---------------------------------------------------------------------------
# 日期片段判断
# ---------------------------------------------------------------------------

_DATE_FRAGMENT = re.compile(
    r"^(?:从|自)?(?:下)?(?:周|星期)[一二三四五六日天]|"
    r"^(?:从|自)?(?:明|后)天|"
    r"^(?:从|自)?\d{4}[-/年]\d{1,2}|"
    r"^\d{1,2}月\d{1,2}日?"
)


def is_leave_date_fragment(part: str) -> bool:
    """判断是否为请假日期片段（不依赖任何 Handler）。"""
    p = (part or "").strip()
    return bool(p and _DATE_FRAGMENT.match(p))


# ---------------------------------------------------------------------------
# 请假意图判断
# ---------------------------------------------------------------------------

def is_leave_submit_request(query: str) -> bool:
    """
    判断是否为请假提交请求（不依赖任何 Handler）。

    与 leave_handler.LeaveHandler.is_leave_submit_request 逻辑一致。
    Handler 内部调用本函数以保持同步。
    """
    q = (query or "").strip()
    if not q:
        return False
    for pat in _LEAVE_SUBMIT_PATTERNS:
        if pat.search(q):
            return True
    return False


# ---------------------------------------------------------------------------
# Query 拆分合并
# ---------------------------------------------------------------------------

def merge_leave_query_parts(parts: List[str]) -> List[str]:
    """
    将「帮我请3天年假」与「从下周一」等时间片段合并为一句。

    不依赖任何 Handler（纯函数版本）。
    Handler 内部调用本函数以保持同步。
    """
    if len(parts) < 2:
        return parts
    merged: List[str] = []
    i = 0
    while i < len(parts):
        cur = parts[i]
        if i + 1 < len(parts) and is_leave_date_fragment(parts[i + 1]):
            merged.append(f"{cur}，{parts[i + 1]}")
            i += 2
            continue
        merged.append(cur)
        i += 1
    if len(merged) == 1 and is_leave_submit_request(merged[0]):
        return merged
    if is_leave_submit_request("，".join(parts)):
        if (
            len(parts) >= 2
            and all(not is_leave_submit_request(p) for p in parts[:-1])
            and is_leave_submit_request(parts[-1])
        ):
            return merged
        return ["，".join(parts)]
    return merged
