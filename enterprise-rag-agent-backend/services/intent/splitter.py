# -*- coding: utf-8 -*-
"""
Query 拆分模块

【功能】
将用户输入的复杂查询拆分为多个子查询

【分割规则】
1. 按句号/问号分割
2. 按"顺便"/"另外"/"同时"/"并且"分割（保留依赖标记）
3. 按逗号分割

【注意】
- "还有" 不是分隔符，它是"还有多少天"的一部分
"""

import re
from typing import List

from .handlers.checkers import is_leave_submit_request, merge_leave_query_parts
from .rules_config.intent_rules import WEAK_SPLIT_SEPARATORS, has_weak_split_separator


def _has_weak_separator(query: str) -> bool:
    return has_weak_split_separator(query)


def split_query(query: str) -> List[str]:
    """
    分割问题为子句
    
    Args:
        query: 用户输入的查询
    
    Returns:
        分割后的子句列表
    
    Examples:
        >>> split_query("张三的年假还有多少天，顺便帮提交申请")
        ["张三的年假还有多少天", "帮提交申请"]
        
        >>> split_query("年假有几天？婚假多少天")
        ["年假有几天", "婚假多少天"]
    """
    if not query or not query.strip():
        return []

    if is_leave_submit_request(query) and not _has_weak_separator(query):
        return [query.strip()]

    # 1. 按句号和问号分割
    parts = re.split(r'[？?。]', query)
    
    result = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        
        # 2. 检查弱分隔符（不包括"还有"）
        found_sep = None
        for sep in WEAK_SPLIT_SEPARATORS:
            if sep in part:
                found_sep = sep
                break
        
        if found_sep:
            # 按弱分隔符分割
            sub_parts = part.split(found_sep)
            result.extend(
                p.strip().rstrip("，,") for p in sub_parts if p.strip()
            )
        else:
            # 3. 按逗号分割
            comma_parts = re.split(r'[，,]', part)
            result.extend([p.strip() for p in comma_parts if p.strip()])

    result = merge_leave_query_parts(result)
    if (
        len(result) > 1
        and not _has_weak_separator(query)
        and is_leave_submit_request("，".join(result))
    ):
        return ["，".join(result)]
    return result
