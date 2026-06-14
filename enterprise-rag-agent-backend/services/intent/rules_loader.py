# -*- coding: utf-8 -*-
"""
意图分类规则配置（YAML 驱动）。

【设计目标】
- 规则配置化，非开发人员也可调整意图分类行为
- 支持 YAML 加载，与现有 Python 规则共存
- 保持向后兼容

【YAML 格式】
```yaml
rules:
  - name: "strong_rag_phrase"
    priority: 20
    match_type: "phrase"
    match_value: "公司制度"
    query_type: "rag_query"
    high: true
  - name: "leave_submit"
    priority: 60
    match_type: "function"
    match_value: "is_leave_submit_request"
    query_type: "tool_action"
    tool_name: "submit_leave_approval"
    high: true
```

【match_type 选项】
- phrase: 短语匹配 (in query)
- regex: 正则匹配
- function: 函数调用 (从 rules_config 导入)
- keyword_list: 关键词列表匹配
"""
from __future__ import annotations

import os
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import yaml

from .models import ConfidenceLevel, QueryType

# 配置目录
_CONFIG_DIR = os.path.dirname(os.path.abspath(__file__))
_RULES_YAML_PATH = os.path.join(_CONFIG_DIR, "config", "rules.yaml")


class RuleMatchType:
    """匹配类型枚举。"""
    PHRASE = "phrase"
    REGEX = "regex"
    FUNCTION = "function"
    KEYWORD_LIST = "keyword_list"


# ---------------------------------------------------------------------------
# 内置匹配函数映射
# ---------------------------------------------------------------------------

def _load_match_functions():
    """懒加载匹配函数（避免循环导入）。"""
    from .rules_config import (
        ACTION_KEYWORDS,
        KNOWLEDGE_OBJECTS,
        PERSONAL_LEAVE_REGEX,
        RAG_PHRASES,
        TOOL_KEYWORDS,
        has_leave_action_context,
        has_reimburse_action_context,
        match_ambiguous_action_intent,
        match_attendance_policy_inquiry,
        match_employee_info_inquiry,
        match_employee_leave_inquiry,
        match_reimburse_submit_intent,
        match_strong_rag_phrase,
        match_strong_tool_phrase,
        match_unscoped_submit_intent,
        needs_search,
        needs_tool_call,
    )
    from .handlers.checkers import is_leave_submit_request

    return {
        "is_leave_submit_request": is_leave_submit_request,
        "match_strong_rag_phrase": match_strong_rag_phrase,
        "match_strong_tool_phrase": match_strong_tool_phrase,
        "match_reimburse_submit_intent": match_reimburse_submit_intent,
        "match_unscoped_submit_intent": match_unscoped_submit_intent,
        "match_ambiguous_action_intent": match_ambiguous_action_intent,
        "match_employee_info_inquiry": match_employee_info_inquiry,
        "match_employee_leave_inquiry": match_employee_leave_inquiry,
        "match_attendance_policy_inquiry": match_attendance_policy_inquiry,
        "has_leave_action_context": has_leave_action_context,
        "has_reimburse_action_context": has_reimburse_action_context,
        "needs_search": needs_search,
        "needs_tool_call": needs_tool_call,
        "PERSONAL_LEAVE_REGEX": lambda q: bool(PERSONAL_LEAVE_REGEX.search(q)),
    }


_MATCH_FUNCTIONS: Optional[Dict[str, Callable]] = None


def _get_match_functions() -> Dict[str, Callable]:
    global _MATCH_FUNCTIONS
    if _MATCH_FUNCTIONS is None:
        _MATCH_FUNCTIONS = _load_match_functions()
    return _MATCH_FUNCTIONS


# ---------------------------------------------------------------------------
# 规则配置类
# ---------------------------------------------------------------------------

class RuleConfig:
    """规则配置。"""

    def __init__(
        self,
        name: str,
        priority: int,
        match_type: str,
        match_value: Any,
        query_type: str,
        tool_name: Optional[str] = None,
        high: bool = False,
        low_confidence: float = 0.0,
        keywords: Optional[List[str]] = None,
        context_required: bool = False,
    ):
        self.name = name
        self.priority = priority
        self.match_type = match_type
        self.match_value = match_value
        self.query_type = QueryType.from_string(query_type)
        self.tool_name = tool_name
        self.high = high
        self.low_confidence = low_confidence
        self.keywords = keywords or []
        self.context_required = context_required

    def match(self, query: str, context: Optional[str] = None) -> bool:
        """判断查询是否匹配此规则。"""
        if self.match_type == RuleMatchType.PHRASE:
            return self.match_value in query
        elif self.match_type == RuleMatchType.REGEX:
            return bool(re.search(self.match_value, query))
        elif self.match_type == RuleMatchType.FUNCTION:
            func = _get_match_functions().get(self.match_value)
            if func:
                if self.context_required and context:
                    return bool(func(query, context=context))
                return bool(func(query))
            return False
        elif self.match_type == RuleMatchType.KEYWORD_LIST:
            return any(kw in query for kw in self.keywords)
        return False

    def get_confidence(self, base_level: ConfidenceLevel, base_confidence: float) -> Tuple[ConfidenceLevel, float]:
        """根据规则配置计算置信度。"""
        if self.low_confidence > 0:
            return ConfidenceLevel.LOW, self.low_confidence
        if self.high:
            return ConfidenceLevel.HIGH, max(base_confidence, 0.85)
        return base_level, base_confidence

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典。"""
        return {
            "name": self.name,
            "priority": self.priority,
            "match_type": self.match_type,
            "match_value": self.match_value,
            "query_type": self.query_type.value,
            "tool_name": self.tool_name,
            "high": self.high,
            "low_confidence": self.low_confidence,
            "keywords": self.keywords,
            "context_required": self.context_required,
        }


# ---------------------------------------------------------------------------
# 规则加载器
# ---------------------------------------------------------------------------

class RuleLoader:
    """
    规则加载器。

    从 YAML 文件加载规则配置。
    """

    def __init__(self, yaml_path: Optional[str] = None):
        self.yaml_path = yaml_path or _RULES_YAML_PATH
        self._rules: List[RuleConfig] = []
        self._loaded = False

    def load(self, force: bool = False) -> List[RuleConfig]:
        """加载规则。"""
        if self._loaded and not force:
            return self._rules

        if not os.path.exists(self.yaml_path):
            self._loaded = True
            return self._rules

        with open(self.yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        self._rules = []
        for item in data.get("rules", []):
            rule = RuleConfig(
                name=item["name"],
                priority=item["priority"],
                match_type=item["match_type"],
                match_value=item["match_value"],
                query_type=item["query_type"],
                tool_name=item.get("tool_name"),
                high=item.get("high", False),
                low_confidence=item.get("low_confidence", 0.0),
                keywords=item.get("keywords", []),
                context_required=item.get("context_required", False),
            )
            self._rules.append(rule)

        # 按优先级排序
        self._rules.sort(key=lambda r: r.priority)
        self._loaded = True
        return self._rules

    def get_rules(self, force: bool = False) -> List[RuleConfig]:
        """获取规则列表。"""
        if not self._loaded:
            self.load(force)
        return self._rules

    def find_match(
        self,
        query: str,
        context: Optional[str] = None,
        base_level: ConfidenceLevel = ConfidenceLevel.MEDIUM,
        base_confidence: float = 0.5,
    ) -> Optional[Tuple[RuleConfig, ConfidenceLevel, float]]:
        """
        查找匹配的规则。

        Returns:
            (RuleConfig, ConfidenceLevel, confidence) 或 None
        """
        for rule in self.get_rules():
            if rule.match(query, context):
                level, conf = rule.get_confidence(base_level, base_confidence)
                return rule, level, conf
        return None

    def add_rule(self, rule: RuleConfig) -> None:
        """添加规则（内存中）。"""
        self._rules.append(rule)
        self._rules.sort(key=lambda r: r.priority)

    def remove_rule(self, name: str) -> bool:
        """移除规则（内存中）。"""
        for i, rule in enumerate(self._rules):
            if rule.name == name:
                self._rules.pop(i)
                return True
        return False


# ---------------------------------------------------------------------------
# 全局实例
# ---------------------------------------------------------------------------

_rule_loader: Optional[RuleLoader] = None


def get_rule_loader() -> RuleLoader:
    """获取全局规则加载器。"""
    global _rule_loader
    if _rule_loader is None:
        _rule_loader = RuleLoader()
    return _rule_loader


def load_rules_from_yaml(yaml_path: Optional[str] = None) -> List[RuleConfig]:
    """从 YAML 加载规则（快捷函数）。"""
    loader = RuleLoader(yaml_path) if yaml_path else get_rule_loader()
    return loader.load()


# ---------------------------------------------------------------------------
# 默认规则配置（当 YAML 文件不存在时使用）
# ---------------------------------------------------------------------------

DEFAULT_RULES: List[Dict[str, Any]] = [
    {
        "name": "personal_leave_balance",
        "priority": 10,
        "match_type": "function",
        "match_value": "PERSONAL_LEAVE_REGEX",
        "query_type": "tool_query",
        "tool_name": "query_leave_balance",
        "high": True,
    },
    {
        "name": "strong_rag_phrase",
        "priority": 20,
        "match_type": "function",
        "match_value": "match_strong_rag_phrase",
        "query_type": "rag_query",
        "high": True,
    },
    {
        "name": "leave_submit",
        "priority": 60,
        "match_type": "function",
        "match_value": "is_leave_submit_request",
        "query_type": "tool_action",
        "tool_name": "submit_leave_approval",
        "high": True,
    },
    {
        "name": "reimburse_submit",
        "priority": 40,
        "match_type": "function",
        "match_value": "match_reimburse_submit_intent",
        "query_type": "tool_action",
        "tool_name": "submit_reimbursement",
        "high": True,
    },
    {
        "name": "employee_info_inquiry",
        "priority": 110,
        "match_type": "function",
        "match_value": "match_employee_info_inquiry",
        "query_type": "tool_query",
        "tool_name": "query_employee_info",
        "high": True,
    },
]
