# -*- coding: utf-8 -*-
"""
规则配置 YAML 加载器（Phase 3）。

将 services/intent/config/rules.yaml 加载为 Python 对象，
提供与现有 rules_config/* 常量一致的 API。
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_CONFIG_DIR = Path(__file__).parent
_RULES_PATH = _CONFIG_DIR / "rules.yaml"


@lru_cache(maxsize=1)
def _load_yaml() -> Dict[str, Any]:
    with open(_RULES_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_strong_rag_phrases() -> List[str]:
    return list(_load_yaml()["strong_rag_phrases"])


@lru_cache(maxsize=1)
def _compiled_strong_rag_regexes() -> List[re.Pattern]:
    return [re.compile(p) for p in _load_yaml()["strong_rag_regexes"]]


def match_strong_rag_phrase(query: str) -> Optional[str]:
    if not query:
        return None
    for phrase in get_strong_rag_phrases():
        if phrase in query:
            return phrase
    for pat in _compiled_strong_rag_regexes():
        m = pat.search(query)
        if m:
            return m.group(0)
    return None


def get_strong_tool_phrases() -> List[str]:
    return list(_load_yaml()["strong_tool_phrases"])


def match_strong_tool_phrase(query: str) -> Optional[str]:
    if not query:
        return None
    for phrase in get_strong_tool_phrases():
        if phrase in query:
            return phrase
    return None


def get_rag_phrases() -> List[str]:
    return list(_load_yaml()["rag_phrases"])


def get_knowledge_objects() -> List[str]:
    return list(_load_yaml()["knowledge_objects"])


def get_ambiguous_leave_exact() -> List[str]:
    return list(_load_yaml()["ambiguous_leave_exact"])


def get_clarification_message(reason: Optional[str]) -> str:
    messages = _load_yaml()["clarification_messages"]
    if reason in ("no_reimburse_context",):
        return messages["reimburse_submit"]
    if reason == "ambiguous_generic_submit":
        return messages["generic_submit"]
    if reason in ("no_leave_submit_context", "unknown_tool", "not_a_tool"):
        return messages["generic_submit"]
    if reason == "ambiguous_leave":
        return messages["leave"]
    return messages["generic"]


@lru_cache(maxsize=1)
def get_type_rules_config() -> List[Dict[str, Any]]:
    return list(_load_yaml()["type_rules"])


def get_type_rule_names_by_query_type(query_type: str) -> List[str]:
    rules = get_type_rules_config()
    return [r["name"] for r in rules if r["query_type"] == query_type]
