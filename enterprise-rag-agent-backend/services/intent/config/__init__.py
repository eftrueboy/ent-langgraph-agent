# -*- coding: utf-8 -*-
"""
意图模块配置包。
"""
from services.intent.rules_loader import RuleLoader, get_rule_loader, load_rules_from_yaml

__all__ = [
    "RuleLoader",
    "get_rule_loader",
    "load_rules_from_yaml",
]
