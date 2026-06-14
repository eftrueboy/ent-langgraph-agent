# -*- coding: utf-8 -*-
"""规则单源：intent/rules_config.routing"""
from services.intent.rules_config import needs_search, needs_tool_call


def test_rules_single_source():
    assert needs_search("婚假有几天") is True
    assert needs_tool_call("张三的工资") is True


def test_create_initial_state_has_new_fields():
    from services.langgraph_agent.state import create_initial_state

    s = create_initial_state("hi", "s1", prior_history=[])
    assert s["query_type"] is None
    assert s["source_mapping"] == {}
    assert s["search_relevant"] is False
    assert s["dag"] == {}
