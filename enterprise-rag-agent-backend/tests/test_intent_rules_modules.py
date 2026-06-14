# -*- coding: utf-8 -*-
"""P0-3：rules_config 按域拆分后行为与聚合层一致。"""
import pytest

from services.intent.rules_config import (
    match_strong_rag_phrase,
    match_reimburse_submit_intent,
    should_skip_split,
    get_clarification_message,
    needs_search,
)
from services.intent.rules_config.rag_phrases import match_strong_rag_phrase as rag_match
from services.intent.rules_config.write_action_rules import match_reimburse_submit_intent as reimb_match
from services.intent.rules_config.split_rules import should_skip_split as split_skip
from services.intent.rules_config.routing_signals import needs_search as signals_search


@pytest.mark.gate
def test_aggregator_matches_submodules():
    assert match_strong_rag_phrase("报销流程是什么") == rag_match("报销流程是什么")
    assert match_reimburse_submit_intent("我想报销，帮我提交一下") == reimb_match(
        "我想报销，帮我提交一下"
    )
    assert should_skip_split("婚假有几天") == split_skip("婚假有几天")
    assert needs_search("婚假有几天") is signals_search("婚假有几天")


@pytest.mark.gate
def test_ambiguous_leave_clarification():
    msg = get_clarification_message("我想请假", reason="ambiguous_leave")
    assert "请假流程" in msg or "提交请假" in msg
