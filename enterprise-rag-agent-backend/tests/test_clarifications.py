# -*- coding: utf-8 -*-
"""澄清文案与现网写操作能力一致。"""
import pytest

from services.intent.rules_config.clarifications import (
    CLARIFICATION_GENERIC_SUBMIT,
    CLARIFICATION_REIMBURSE_SUBMIT,
    get_clarification_message,
)


@pytest.mark.gate
def test_generic_submit_mentions_both_leave_and_reimburse():
    assert "请假" in CLARIFICATION_GENERIC_SUBMIT
    assert "报销" in CLARIFICATION_GENERIC_SUBMIT
    assert "暂不支持" not in CLARIFICATION_GENERIC_SUBMIT


@pytest.mark.gate
def test_reimburse_submit_clarification_allows_online_submit():
    assert "暂不支持" not in CLARIFICATION_REIMBURSE_SUBMIT
    assert "报销" in CLARIFICATION_REIMBURSE_SUBMIT


@pytest.mark.gate
def test_get_clarification_no_reimburse_context():
    msg = get_clarification_message("帮我提交", reason="no_reimburse_context")
    assert msg == CLARIFICATION_REIMBURSE_SUBMIT
