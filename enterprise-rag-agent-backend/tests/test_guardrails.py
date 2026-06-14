# -*- coding: utf-8 -*-
from services.guardrails import validate_query, QueryValidationError
from services.guardrails.tool_guard import check_tool_execution_allowed


def test_input_guard_reexport():
    assert validate_query("  hello  ") == "hello"


def test_input_guard_empty():
    import pytest

    with pytest.raises(QueryValidationError):
        validate_query("   ")


def test_tool_guard_facade():
    ok, reason, _ = check_tool_execution_allowed(
        "顺便帮提交",
        {"intent": "submit_reimbursement", "params": {}, "missing_fields": []},
    )
    assert not ok


def test_output_guard_sanitize():
    from services.guardrails import finalize_output, sanitize_output, validate_output

    assert sanitize_output("  hello\x00world  ") == "  helloworld  "
    ok, reason = validate_output("")
    assert not ok and reason == "empty_output"
    ok, _ = validate_output("正常回答")
    assert ok
    text, ok2, _ = finalize_output("有效内容")
    assert ok2 and text == "有效内容"
