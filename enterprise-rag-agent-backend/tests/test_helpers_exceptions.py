# -*- coding: utf-8 -*-
import pytest

from services.intent.exceptions import IntentParseError
from services.langgraph_agent.nodes import _helpers


def test_get_employee_names_raises_intent_parse_error_on_bad_employee_payload(monkeypatch):
    monkeypatch.setattr(
        _helpers,
        "query_employee_info",
        lambda: [{"name": "张三"}, {"bad": "payload"}],
    )

    with pytest.raises(IntentParseError):
        _helpers.get_employee_names()
