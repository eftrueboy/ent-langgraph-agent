# -*- coding: utf-8 -*-
"""请假参数解析：使用 Handler 模式（基于 handlers/leave_handler.py）。"""
from services.intent.handlers.leave_handler import (
    ensure_leave_end_date,
    parse_leave_submit_params,
)
from services.intent.person_name import extract_bare_name


def test_parse_month_day_without_ri():
    params = parse_leave_submit_params("事假，7月1，3天")
    assert params.get("start_date", "").endswith("-07-01")
    assert params.get("end_date")


def test_extract_bare_name_alphanumeric():
    assert extract_bare_name("刘7") == "刘7"
    assert extract_bare_name("张三") == "张三"


def test_parse_month_day_and_end_date():
    params = parse_leave_submit_params("事假，7月1日，3天。")
    assert params["leave_type"] == "事假"
    assert params["days"] == 3
    assert params["start_date"]
    assert params["end_date"]
    assert params["start_date"].endswith("-07-01")
    from datetime import datetime, timedelta

    start = datetime.strptime(params["start_date"], "%Y-%m-%d")
    end = datetime.strptime(params["end_date"], "%Y-%m-%d")
    assert (end - start).days == 2


def test_ensure_end_date_from_pending_slots():
    params = ensure_leave_end_date(
        {"leave_type": "事假", "days": 3, "start_date": "2026-07-01"}
    )
    assert params["end_date"] == "2026-07-03"


def test_tool_validation_derives_end_date():
    from tools.tool_validation import validate_and_normalize_tool_call

    ok, err, normalized = validate_and_normalize_tool_call(
        {
            "tool": "submit_leave_approval",
            "args": {
                "employee_name": "李四",
                "leave_type": "事假",
                "start_date": "2026-07-01",
                "days": 3,
            },
        }
    )
    assert ok, err
    assert normalized["args"]["end_date"] == "2026-07-03"

    p = {
        "days": 3,
        "start_date": "2026-07-01",
        "end_date": "2026-07-03",
    }
    assert ensure_leave_end_date(p)["end_date"] == "2026-07-03"
