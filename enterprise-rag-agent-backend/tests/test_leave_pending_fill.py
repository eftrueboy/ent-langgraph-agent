# -*- coding: utf-8 -*-
"""多轮请假补槽：姓名轮次应带上 end_date。"""
from services.intent.classifier_entry import resolve_pending_intent


def test_pending_name_fill_computes_end_date():
    pending = {
        "intent": "submit_leave_approval",
        "params": {
            "days": 3,
            "leave_type": "事假",
            "start_date": "2026-07-01",
            "_anchor_query": "我想请假",
        },
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "我想请假"},
        {"role": "assistant", "content": "请说明请假类型、开始日期和天数。"},
        {"role": "user", "content": "事假，7月1日，3天。"},
        {"role": "assistant", "content": "请问您是谁？"},
    ]
    result = resolve_pending_intent("李四", pending, history=history, known_names=["李四"])
    assert result is not None
    assert result.slots.get("employee_name") == "李四" or result.slots.get("name") == "李四"
    assert result.slots.get("end_date") == "2026-07-03"
    assert result.missing == []


def test_pending_name_fill_liu7():
    pending = {
        "intent": "submit_leave_approval",
        "params": {
            "days": 3,
            "leave_type": "事假",
            "start_date": "2026-07-01",
            "end_date": "2026-07-03",
        },
        "missing_fields": ["employee_name"],
    }
    history = [
        {"role": "user", "content": "事假，7月1，3天"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    result = resolve_pending_intent("刘7", pending, history=history)
    assert result is not None
    assert result.primary_intent == "submit_leave_approval"
    assert result.slots.get("employee_name") == "刘7" or result.slots.get("name") == "刘7"
