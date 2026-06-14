# -*- coding: utf-8 -*-
"""「我想请假3天」→ 补姓名「孙七」应写入 employee_name 而非重复追问。"""
from services.dialogue_manager import DialogueState
from services.intent.classifier_pending import resolve_pending_intent


def test_infer_state_leave_3days_is_collect_slots():
    st = DialogueState.infer_state(
        "submit_leave_approval",
        {"_anchor_query": "我想请假3天", "days": 3},
        ["employee_name", "leave_type", "start_date"],
    )
    assert st.value == "COLLECT_SLOTS"


def test_pending_name_after_leave_3days():
    pending = {
        "intent": "submit_leave_approval",
        "state": "COLLECT_SLOTS",
        "params": {"days": 3, "_anchor_query": "我想请假3天"},
        "missing_fields": ["employee_name", "leave_type", "start_date"],
    }
    history = [
        {"role": "user", "content": "我想请假3天"},
        {"role": "assistant", "content": "请问您是谁？请告诉我您的姓名（例如：我是张三）。"},
    ]
    result = resolve_pending_intent(
        "孙七", pending, history=history, known_names=["孙七"]
    )
    assert result is not None
    assert result.slots.get("employee_name") == "孙七" or result.slots.get("name") == "孙七"
    assert "employee_name" not in result.missing
    assert "name" not in result.missing
