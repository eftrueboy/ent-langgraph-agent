# -*- coding: utf-8 -*-
"""S4：执行续跑 action 收口 replan。"""
import pytest

from services.planning.replan import (
    replan_collect_slots,
    replan_dependent_after_rag,
    replan_guard_ask_user,
    find_next_dependent_tool,
)
from services.langgraph_agent.state import Action
from unittest.mock import patch


@pytest.mark.gate
def test_replan_guard_ask_user():
    out = replan_guard_ask_user("请补充信息")
    assert out["action"] == Action.ASK_USER.value


@pytest.mark.gate
def test_find_next_dependent_tool():
    sub = [
        {"task_id": "T1", "route": "rag", "depends_on": []},
        {"task_id": "T2", "route": "tool", "tool_name": "submit_reimbursement", "depends_on": ["T1"]},
    ]
    assert find_next_dependent_tool(sub, ["T1"])["task_id"] == "T2"
    assert find_next_dependent_tool(sub, []) is None


@pytest.mark.gate
def test_replan_dependent_after_rag_missing_slots():
    state = {
        "session_id": "__s4__",
        "query": "报销流程",
        "params": {},
        "sub_tasks": [
            {"task_id": "T1", "route": "rag"},
            {
                "task_id": "T2",
                "route": "tool",
                "tool_name": "submit_reimbursement",
                "depends_on": ["T1"],
                "params": {},
            },
        ],
    }
    with patch(
        "services.write_action_flow.enter_slot_collection",
        return_value="请补充报销信息",
    ) as enter:
        patch_out = replan_dependent_after_rag(state, ["T1"])
        assert patch_out["action"] == Action.ASK_USER.value
        enter.assert_called_once()


@pytest.mark.gate
def test_search_node_uses_replan_not_inline_action():
    """search 节点不再内联写 action/execution_complete 逻辑，统一经 replan_after_rag。"""
    import inspect
    from services.langgraph_agent.nodes import search

    src = inspect.getsource(search.search_node)
    assert "replan_after_rag" in src
    assert "enter_slot_collection" not in src
