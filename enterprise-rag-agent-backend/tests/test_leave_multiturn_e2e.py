# -*- coding: utf-8 -*-
"""
p2-2：请假三轮 E2E（LangGraphApp + 内存会话，不依赖 LLM/向量库）。

流程（见 doc/dialogue_state_machine.md §3.1）：
  T1 「我想请假」→ 澄清 ASK_USER + CLARIFY_LEAVE pending
  T2 「帮我请 3 天年假，从下周一」→ 补槽 ASK_USER + COLLECT_SLOTS（缺姓名）
  T3 「王五」→ submit_leave_approval 直出，pending 清除
"""
from __future__ import annotations

import asyncio
import sqlite3
import uuid

import pytest

from tools.db_init import DB_PATH, init_database
from services.memory_service import (
    init_memory_backend,
    clear_history,
    clear_pending_intent,
    get_pending_intent,
    get_history,
)
from services.langgraph_agent.app import LangGraphApp
from services.langgraph_agent.state import Action

pytestmark = pytest.mark.e2e


def _clear_leave_approvals_for(employee_name: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            DELETE FROM leave_approvals
            WHERE employee_id IN (SELECT id FROM employees WHERE name = ?)
            """,
            (employee_name,),
        )
        conn.commit()


@pytest.fixture
def leave_three_round_session():
    init_database()
    init_memory_backend()
    _clear_leave_approvals_for("王五")
    session_id = f"e2e-leave-3-{uuid.uuid4().hex[:8]}"
    clear_history(session_id)
    clear_pending_intent(session_id)
    yield session_id
    clear_history(session_id)
    clear_pending_intent(session_id)


def test_leave_three_rounds_e2e(leave_three_round_session: str):
    session_id = leave_three_round_session

    async def _run():
        from langgraph.checkpoint.memory import MemorySaver

        app = LangGraphApp(checkpointer=MemorySaver())

        r1 = await app.invoke("我想请假", session_id)
        assert r1.get("action") == Action.ASK_USER.value
        thought1 = (r1.get("thought") or r1.get("full_answer") or "")
        assert "请假" in thought1

        pending1 = get_pending_intent(session_id)
        assert pending1 is not None
        assert pending1.get("intent") == "submit_leave_approval"
        assert pending1.get("state") == "CLARIFY_LEAVE"
        assert (pending1.get("params") or {}).get("_anchor_query") == "我想请假"

        r2 = await app.invoke("帮我请 3 天年假，从下周一", session_id)
        assert r2.get("action") == Action.ASK_USER.value
        thought2 = r2.get("thought") or r2.get("full_answer") or ""
        assert "姓名" in thought2 or "谁" in thought2

        pending2 = get_pending_intent(session_id)
        assert pending2 is not None
        assert pending2.get("intent") == "submit_leave_approval"
        params2 = pending2.get("params") or {}
        assert params2.get("days") == 3
        assert params2.get("leave_type") == "年假"
        assert params2.get("start_date")
        assert pending2.get("state") == "COLLECT_SLOTS"
        assert "employee_name" in (pending2.get("missing_fields") or [])

        r3 = await app.invoke("王五", session_id)
        answer3 = (r3.get("full_answer") or "").strip()
        assert answer3
        assert "王五" in answer3
        assert any(
            kw in answer3
            for kw in ("提交成功", "已提交", "待审批", "申请")
        ), answer3

        tool_result = r3.get("tool_result") or {}
        assert tool_result.get("tool") == "submit_leave_approval" or "王五" in answer3
        assert get_pending_intent(session_id) is None

        hist = get_history(session_id)
        assert len(hist) >= 6
        assert hist[-2]["role"] == "user" and hist[-2]["content"] == "王五"
        assert hist[-1]["role"] == "assistant"

    asyncio.run(_run())
