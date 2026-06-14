# -*- coding: utf-8 -*-
"""
报销多轮 E2E（LangGraphApp + 内存会话，不依赖 LLM/向量库）。

  T1 「我想报销，帮我提交一下」→ 补姓名 ASK_USER + COLLECT_SLOTS
  T2 「赵六」→ 补费用类型/金额 ASK_USER
  T3 「差旅费，500元」→ submit_reimbursement 直出，pending 清除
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


def _clear_reimburse_for(employee_name: str) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            DELETE FROM reimbursement_approvals
            WHERE employee_id IN (SELECT id FROM employees WHERE name = ?)
            """,
            (employee_name,),
        )
        conn.commit()


@pytest.fixture
def reimburse_three_round_session():
    init_database()
    init_memory_backend()
    _clear_reimburse_for("赵六")
    session_id = f"e2e-reimburse-3-{uuid.uuid4().hex[:8]}"
    clear_history(session_id)
    clear_pending_intent(session_id)
    yield session_id
    clear_history(session_id)
    clear_pending_intent(session_id)


def test_reimburse_three_rounds_e2e(reimburse_three_round_session: str):
    session_id = reimburse_three_round_session

    async def _run():
        from langgraph.checkpoint.memory import MemorySaver

        app = LangGraphApp(checkpointer=MemorySaver())

        r1 = await app.invoke("我想报销，帮我提交一下", session_id)
        assert r1.get("action") == Action.ASK_USER.value
        thought1 = r1.get("thought") or r1.get("full_answer") or ""
        assert "姓名" in thought1 or "谁" in thought1

        pending1 = get_pending_intent(session_id)
        assert pending1 is not None
        assert pending1.get("intent") == "submit_reimbursement"
        assert pending1.get("state") == "COLLECT_SLOTS"
        anchor = (pending1.get("params") or {}).get("_anchor_query", "")
        assert "报销" in anchor

        r2 = await app.invoke("赵六", session_id)
        assert r2.get("action") == Action.ASK_USER.value
        thought2 = r2.get("thought") or r2.get("full_answer") or ""
        assert any(k in thought2 for k in ("费用", "金额", "报销"))

        pending2 = get_pending_intent(session_id)
        assert pending2 is not None
        assert pending2.get("intent") == "submit_reimbursement"
        assert pending2.get("state") == "COLLECT_SLOTS"
        params2 = pending2.get("params") or {}
        assert params2.get("employee_name") == "赵六" or params2.get("name") == "赵六"

        r3 = await app.invoke("差旅费，500元", session_id)
        answer3 = (r3.get("full_answer") or "").strip()
        assert answer3
        assert "赵六" in answer3
        assert any(
            kw in answer3 for kw in ("提交成功", "已提交", "待审批", "报销")
        ), answer3

        assert get_pending_intent(session_id) is None
        hist = get_history(session_id)
        assert len(hist) >= 6

    asyncio.run(_run())


def test_reimburse_name_after_anchor_skips_dag_search(reimburse_three_round_session: str):
    """「我想报销，帮我提交一下」+ 姓名 不应触发 DEPENDENT_TASKS 检索。"""
    session_id = reimburse_three_round_session

    async def _run():
        from langgraph.checkpoint.memory import MemorySaver

        app = LangGraphApp(checkpointer=MemorySaver())
        r1 = await app.invoke("我想报销，帮我提交一下", session_id)
        assert r1.get("action") == Action.ASK_USER.value

        r2 = await app.invoke("赵六", session_id)
        assert r2.get("action") == Action.ASK_USER.value
        thought = r2.get("thought") or r2.get("full_answer") or ""
        assert "制度" not in thought and "检索" not in thought
        assert any(k in thought for k in ("费用", "金额", "报销"))

    asyncio.run(_run())


def test_generic_submit_then_meal_reimburse_e2e(reimburse_three_round_session: str):
    """「顺便帮提交」澄清后用户给出完整报销句 → 直接走 submit_reimbursement。"""
    session_id = reimburse_three_round_session
    _clear_reimburse_for("李四")

    async def _run():
        from langgraph.checkpoint.memory import MemorySaver

        app = LangGraphApp(checkpointer=MemorySaver())
        r1 = await app.invoke("顺便帮提交", session_id)
        assert r1.get("action") == Action.ASK_USER.value
        assert get_pending_intent(session_id) is not None

        r2 = await app.invoke("我想报销餐费 150 元", session_id)
        assert r2.get("action") == Action.ASK_USER.value
        thought = r2.get("thought") or r2.get("full_answer") or ""
        assert "姓名" in thought or "谁" in thought

        r3 = await app.invoke("李四", session_id)
        answer = r3.get("full_answer") or ""
        assert "150" in answer
        assert "餐费" in answer
        assert get_pending_intent(session_id) is None

    asyncio.run(_run())
