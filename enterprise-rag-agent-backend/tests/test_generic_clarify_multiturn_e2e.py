# -*- coding: utf-8 -*-
"""
G2 模糊澄清多轮 E2E：「帮我查一下」→ CLARIFY_GENERIC pending → 补充明确意图。
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from services.memory_service import (
    init_memory_backend,
    clear_history,
    clear_pending_intent,
    get_pending_intent,
)
from services.langgraph_agent.app import LangGraphApp
from services.langgraph_agent.state import Action

pytestmark = pytest.mark.e2e


@pytest.fixture
def generic_clarify_session():
    init_memory_backend()
    session_id = f"e2e-generic-{uuid.uuid4().hex[:8]}"
    clear_history(session_id)
    clear_pending_intent(session_id)
    yield session_id
    clear_history(session_id)
    clear_pending_intent(session_id)


def test_generic_clarify_then_salary_query(generic_clarify_session: str):
    session_id = generic_clarify_session

    async def _run():
        from langgraph.checkpoint.memory import MemorySaver

        app = LangGraphApp(checkpointer=MemorySaver())

        r1 = await app.invoke("帮我查一下", session_id)
        assert r1.get("action") == Action.ASK_USER.value

        pending1 = get_pending_intent(session_id)
        assert pending1 is not None
        assert pending1.get("state") == "CLARIFY_GENERIC"
        assert (pending1.get("params") or {}).get("_anchor_query") == "帮我查一下"

        r2 = await app.invoke("张三的工资", session_id)
        answer2 = (r2.get("full_answer") or r2.get("thought") or "").strip()
        assert answer2
        assert "张三" in answer2

    asyncio.run(_run())
