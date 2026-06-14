# -*- coding: utf-8 -*-
"""P0.1：跨请求会话历史与 pending 分工"""
import asyncio
import time

import pytest

from services.dialogue_manager import dm_enter
from services.memory_service import (
    init_memory_backend,
    reset_memory_backend,
    get_history,
    clear_history,
    get_pending_intent,
    clear_pending_intent,
    get_memory_backend,
    MemoryBackendNotInitializedError,
)
from services.memory_backends import InMemoryBackend
from services.session_history import (
    merge_history,
    wrap_prior_history,
    get_dialogue_history,
    load_prior_history,
    persist_turn,
    HISTORY_REPLACE_ROLE,
)
from services.langgraph_agent.state import create_initial_state


def test_merge_history_replace():
    prior = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "您好"}]
    wrapped = wrap_prior_history(prior)
    assert wrapped[0]["role"] == HISTORY_REPLACE_ROLE
    merged = merge_history([{"role": "user", "content": "旧"}], wrapped)
    assert merged == prior


def test_merge_history_append():
    left = [{"role": "user", "content": "a"}]
    right = [{"role": "assistant", "content": "b"}]
    assert merge_history(left, right) == left + right


def test_persist_and_load():
    init_memory_backend(force=True)
    sid = "test_hist_p01"
    clear_history(sid)
    persist_turn(sid, "第一轮问题", "第一轮回答")
    hist = get_history(sid)
    assert len(hist) == 2
    assert hist[0]["role"] == "user" and "第一轮问题" in hist[0]["content"]
    assert hist[1]["role"] == "assistant"
    prior = load_prior_history(sid)
    assert len(prior) == 2
    persist_turn(sid, "第二轮", "第二轮答")
    assert len(get_history(sid)) == 4
    clear_history(sid)
    assert get_history(sid) == []


def test_get_dialogue_history_prefers_longer_state():
    init_memory_backend(force=True)
    sid = "test_hist_state_longer"
    clear_history(sid)
    update_via = persist_turn
    update_via(sid, "u1", "a1")
    redis = get_history(sid)
    state_hist = redis + [{"role": "user", "content": "同请求内追加"}]
    dlg = get_dialogue_history(sid, state_hist)
    assert len(dlg) == 3
    clear_history(sid)


def test_create_initial_state_injects_prior():
    prior = [{"role": "user", "content": "历史"}]
    st = create_initial_state("当前问", "s1", prior_history=prior)
    assert st["history"][-1]["content"] == "历史"
    assert st["query"] == "当前问"


def test_get_memory_backend_requires_init():
    reset_memory_backend()
    with pytest.raises(MemoryBackendNotInitializedError):
        get_memory_backend()


def test_pending_independent_from_history():
    init_memory_backend(force=True)
    sid = "test_pending_sep"
    clear_history(sid)
    clear_pending_intent(sid)
    dm_enter(
        sid,
        "submit_leave_approval",
        {},
        ["employee_name"],
        reason="test_pending_sep",
    )
    pending = get_pending_intent(sid)
    assert pending is not None
    assert pending.get("state") == "COLLECT_SLOTS"
    assert get_history(sid) == []
    clear_pending_intent(sid)


def test_inmemory_pending_ttl_expires():
    backend = InMemoryBackend()
    session_id = "test_pending_ttl_expire"
    backend.set_pending_intent(
        session_id,
        "submit_leave_approval",
        {},
        ["employee_name"],
        ttl_seconds=1,
    )
    assert backend.get_pending_intent(session_id) is not None
    time.sleep(1.1)
    assert backend.get_pending_intent(session_id) is None


def test_langgraph_app_stream_persists():
    """流式一轮后 Redis 应有两条消息。"""
    init_memory_backend()
    sid = "test_stream_persist"
    clear_history(sid)

    async def _run():
        from services.langgraph_agent.app import LangGraphApp
        from services.langgraph_agent.checkpointer import create_checkpointer_from_config

        app = LangGraphApp(checkpointer=create_checkpointer_from_config())
        chunks = []
        async for evt in app.stream("婚假有几天", sid):
            if evt.get("type") == "content":
                chunks.append(evt.get("delta", ""))
        return "".join(chunks)

    answer = asyncio.run(_run())
    hist = get_history(sid)
    assert len(hist) >= 2, f"expected history, got {hist}"
    assert hist[-2]["role"] == "user"
    assert "婚假" in hist[-2]["content"]
    if answer:
        assert hist[-1]["role"] == "assistant"
    clear_history(sid)


if __name__ == "__main__":
    test_merge_history_replace()
    test_merge_history_append()
    test_persist_and_load()
    test_get_dialogue_history_prefers_longer_state()
    test_create_initial_state_injects_prior()
    test_pending_independent_from_history()
    print("单元测试通过；运行 E2E stream 测试（需 LLM/向量库）...")
    test_langgraph_app_stream_persists()
    print("全部通过")
