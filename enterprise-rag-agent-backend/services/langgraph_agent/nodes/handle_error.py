# -*- coding: utf-8 -*-
"""错误处理节点。"""
from typing import Dict, Any

from ..conversation_phase import ConversationPhase, with_phase
from ..state import AgentState, Message


def handle_error_node(state: AgentState) -> Dict[str, Any]:
    """错误处理节点"""
    from services.guardrails import finalize_output

    error = state.get("error", "未知错误")
    msg, _, _ = finalize_output(
        f"抱歉，处理您的请求时遇到问题：{error}"
    )
    return with_phase(
        ConversationPhase.ERROR,
        {
            "full_answer": msg,
            "history": [
                Message(role="user", content=state["query"]),
                Message(role="assistant", content=msg),
            ],
        },
    )
