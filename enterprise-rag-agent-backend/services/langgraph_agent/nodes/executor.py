# -*- coding: utf-8 -*-
"""Executor 回答生成节点。"""
import logging
from typing import Dict, Any

from ..conversation_phase import ConversationPhase, with_phase
from ..state import AgentState, Message

logger = logging.getLogger(__name__)


async def executor_node(state: AgentState) -> Dict[str, Any]:
    """Executor 回答生成节点"""
    logger.info(
        "executor_node_started",
        extra={
            "session_id": state.get("session_id"),
            "execution_mode": state.get("execution_mode"),
            "action": state.get("action"),
            "has_tool_result": bool(state.get("tool_result")),
            "has_search_context": bool(state.get("search_context")),
        },
    )

    from services.executor_service import stream_generate

    query = state["query"]
    session_id = state["session_id"]
    tool_result = state.get("tool_result")
    search_context = state.get("search_context")
    source_mapping = state.get("source_mapping", {})
    from services.session_history import get_dialogue_history

    history = get_dialogue_history(session_id, state.get("history"))

    system_prompt = """你是一个专业的企业内部知识助手。
请根据提供的数据回答用户问题。

【数据来源优先级】：
1. 如果提供了"业务数据"（包含具体的员工工资、考勤、部门等信息），必须基于这些数据回答
2. 如果没有业务数据但有"知识库检索结果"（包含公司制度、规定等），基于知识库回答
3. 如果两者都没有，才说"未找到相关信息"

【回答策略】：
1. 当提供了业务数据时，直接使用这些数据回答，不要说"知识库中没有"
2. 当提供的是公司制度/政策/规定时，可以详细回答
3. 当问题涉及个人信息时，使用业务数据回答

【格式要求】：
1. 回答要简洁清晰，使用换行和符号增强可读性
2. 如果有多条记录，使用列表格式
3. 答案末尾写「答案来源：」；业务数据写「业务数据」；制度/政策写具体文件名（如 员工手册.pdf）
4. 禁止写「文档1」「文档2」等内部编号"""

    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append(msg)

    user_content = f"用户问题：{query}\n\n"

    if tool_result:
        from services.tool_service import generate_fallback_summary

        if tool_result.get("multi") and tool_result.get("formatted"):
            user_content += f"【业务数据查询结果】\n{tool_result['formatted']}\n\n"
        else:
            tool_name = tool_result.get("tool", "unknown")
            formatted_result = generate_fallback_summary(
                {"tool": tool_name, "args": tool_result.get("args", {})},
                tool_result,
            )
            user_content += f"【业务数据查询结果】\n{formatted_result}\n\n"

    if search_context:
        user_content += f"【知识库检索结果】\n{search_context}\n\n"

    sources_list = state.get("sources") or []
    if sources_list:
        from services.source_citation import unique_filenames

        files = unique_filenames(sources_list)
        user_content += f"【可引用的知识库文件】{'、'.join(files)}\n\n"

    messages.append({"role": "user", "content": user_content})

    try:
        from services.guardrails import finalize_output
        from services.source_citation import normalize_answer_sources

        full_answer_ref = [""]
        async for _delta in stream_generate(messages, full_answer_ref):
            pass

        full_answer_str = full_answer_ref[0] if full_answer_ref else ""

        full_answer_str = normalize_answer_sources(
            full_answer_str,
            source_mapping=source_mapping,
            sources=state.get("sources"),
        )

        full_answer_str, ok, guard_reason = finalize_output(full_answer_str)
        if not ok:
            logger.warning(
                "executor_output_guard_degraded",
                extra={
                    "session_id": session_id,
                    "reason": guard_reason,
                },
            )

        logger.info(
            "executor_node_succeeded",
            extra={
                "session_id": session_id,
                "output_guard_ok": ok,
                "answer_length": len(full_answer_str or ""),
            },
        )

        return with_phase(
            ConversationPhase.GENERATING,
            {
                "full_answer": full_answer_str,
                "output_guard_ok": ok,
                "output_guard_reason": guard_reason,
                "history": [
                    Message(role="user", content=query),
                    Message(role="assistant", content=full_answer_str),
                ],
            },
        )

    except (RuntimeError, ValueError, TypeError) as exc:
        logger.exception(
            "executor_node_failed",
            extra={
                "session_id": session_id,
                "error_type": type(exc).__name__,
                "error": str(exc)[:200],
            },
        )
        return with_phase(
            ConversationPhase.ERROR,
            {
                "error": str(exc),
                "full_answer": f"抱歉，生成回答时出错: {exc}",
                "history": [Message(role="user", content=query)],
            },
        )
