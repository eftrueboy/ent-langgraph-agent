"""
LangGraph Agent API

提供流式响应和 API 集成

【与原 app.py 的对比】
- 原 app.py: 直接实现 FastAPI 路由
- LangGraph App: 使用 LangGraph 的 astream 事件流
"""
import json
import logging
from typing import AsyncGenerator, Optional

from .graph import get_agent, ainvoke, astream
from .checkpointer import create_checkpointer_from_config
from .state import Action, create_initial_state
from services.guardrails import finalize_output, guard_stream_delta
from services.langgraph_agent.conversation_phase import ConversationPhase
from services.session_history import load_prior_history, persist_turn

logger = logging.getLogger(__name__)


class LangGraphApp:
    """
    LangGraph Agent 应用

    【用法】
    ```python
    app = LangGraphApp()

    # 流式响应
    async for event in app.stream("张三工资多少", "session_123"):
        print(event)

    # 非流式响应
    result = await app.invoke("张三工资多少", "session_123")
    ```
    """

    def __init__(self, checkpointer=None):
        """
        初始化 App

        Args:
            checkpointer: 检查点持久化器（可选）
        """
        if checkpointer is None:
            checkpointer = create_checkpointer_from_config()

        self.agent = get_agent(checkpointer)
        self.config = {
            "configurable": {
                "thread_id": None,
            }
        }

    async def invoke(self, query: str, session_id: str) -> dict:
        """
        非流式调用

        Args:
            query: 用户问题
            session_id: 会话 ID

        Returns:
            dict: 执行结果
        """
        from services.intent_trace import begin_intent_trace, finish_intent_trace

        begin_intent_trace(session_id, query)
        config = {"configurable": {"thread_id": session_id}}
        prior = load_prior_history(session_id)
        initial_state = create_initial_state(query, session_id, prior_history=prior)

        result = await self.agent.ainvoke(initial_state, config)
        finish_intent_trace()

        assistant = (
            (result.get("full_answer") or result.get("thought") or "").strip()
            if isinstance(result, dict)
            else ""
        )
        persist_turn(session_id, query, assistant)

        return result

    async def stream(self, query: str, session_id: str) -> AsyncGenerator[dict, None]:
        """
        流式调用

        Yields:
            dict: 增量状态更新

        【事件类型】
        - metadata: 元数据（thought, sources）
        - content: 内容增量
        - end: 结束信号
        """
        logger.info("langgraph_stream_started", extra={"session_id": session_id})

        from services.intent_trace import begin_intent_trace, finish_intent_trace

        begin_intent_trace(session_id, query)

        config = {"configurable": {"thread_id": session_id}}
        prior = load_prior_history(session_id)
        initial_state = create_initial_state(query, session_id, prior_history=prior)

        all_outputs = {}

        try:
            async for event in self.agent.astream(initial_state, config):
                logger.debug(
                    "langgraph_stream_event_received",
                    extra={
                        "session_id": session_id,
                        "event_type": type(event).__name__,
                        "preview": str(event)[:100],
                    },
                )

                if isinstance(event, dict):
                    for node_name, node_output in event.items():
                        all_outputs[node_name] = node_output

                        formatted = self._format_node_output(node_name, node_output)
                        for evt in formatted:
                            yield evt
                elif isinstance(event, str):
                    yield {"type": "content", "delta": event}

            logger.info(
                "langgraph_stream_completed",
                extra={
                    "session_id": session_id,
                    "node_names": list(all_outputs.keys()),
                },
            )

            assistant = self._extract_assistant_reply(all_outputs)
            persist_turn(session_id, query, assistant or "")
            if assistant:
                logger.info(
                    "langgraph_stream_persisted_turn",
                    extra={"session_id": session_id, "answer_length": len(assistant)},
                )

            trace = finish_intent_trace()
            if trace:
                yield {
                    "type": "metadata",
                    "intent": self._public_intent_from_trace(trace),
                    "conversation_phase": ConversationPhase.DONE.value,
                }
            else:
                yield {
                    "type": "metadata",
                    "conversation_phase": ConversationPhase.DONE.value,
                }

            if not all_outputs:
                yield {"type": "error", "content": "没有收到任何节点输出"}

        except (RuntimeError, ValueError, TypeError) as exc:
            logger.exception(
                "langgraph_stream_failed",
                extra={
                    "session_id": session_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:200],
                },
            )
            finish_intent_trace()
            yield {"type": "error", "content": str(exc)}

    @staticmethod
    def _guard_content_delta(raw: str) -> str:
        """SSE content 出站：流式块去控制字符；整段由节点侧 finalize_output。"""
        if not raw:
            return ""
        return guard_stream_delta(raw)

    @staticmethod
    def _guard_full_content(raw: str) -> str:
        text, _ok, _reason = finalize_output(raw or "")
        return text

    def _format_node_output(self, node_name: str, node_output: dict) -> list:
        """
        格式化节点输出为事件列表
        """
        logger.debug("langgraph_format_node_output", extra={"node_name": node_name})
        events = []

        if isinstance(node_output, dict) and len(node_output) == 1:
            key = list(node_output.keys())[0]
            if key == node_name or key == "__ret__":
                node_output = node_output[key]

        # 调试日志：每个节点的原始输出
        logger.debug(
            "[_format_node_output] node=%r output_keys=%r action=%r thought=%r",
            node_name, list(node_output.keys()) if isinstance(node_output, dict) else type(node_output),
            node_output.get("action") if isinstance(node_output, dict) else None,
            (node_output.get("thought") or "")[:40] if isinstance(node_output, dict) else None,
        )

        if node_name == "intent_classifier":
            thought = node_output.get("reasoning", "")
            conf_level = node_output.get("confidence_level", "")
            conf_by = node_output.get("confidence_resolved_by", "")
            if conf_level:
                thought = (
                    f"{thought}\n[置信度: {conf_level}"
                    f"{', ' + conf_by if conf_by else ''}]"
                ).strip()
            intent_meta = self._intent_meta_from_node(node_output)
            u = node_output.get("understanding")
            if isinstance(u, dict):
                intent_meta["understanding"] = {
                    "primary_intent": u.get("primary_intent"),
                    "missing": u.get("missing"),
                }
            events.append(
                self._attach_phase(
                    node_output,
                    {
                        "type": "metadata",
                        "thought": thought,
                        "intent": intent_meta,
                        "degraded_code": node_output.get("degraded_code"),
                    },
                )
            )

        elif node_name == "planner":
            thought = node_output.get("thought", "")
            action = node_output.get("action", "")
            events.append(
                self._attach_phase(
                    node_output,
                    {"type": "metadata", "thought": thought, "action": action},
                )
            )

        elif node_name == "ask_user":
            thought = node_output.get("thought", "")
            events.append(
                self._attach_phase(
                    node_output, {"type": "metadata", "thought": thought}
                )
            )
            # 追问时 thought 已通过 metadata 事件送达，content 重复会导致前端显示两次
            events.append({"type": "end"})

        elif node_name == "call_tool":
            if node_output.get("action") == Action.ASK_USER.value:
                pass
            elif node_output.get("skip_executor") and node_output.get("full_answer"):
                events.append(
                    {
                        "type": "content",
                        "delta": self._guard_full_content(node_output["full_answer"]),
                    }
                )
                events.append({"type": "end"})
            else:
                thought = node_output.get("thought", "")
                if thought:
                    events.append(
                        {
                            "type": "content",
                            "delta": self._guard_content_delta(thought),
                        }
                    )

        elif node_name == "search":
            sources = node_output.get("sources", [])
            events.append(
                self._attach_phase(
                    node_output,
                    {
                        "type": "metadata",
                        "sources": sources,
                        "degraded_code": node_output.get("degraded_code"),
                    },
                )
            )

        elif node_name == "executor":
            full_answer = node_output.get("full_answer", "")
            if full_answer:
                events.append(
                    {"type": "content", "delta": self._guard_full_content(full_answer)}
                )
                events.append({"type": "end"})

        elif node_name == "finalizer":
            pass

        return events

    def _extract_assistant_reply(self, all_outputs: dict) -> str:
        executor_out = all_outputs.get("executor") or {}
        if isinstance(executor_out, dict) and executor_out.get("full_answer"):
            return self._guard_full_content(executor_out.get("full_answer") or "")

        ask_out = all_outputs.get("ask_user") or {}
        if isinstance(ask_out, dict) and ask_out.get("thought"):
            return self._guard_full_content(ask_out.get("thought") or "")

        call_tool_out = all_outputs.get("call_tool") or {}
        if isinstance(call_tool_out, dict):
            if call_tool_out.get("full_answer"):
                return self._guard_full_content(call_tool_out.get("full_answer") or "")
            if call_tool_out.get("thought"):
                return self._guard_full_content(call_tool_out.get("thought") or "")

        planner_out = all_outputs.get("planner") or {}
        if isinstance(planner_out, dict) and planner_out.get("thought"):
            return self._guard_full_content(planner_out.get("thought") or "")

        return ""

    def _intent_meta_from_node(self, node_output: dict) -> dict:
        return {
            "query_type": node_output.get("query_type"),
            "primary_intent": node_output.get("primary_intent"),
            "confidence": node_output.get("confidence"),
        }

    def _public_intent_from_trace(self, trace: dict) -> dict:
        return {
            "query_type": trace.get("final_query_type"),
            "primary_intent": trace.get("final_primary_intent"),
            "confidence": trace.get("final_confidence"),
        }

    def _attach_phase(self, node_output: dict, payload: dict) -> dict:
        phase = None
        if isinstance(node_output, dict):
            phase = node_output.get("conversation_phase")
        if not phase:
            phase = payload.get("conversation_phase")
        if phase:
            payload["conversation_phase"] = phase
        return payload
