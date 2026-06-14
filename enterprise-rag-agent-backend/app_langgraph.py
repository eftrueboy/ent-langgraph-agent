"""
基于LangGraph的企业级Agent助手 — 现网入口

启动: uvicorn app_langgraph:app --port 9000
文档: README.md

【架构】
  FastAPI POST /ask (SSE)
        │
        ▼
  LangGraphApp.stream()  ← services/langgraph_agent/app.py
        │
        ▼
  intent_classifier (services/intent)
        → planner (nodes.planner_node，条件路由，无独立 Router 服务)
        → ask_user | call_tool | search → executor | handle_error
        → ask_user 本轮 END；错误 → handle_error → END

【存储分工】
  - Redis/memory: 跨请求 dialogue history + pending_intent (session_history.py)
  - Checkpoint (thread_id=session_id): 单次 /ask 图状态
  - data/hr.db: HR 结构化数据；vector_db/: 制度文档向量
"""
import asyncio
import json
import logging
from typing import Optional

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from config import BASE_DIR, validate_runtime_config

from services.guardrails import QueryValidationError, validate_query
from utils.log_sanitize import sanitize_query_for_log
from services.memory_service import (
    init_memory_backend,
    get_history,
    clear_history,
)
from services.dialogue_manager import dm_clear
from services.langgraph_agent import (
    get_agent,
    LangGraphApp,
)

logger = logging.getLogger(__name__)

langgraph_app = LangGraphApp()

app = FastAPI(
    title="基于LangGraph的企业级Agent助手",
    description="基于 LangGraph 的企业级 Agent 助手",
    version="2.0.0"
)


@app.on_event("startup")
async def startup_event():
    """应用启动时初始化"""
    global langgraph_app
    import logging
    import logging.handlers
    import os
    from pathlib import Path

    # ---- 结构化日志配置（只在首次启动时执行）----
    _log_configured = getattr(startup_event, "_configured", False)
    if not _log_configured:
        from config import Config
        import json

        LOG_DIR = BASE_DIR / "logs"
        LOG_DIR.mkdir(exist_ok=True)

        # JSON 格式化器（生产环境用）
        class JsonFormatter(logging.Formatter):
            def format(self, record):
                out = {
                    "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}",
                    "level": record.levelname,
                    "logger": record.name,
                    "msg": record.getMessage(),
                }
                if record.exc_info:
                    out["exc"] = self.formatException(record.exc_info)
                if hasattr(record, "extra") and record.extra:
                    out.update(record.extra)
                return json.dumps(out, ensure_ascii=False)

        # 开发环境：人类可读格式
        class HumanFormatter(logging.Formatter):
            def format(self, record):
                ts = self.formatTime(record, "%H:%M:%S")
                return f"[{ts}] {record.levelname:7s} {record.name}: {record.getMessage()}"

        root = logging.getLogger()
        root.setLevel(logging.DEBUG if Config.APP_ENV == "dev" else logging.INFO)
        root.handlers.clear()

        # 控制台：dev 用人类可读格式
        ch = logging.StreamHandler()
        ch.setFormatter(HumanFormatter() if Config.APP_ENV == "dev" else JsonFormatter())
        root.addHandler(ch)

        # 文件：rotating 10MB × 5 个，保留历史
        log_file = LOG_DIR / f"{Config.APP_ENV}.log"
        fh = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        fh.setFormatter(JsonFormatter())
        fh.setLevel(logging.DEBUG)
        root.addHandler(fh)

        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

        startup_event._configured = True
        logging.info("logging_configured", extra={"log_dir": str(LOG_DIR), "log_file": str(log_file)})

    # ---- 业务初始化 ----
    from tools.db_init import init_database
    from services.langgraph_agent.checkpointer import create_async_checkpointer_from_config

    validate_runtime_config()
    init_database()

    # 同步员工数据到 Redis（Bloom Filter + Hash + 员工详情）
    from services.intent.nlu.entity_store import sync_from_hr_database

    sync_stats = sync_from_hr_database()
    logger.info("entity_store_synced", extra={"stats": sync_stats})

    init_memory_backend()

    checkpointer = await create_async_checkpointer_from_config()
    from config import Config
    from services.langgraph_agent.checkpointer import set_active_checkpointer

    set_active_checkpointer(checkpointer)
    langgraph_app = LangGraphApp(checkpointer=checkpointer)
    cp_backend = (Config.MEMORY_BACKEND or "memory").lower()
    logger.info("app_startup_complete", extra={"checkpoint_backend": cp_backend})


@app.on_event("shutdown")
async def shutdown_event():
    from services.langgraph_agent.checkpointer import close_active_checkpointer

    await close_active_checkpointer()


class Question(BaseModel):
    """请求模型"""
    query: str
    session_id: str


def _sanitize_thought(thought: str) -> str:
    """
    过滤 thought 中的内部调试信息，只保留面向用户的内容。
    内部调试内容通常包含以下特征：
    - 置信度信息 (置信度, rules:, embedding_kept)
    - 降级/路由信息 (降级, 姓名缺失, 可用工具, 类型:)
    - 技术字段名 (leave_type, days, start_date, employee_name)
    """
    if not thought:
        return ""

    lines = thought.split("\n")
    clean_lines = []
    internal_keywords = [
        "置信度",
        "降级",
        "姓名缺失",
        "可用工具",
        "类型:",
        "rules:",
        "embedding_kept",
        "similarity",
        "slot_fill",
        "pending",
        "missing=",
        "params=",
        "intent=",
        "route_transition",
        "query_type=",
        "guard_ctx",
        "BLOCK",
        "PASS",
        "REJECT",
        "BRANCH",
        "FALLBACK",
        "COLLECT_SLOTS",
        "slot_fill_applied",
    ]

    for line in lines:
        line = line.strip()
        if not line:
            continue
        # 跳过包含内部调试关键词的行
        if any(kw in line for kw in internal_keywords):
            continue
        # 跳过纯技术字段的 JSON/字典风格行
        if "=" in line and any(field in line for field in ["employee_name", "leave_type", "days", "start_date", "end_date", "slots"]):
            continue
        clean_lines.append(line)

    return "\n".join(clean_lines) if clean_lines else ""


@app.post("/ask")
async def ask(question: Question):
    """
    问答接口
    ...
    """
    try:
        query = validate_query(question.query)
    except QueryValidationError as e:
        raise HTTPException(
            status_code=400,
            detail={"code": e.code, "message": str(e)},
        ) from e

    logger.info(
        "ask_request_received",
        extra={
            "session_id": question.session_id,
            "query": sanitize_query_for_log(query),
        },
    )

    async def generate():
        """生成器：yield SSE 事件"""
        try:
            yield f"data: {json.dumps({'type': 'metadata', 'thought': '正在处理中...', 'sources': []})}\n\n"

            logger.info("langgraph_stream_start", extra={"session_id": question.session_id})

            event_count = 0
            prev_thought = None  # 去重：跳过连续相同 thought 的 metadata 事件
            async for event in langgraph_app.stream(query, question.session_id):
                event_count += 1
                event_type = event.get("type", "")
                logger.info(
                    "[SSE] session_id=%r event=%r type=%r keys=%r thought=%r content=%r",
                    question.session_id, event_count, event_type,
                    list(event.keys()) if isinstance(event, dict) else None,
                    (event.get("thought") or "")[:50] if isinstance(event, dict) else None,
                    (event.get("delta") or "")[:50] if isinstance(event, dict) else None,
                )

                if event_type == "metadata":
                    thought = event.get("thought", "")
                    # 过滤内部调试信息，只保留面向用户的内容
                    thought = _sanitize_thought(thought)
                    if not thought:
                        thought = "正在处理中..."
                    # 去重：若连续两个 metadata 的 thought 相同，只发第一个
                    if thought and thought == prev_thought:
                        logger.info(
                            "[SSE] SKIP duplicate metadata thought=%r",
                            thought[:30],
                        )
                        continue
                    prev_thought = thought
                    sources = event.get("sources", [])
                    payload = {
                        "type": "metadata",
                        "thought": thought,
                        "sources": sources,
                    }
                    if event.get("intent"):
                        payload["intent"] = event["intent"]
                    if event.get("degraded_code"):
                        payload["degraded_code"] = event["degraded_code"]
                    if event.get("action"):
                        payload["action"] = event["action"]
                    yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

                elif event_type == "content":
                    delta = event.get("delta", "")
                    yield f"data: {json.dumps({'type': 'content', 'delta': delta})}\n\n"

                elif event_type == "error":
                    error_msg = event.get("content", str(event))
                    yield f"data: {json.dumps({'type': 'error', 'message': error_msg})}\n\n"

                elif event_type == "end":
                    yield f"data: {json.dumps({'type': 'end'})}\n\n"
                    break

            logger.info(
                "langgraph_stream_complete",
                extra={"session_id": question.session_id, "event_count": event_count},
            )

            if event_count == 0:
                yield f"data: {json.dumps({'type': 'error', 'message': '没有收到任何响应'})}\n\n"
                yield f"data: {json.dumps({'type': 'end'})}\n\n"

        except (RuntimeError, ValueError, TypeError, KeyError, AttributeError, asyncio.CancelledError):
            logger.exception("langgraph_stream_failed", extra={"session_id": question.session_id})
            yield f"data: {json.dumps({'type': 'error', 'message': '服务内部错误'})}\n\n"
            yield f"data: {json.dumps({'type': 'end'})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.get("/health")
async def health():
    """健康检查"""
    return {"status": "ok", "version": "2.0.0", "engine": "langgraph"}


@app.get("/state/{session_id}")
async def get_state(session_id: str):
    """获取会话状态（含 Redis 对话历史）"""
    try:
        state = await langgraph_app.get_state(session_id)
        from services.intent_trace import get_last_trace

        return {
            "status": "ok",
            "state": state,
            "dialogue_history": get_history(session_id),
            "intent_trace": get_last_trace(session_id),
        }
    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError):
        logger.exception("get_state_failed", extra={"session_id": session_id})
        return {"status": "error", "message": "获取会话状态失败"}


@app.delete("/state/{session_id}")
async def clear_state(session_id: str):
    """清除会话：LangGraph checkpoint + Redis 对话历史 + pending"""
    try:
        await langgraph_app.clear_state(session_id)
        clear_history(session_id)
        dm_clear(session_id, reason="delete_state")
        logger.info("clear_state_completed", extra={"session_id": session_id})
        return {"status": "ok"}
    except (RuntimeError, ValueError, TypeError, KeyError, AttributeError):
        logger.exception("clear_state_failed", extra={"session_id": session_id})
        return {"status": "error", "message": "清除会话状态失败"}


@app.get("/")
async def root():
    """根路径"""
    return {
        "name": "基于LangGraph的企业级Agent助手",
        "version": "2.0.0",
        "engine": "LangGraph",
        "endpoints": {
            "ask": "POST /ask",
            "health": "GET /health",
            "state": "GET /state/{session_id}",
            "clear_state": "DELETE /state/{session_id}"
        }
    }


if __name__ == "__main__":
    import uvicorn
    from config import Config

    uvicorn.run(
        "app_langgraph:app",
        host=Config.SERVER_HOST,
        port=Config.SERVER_PORT,
        reload=False
    )
