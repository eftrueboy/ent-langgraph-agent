import json
import logging
import time

import httpx

from config import Config
from constants import (
    EXECUTOR_TIMEOUT,
    MAX_TOKENS,
    FLUSH_INTERVAL,
    FLUSH_CHARS,
    RECENT_LINES_COUNT,
    PRINT_LINES_COUNT,
    TOKEN_LIMIT_WARNING,
    THOUGHT_MARKERS,
)
from utils.logger import log_flush
from services.guardrails import guard_stream_delta

logger = logging.getLogger(__name__)

EXECUTOR_URL = f"{Config.EXECUTOR_URL}/chat/completions"


async def stream_generate(
    messages: list,
    full_answer_ref: list
):
    """
    流式调用 Executor 生成答案
    :param messages: 消息列表
    :param full_answer_ref: 用于收集完整答案的引用列表
    :yield: SSE 格式的 content delta
    """
    logger.info(
        "executor_stream_started",
        extra={"url": EXECUTOR_URL, "model": Config.EXECUTOR_MODEL},
    )
    log_flush()

    async with httpx.AsyncClient(timeout=EXECUTOR_TIMEOUT, trust_env=False) as client:
        logger.info("executor_stream_connecting")
        log_flush()

        async with client.stream(
            "POST",
            EXECUTOR_URL,
            json={
                "model": Config.EXECUTOR_MODEL,
                "messages": messages,
                "temperature": 0.3,
                "max_tokens": MAX_TOKENS,
                "stream": True,
            },
        ) as response:
            logger.info(
                "executor_stream_response",
                extra={"status_code": response.status_code},
            )
            log_flush()

            line_count = 0

            raw_buffer = ""
            output_buffer = ""
            in_think_block = False
            last_flush_time = time.time()

            recent_lines = []
            async for line in response.aiter_lines():
                line_count += 1
                recent_lines.append(line)
                if len(recent_lines) > RECENT_LINES_COUNT:
                    recent_lines.pop(0)

                if line_count <= PRINT_LINES_COUNT:
                    logger.debug(
                        "executor_stream_line",
                        extra={"line_count": line_count, "line": line[:500]},
                    )
                    log_flush()

                if not line or not line.startswith("data: "):
                    continue

                data_str = line[6:]
                if data_str == "[DONE]":
                    logger.info(
                        "executor_stream_done",
                        extra={
                            "recent_lines": [str(l)[:500] for l in recent_lines],
                        },
                    )
                    log_flush()
                    break

                try:
                    chunk = json.loads(data_str)
                    delta = chunk["choices"][0]["delta"].get("content", "")
                    finish_reason = chunk["choices"][0].get("finish_reason")

                    if delta:
                        raw_buffer += delta

                        while True:
                            if in_think_block:
                                think_end = raw_buffer.find("</think>")
                                if think_end != -1:
                                    raw_buffer = raw_buffer[think_end + 8:]
                                    in_think_block = False
                                else:
                                    break
                            else:
                                think_start = raw_buffer.find("<think>")
                                if think_start != -1:
                                    before_think = raw_buffer[:think_start]
                                    if before_think:
                                        output_buffer += before_think
                                    raw_buffer = raw_buffer[think_start + 7:]
                                    in_think_block = True
                                else:
                                    found_marker = False
                                    for marker in THOUGHT_MARKERS:
                                        marker_pos = raw_buffer.find(marker)
                                        if marker_pos != -1:
                                            before_marker = raw_buffer[:marker_pos]
                                            if before_marker:
                                                output_buffer += before_marker
                                            raw_buffer = ""
                                            in_think_block = True
                                            found_marker = True
                                            break
                                    if found_marker:
                                        break

                                    output_buffer += raw_buffer
                                    raw_buffer = ""
                                    break

                        current_time = time.time()
                        time_since_flush = current_time - last_flush_time

                        need_flush = False
                        if len(output_buffer) >= FLUSH_CHARS:
                            need_flush = True
                        elif time_since_flush >= FLUSH_INTERVAL and len(output_buffer) > 0:
                            need_flush = True

                        if need_flush:
                            safe = guard_stream_delta(output_buffer)
                            if safe:
                                full_answer_ref[0] += safe
                                yield safe
                            output_buffer = ""
                            last_flush_time = current_time

                    if finish_reason == "length":
                        if not in_think_block and raw_buffer:
                            output_buffer += raw_buffer
                            raw_buffer = ""
                        output_buffer += TOKEN_LIMIT_WARNING
                        logger.warning("executor_stream_finish_reason_length")
                        log_flush()
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    logger.warning(
                        "executor_stream_chunk_parse_failed",
                        extra={
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:200],
                            "line": data_str[:500],
                        },
                    )
                    continue

            if not in_think_block and raw_buffer:
                output_buffer += raw_buffer

            if output_buffer:
                safe = guard_stream_delta(output_buffer)
                if safe:
                    full_answer_ref[0] += safe
                    yield safe
