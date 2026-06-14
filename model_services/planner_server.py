# planner_server.py：
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict, Optional
import os
import time
import json
import threading
from llama_cpp import Llama
# =========================
# ⚙️ CPU SETTINGS
# =========================
CPU_THREADS = os.cpu_count() or 8
os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)
os.environ["GGML_NUM_THREADS"] = str(CPU_THREADS)
MODEL_PATH = "/mnt/g/models/Qwen3-4B-GGUF/Qwen3-4B-Q5_K_M.gguf"
# =========================
# 🚀 LOAD MODEL
# =========================
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=8192,
    n_threads=16,      # 不建议直接拉满CPU
    n_batch=256,       # 1024太危险
    n_gpu_layers=0,
    verbose=False
)
print(f"[INIT] Planner loaded with {CPU_THREADS} CPU threads")
# =========================
# 🔒 GLOBAL LOCK
# llama.cpp 非线程安全
# =========================
llm_lock = threading.Lock()
# =========================
# 📡 FASTAPI
# =========================
app = FastAPI(
    title="Planner (OpenAI-Compatible + Structured JSON)"
)
# =========================
# 📥 REQUEST
# =========================
class Request(BaseModel):
    messages: List[Dict]
    max_tokens: Optional[int] = 512
    temperature: float = 0.2
# =========================
# 🔥 SYSTEM PROMPT
# =========================
SYSTEM_PROMPT = """
你是企业级AI Planner。
你的任务是将用户问题转换为【可执行计划JSON】。
必须严格输出 JSON，不允许任何解释文字。
JSON格式如下：
{
  "intent": "用户意图总结",
  "steps": [
    {
      "tool": "retrieval",
      "query": "用于检索的优化问题"
    },
    {
      "tool": "rerank"
    },
    {
      "tool": "answer"
    }
  ]
}
规则：
- 必须只输出 JSON
- 不允许 markdown
- 不允许解释
- 不允许多余文本
"""
# =========================
# 🧠 TOKEN COUNT
# =========================
def count_tokens(text: str) -> int:
    with llm_lock:
        return len(llm.tokenize(text.encode("utf-8")))
# =========================
# 🧹 CONTEXT COMPRESSION
# =========================
def compress(messages, keep=6):
    system = [m for m in messages if m.get("role") == "system"]
    others = [m for m in messages if m.get("role") != "system"]
    return system + others[-keep:]
# =========================
# 🔒 SAFE TOKENS
# =========================
def safe_max_tokens(prompt_tokens, requested):
    CONTEXT = 8192
    SAFETY = 256
    safe_tokens = CONTEXT - prompt_tokens - SAFETY
    return max(64, min(requested, safe_tokens))
# =========================
# 🧠 INFERENCE
# =========================
def run_inference(
    messages,
    max_tokens,
    temperature
):
    with llm_lock:
        return llm.create_chat_completion(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
            stop=[
                "```",
                "</s>"
            ]
        )
# =========================
# 🚀 CHAT ENDPOINT
# =========================
@app.post("/v1/chat/completions")
async def chat(req: Request):
    start = time.time()
    try:
        # =========================
        # 1. COMPRESS
        # =========================
        messages = compress(req.messages)
        # =========================
        # 2. SYSTEM PROMPT
        # =========================
        if not any(
            m.get("role") == "system"
            for m in messages
        ):
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                }
            )
        # =========================
        # 3. TOKEN ESTIMATE
        # =========================
        prompt_text = json.dumps(
            messages,
            ensure_ascii=False
        )
        prompt_tokens = count_tokens(prompt_text)
        max_tokens = safe_max_tokens(
            prompt_tokens,
            req.max_tokens
        )
        # =========================
        # 4. INFERENCE
        # =========================
        result = run_inference(
            messages=messages,
            max_tokens=max_tokens,
            temperature=req.temperature
        )
        # =========================
        # 5. RAW OUTPUT
        # =========================
        raw_output = (
            result["choices"][0]
            ["message"]["content"]
            .strip()
        )
        # =========================
        # 6. FORCE JSON PARSE
        # =========================
        try:
            parsed = json.loads(raw_output)
        except Exception:
            parsed = {
                "intent": "parse_failed",
                "steps": [
                    {
                        "tool": "answer",
                        "query": raw_output
                    }
                ]
            }
        # =========================
        # 7. PERF
        # =========================
        latency = round(
            time.time() - start,
            3
        )
        # =========================
        # 8. RESPONSE
        # =========================
        return {
            "id": "planner-001",
            "object": "chat.completion",
            "model": "qwen3-planner",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            parsed,
                            ensure_ascii=False
                        )
                    }
                }
            ],
            "usage": result.get("usage", {}),
            "perf": {
                "latency_s": latency,
                "prompt_tokens": prompt_tokens,
                "max_tokens": max_tokens
            }
        }
    except Exception as e:
        return {
            "error": str(e)
        }
# =========================
# 📦 MODELS
# =========================
@app.get("/v1/models")
def models():
    return {
        "data": [
            {
                "id": "qwen3-planner"
            }
        ]
    }
# =========================
# ❤️ HEALTH CHECK
# =========================
@app.get("/health")
def health():
    return {
        "status": "ok"
    }
# =========================
# 🚀 RUN
# =========================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8001,
        workers=1
    )
