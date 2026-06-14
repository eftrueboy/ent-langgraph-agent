# query_rewriter.py

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

# ======================
# MODEL
# ======================

MODEL_PATH = "/mnt/g/models/Qwen3-1.7B"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_PATH,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True
)

model.eval()

# ======================
# APP
# ======================

app = FastAPI(title="Query Rewriter (fixed output)")

# ======================
# REQUEST
# ======================

class Request(BaseModel):
    model: str = "qwen3-rewriter"
    messages: List[Dict]
    max_tokens: int = 128
    temperature: float = 0.0

# ======================
# SYSTEM PROMPT
# ======================

SYSTEM_PROMPT = """你是一个企业知识库查询优化器。

任务：
将用户问题改写为更适合向量检索的表达，并补充必要关键词。

要求：
- 只输出改写后的查询
- 不要解释
- 不要多余文本
"""

# ======================
# CHAT API
# ======================

@app.post("/v1/chat/completions")
def chat(req: Request):

    start = time.time()

    # 1. extract user query
    user_query = ""
    for m in req.messages:
        if m.get("role") == "user":
            user_query = m.get("content", "")

    # 2. build prompt
    prompt = f"""{SYSTEM_PROMPT}

用户问题：{user_query}

改写结果："""

    inputs = tokenizer(prompt, return_tensors="pt")

    input_len = inputs["input_ids"].shape[1]

    # 3. generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens,
            do_sample=False,
            temperature=req.temperature,
            eos_token_id=tokenizer.eos_token_id
        )

    # ======================
    # 🔥 FIX：只取新生成部分（关键修复）
    # ======================
    generated_tokens = outputs[0][input_len:]

    result = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    # ======================
    # CLEAN RESULT（防止模型复读）
    # ======================
    if "用户问题" in result:
        result = result.split("用户问题")[0].strip()

    # ======================
    # OpenAI compatible response
    # ======================
    return {
        "id": "rewrite-001",
        "object": "chat.completion",
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": result
                }
            }
        ],
        "usage": {
            "prompt_tokens": input_len,
            "completion_tokens": len(generated_tokens)
        },
        "perf": {
            "latency_s": round(time.time() - start, 3)
        }
    }

# ======================
# MODELS
# ======================

@app.get("/v1/models")
def models():
    return {
        "data": [
            {"id": "qwen3-rewriter"}
        ]
    }

# ======================
# RUN
# ======================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "query_rewriter:app",
        host="0.0.0.0",
        port=8004
    )
