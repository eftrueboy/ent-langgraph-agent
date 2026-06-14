# bge_m3_service.py：
# 现在用的是 SentenceTransformers + PyTorch 后端
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from sentence_transformers import SentenceTransformer
import time
app = FastAPI(title="Embedding Service (OpenAI Compatible)")
# ======================
# MODEL
# ======================
model_path = "/mnt/g/models/bge-m3"
print(f"Loading BGE-M3 from {model_path} ...")
model = SentenceTransformer(model_path, device="cpu")
model.max_seq_length = 512
print("Model loaded.")
# ======================
# REQUEST
# ======================
class EmbedRequest(BaseModel):
    input: List[str]
    model: str = "bge-m3"
# ======================
# EMBEDDING API
# ======================
@app.post("/v1/embeddings")
async def embed(request: EmbedRequest):
    start = time.time()
    texts = request.input
    embeddings = model.encode(
        texts,
        normalize_embeddings=True
    )
    # OpenAI format
    return {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "embedding": emb.tolist(),
                "index": i
            }
            for i, emb in enumerate(embeddings)
        ],
        "model": request.model,
        "usage": {
            "prompt_tokens": sum(len(t) for t in texts),
            "total_tokens": sum(len(t) for t in texts)
        },
        "perf": {
            "latency_s": round(time.time() - start, 3)
        }
    }
# ======================
# RUN
# ======================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8002
    )
