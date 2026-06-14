# reranker.py:
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from sentence_transformers import CrossEncoder
import torch
import time
import uuid
# ======================
# MODEL
# ======================
MODEL_PATH = "/mnt/g/models/bge-reranker-v2-m3"
model = CrossEncoder(
    MODEL_PATH,
    device="cpu",
    max_length=512
)
torch.set_num_threads(8)
# ======================
# APP
# ======================
app = FastAPI(title="Reranker Service (OpenAI-compatible style)")
# ======================
# REQUEST
# ======================
class RerankRequest(BaseModel):
    model: str = "bge-reranker-v2-m3"
    query: str
    documents: List[str]
    top_k: int = 5
# ======================
# RERANK
# ======================
@app.post("/v1/rerank")
def rerank(req: RerankRequest):
    start = time.time()
    pairs = [[req.query, doc] for doc in req.documents]
    scores = model.predict(pairs)
    results = [
        {
            "index": i,
            "document": doc,
            "score": float(score)
        }
        for i, (doc, score) in enumerate(zip(req.documents, scores))
    ]
    results = sorted(results, key=lambda x: x["score"], reverse=True)[:req.top_k]
    return {
        "id": f"rerank-{uuid.uuid4().hex[:8]}",
        "object": "rerank.result",
        "model": req.model,
        "query": req.query,
        "results": results,   # ✅ 唯一修改点（关键）
        "usage": {
            "num_documents": len(req.documents)
        },
        "perf": {
            "latency_s": round(time.time() - start, 3)
        }
    }
# ======================
# HEALTH
# ======================
@app.get("/health")
def health():
    return {"status": "ok"}
# ======================
# RUN
# ======================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8003
    )

