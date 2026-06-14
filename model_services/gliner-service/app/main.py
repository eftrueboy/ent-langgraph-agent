from fastapi import FastAPI
from contextlib import asynccontextmanager
import time

from .schemas import NERRequest
from .utils import normalize_entities
from .config import LABELS
from .model import get_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("[SERVICE] startup begin")
    get_model()
    print("[SERVICE] GLiNER ready")
    yield
    print("[SERVICE] shutdown")


app = FastAPI(title="GLiNER Entity Service", lifespan=lifespan)


@app.post("/v1/ner")
def ner(req: NERRequest):
    start = time.time()

    labels = req.labels or LABELS

    model = get_model()
    entities = model.predict(req.text, labels)

    return {
        "text": req.text,
        "entities": normalize_entities(entities),
        "latency_s": round(time.time() - start, 3)
    }


@app.get("/health")
def health():
    return {"status": "ok"}
    