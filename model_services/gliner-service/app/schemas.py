from pydantic import BaseModel
from typing import List

class NERRequest(BaseModel):
    text: str
    labels: List[str] = None

class Entity(BaseModel):
    text: str
    label: str
    start: int
    end: int
    score: float

class NERResponse(BaseModel):
    entities: List[Entity]
    latency_s: float
    