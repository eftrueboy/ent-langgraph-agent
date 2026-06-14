# -*- coding: utf-8 -*-
"""
Embedding 原型与阈值配置加载（ind-8）。

数据源: data/embedding_prototypes.yaml
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .intent_config import EMBED_SIM_THRESHOLD, EMBED_SIM_MARGIN, LEAVE_SUBMIT_MIN_SCORE
from .models import QueryType

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "data" / "embedding_prototypes.yaml"
_cached: Optional[Dict[str, Any]] = None

# 与 intent_config 中 EMBED_* 常量保持一致的默认值
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "sim_threshold": EMBED_SIM_THRESHOLD,
    "sim_margin": EMBED_SIM_MARGIN,
    "leave_submit_min_score": LEAVE_SUBMIT_MIN_SCORE,
}


def load_embedding_config(*, force_reload: bool = False) -> Dict[str, Any]:
    global _cached
    if _cached is not None and not force_reload:
        return _cached
    if not _CONFIG_PATH.is_file():
        _cached = {"version": 1, "thresholds": dict(DEFAULT_THRESHOLDS), "intents": {}}
        return _cached
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        _cached = yaml.safe_load(f) or {}
    return _cached


def get_thresholds() -> Dict[str, float]:
    cfg = load_embedding_config()
    raw = cfg.get("thresholds") or {}
    return {
        "sim_threshold": float(raw.get("sim_threshold", DEFAULT_THRESHOLDS["sim_threshold"])),
        "sim_margin": float(raw.get("sim_margin", DEFAULT_THRESHOLDS["sim_margin"])),
        "leave_submit_min_score": float(
            raw.get("leave_submit_min_score", DEFAULT_THRESHOLDS["leave_submit_min_score"])
        ),
    }


def get_prototype_texts() -> Dict[str, List[str]]:
    """各意图下的原型句列表（每条独立 embedding，取 max 相似度）。"""
    cfg = load_embedding_config()
    out: Dict[str, List[str]] = {}
    for label, spec in (cfg.get("intents") or {}).items():
        protos = spec.get("prototypes") if isinstance(spec, dict) else spec
        if protos is None:
            continue
        if isinstance(protos, str):
            protos = [p.strip() for p in protos.split() if p.strip()]
        elif isinstance(protos, list):
            protos = [str(p).strip() for p in protos if str(p).strip()]
        else:
            protos = []
        if protos:
            out[label] = protos
    return out


def get_prototype_query_types() -> Dict[str, QueryType]:
    cfg = load_embedding_config()
    mapping: Dict[str, QueryType] = {}
    for label, spec in (cfg.get("intents") or {}).items():
        if not isinstance(spec, dict):
            continue
        qt = spec.get("query_type", "rag_query")
        try:
            mapping[label] = QueryType(qt)
        except ValueError:
            mapping[label] = QueryType.RAG_QUERY
    return mapping


def merged_prototype_blob(label: str) -> str:
    """兼容旧测试：合并为空格分隔的长文本。"""
    return " ".join(get_prototype_texts().get(label, []))


def save_thresholds(
    thresholds: Dict[str, float],
    *,
    calibrated_at: Optional[str] = None,
) -> None:
    """写回 YAML 中的 thresholds 段（保留 prototypes）。"""
    cfg = load_embedding_config(force_reload=True)
    cfg["thresholds"] = {
        "sim_threshold": round(float(thresholds["sim_threshold"]), 4),
        "sim_margin": round(float(thresholds["sim_margin"]), 4),
        "leave_submit_min_score": round(
            float(thresholds.get("leave_submit_min_score", 0.65)), 4
        ),
    }
    if calibrated_at:
        cfg["calibrated_at"] = calibrated_at
    cfg.setdefault("version", 2)
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(
            cfg,
            f,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        )
    load_embedding_config(force_reload=True)
