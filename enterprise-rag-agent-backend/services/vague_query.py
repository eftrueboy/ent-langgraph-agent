"""
向后兼容 re-export（ind-9）。

实现已迁入 `services.intent.dialogue_preprocess`，由 `dialogue_context` 统一编排。
"""
from services.intent.dialogue_preprocess import (
    FOLLOW_UP_MARKERS,
    PERSON_FOLLOWUP_DOMAIN_MAP,
    POLICY_CONTEXT_HINTS,
    is_contextual_follow_up,
    is_name_response,
    is_vague_query,
    merge_person_anchor_with_followup,
)
from services.intent.person_name import (
    EXACT_VAGUE_PHRASES,
    has_domain_hint,
    is_bare_person_name,
    normalize_short_query,
)

__all__ = [
    "EXACT_VAGUE_PHRASES",
    "FOLLOW_UP_MARKERS",
    "POLICY_CONTEXT_HINTS",
    "PERSON_FOLLOWUP_DOMAIN_MAP",
    "has_domain_hint",
    "is_bare_person_name",
    "is_contextual_follow_up",
    "is_name_response",
    "is_vague_query",
    "merge_person_anchor_with_followup",
    "normalize_short_query",
]
