import services.rag_service as rag_service
from services.rag_service import _compose_search_query


def test_compose_search_query_prefers_expanded_when_rewrite_same_as_original(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "expand_search_query",
        lambda original: f"{original} 扩展词",
    )
    assert _compose_search_query("员工手册", "员工手册") == "员工手册 扩展词"


def test_compose_search_query_prefers_rewrite_when_expand_no_change(monkeypatch):
    monkeypatch.setattr(
        rag_service,
        "expand_search_query",
        lambda original: original,
    )
    assert _compose_search_query("员工手册", "手册 获取 领取") == "手册 获取 领取"
