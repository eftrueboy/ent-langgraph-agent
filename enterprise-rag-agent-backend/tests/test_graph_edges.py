# -*- coding: utf-8 -*-
"""P0.3：图路由与 handle_error 接线"""
from services.langgraph_agent.edges import (
    has_fatal_error,
    route_after_planner,
    route_after_call_tool,
    route_after_search,
    should_continue,
)
from services.langgraph_agent.state import Action
from services.langgraph_agent.graph import build_graph


def test_has_fatal_error():
    assert has_fatal_error({"error": "x"}) is True
    assert has_fatal_error({"error": "x", "full_answer": "ok"}) is False
    assert has_fatal_error({}) is False


def test_route_after_call_tool_error():
    assert route_after_call_tool({"error": "boom"}) == "handle_error"


def test_route_after_search_error():
    assert route_after_search({"error": "boom"}) == "handle_error"
    assert route_after_search({"has_next_task": True}) == "call_tool"
    assert route_after_search({}) == "executor"


def test_route_after_planner():
    assert route_after_planner({"action": Action.ASK_USER.value}) == "ask_user"
    assert route_after_planner({"action": Action.CALL_TOOL.value}) == "call_tool"
    assert route_after_planner({"action": Action.MULTI.value}) == "call_tool"
    assert route_after_planner({"action": Action.SEARCH.value}) == "search"


def test_should_continue_error():
    assert should_continue({"error": "e"}) == "handle_error"
    assert should_continue({"full_answer": "done"}) == "__end__"


def test_graph_compiles_with_handle_error():
    g = build_graph()
    nodes = set(g.nodes.keys())
    assert "handle_error" in nodes
    assert "intent_classifier" in nodes
    # ask_user 应能到达 END（编译后不暴露边细节，仅验证可编译）
    compiled = g.compile()
    assert compiled is not None


if __name__ == "__main__":
    test_has_fatal_error()
    test_route_after_call_tool_error()
    test_route_after_search_error()
    test_route_after_planner()
    test_should_continue_error()
    test_graph_compiles_with_handle_error()
    print("test_graph_edges: all passed")
