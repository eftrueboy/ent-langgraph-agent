# -*- coding: utf-8 -*-
"""工具 + RAG 混合意图与来源展示"""
import sys

sys.stdout.reconfigure(encoding="utf-8")

from services.intent import classify_intent, QueryType
from services.intent.confidence_routing import apply_confidence_routing
from services.planning import map_intent_to_route
from services.source_citation import normalize_answer_sources

QUERY = "张三的工资多少？另外婚假有几天"

print("=" * 70)
print("混合意图：", QUERY)
print("=" * 70)

result = classify_intent(QUERY)
print(f"类型: {result.query_type.value}")
print(f"主意图: {result.primary_intent}")
for st in result.sub_tasks:
    print(f"  [{st.task_id}] route={st.route} tool={st.tool_name} q={st.query}")

result2, meta = apply_confidence_routing(result, QUERY)
print(f"置信度处理: {meta['confidence_resolved_by']}")
print(f"处理后类型: {result2.query_type.value} 主意图: {result2.primary_intent}")

route = map_intent_to_route(result2)
assert route["intent"] == "HYBRID", route
assert route.get("execution_mode") == "hybrid"
assert route.get("rag_tasks"), "应有 RAG 子任务"
assert route.get("sub_tasks"), "应有工具子任务"
print(f"路由: intent={route['intent']} mode={route['execution_mode']}")
print(f"  rag_tasks={len(route['rag_tasks'])} tool_tasks={len(route['sub_tasks'])}")

print()
print("来源规范化:")
sample = "答案来源：知识库检索结果（文档1、文档2、文档4）"
mapping = {
    "文档1": "员工手册.pdf",
    "文档2": "员工手册.pdf",
    "文档4": "员工手册.pdf",
}
fixed = normalize_answer_sources(sample, mapping)
assert "文档1" not in fixed, fixed
assert fixed.endswith("（员工手册.pdf）"), fixed
print(f"  前: {sample}")
print(f"  后: {fixed}")

print()
print("OK — 混合意图路由与来源展示测试通过")
