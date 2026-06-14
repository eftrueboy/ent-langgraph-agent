# -*- coding: utf-8 -*-
"""意图分类 + 置信度测试"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from services.intent import classify_intent, QueryType, ConfidenceLevel
from services.intent.confidence_routing import apply_confidence_routing
from services.planning import map_intent_to_route

print("=" * 70)
print("意图分类测试（Phrase 优先）")
print("=" * 70)

test_cases = [
    # RAG — 强 Phrase
    ('年假有几天', QueryType.RAG_QUERY, ConfidenceLevel.HIGH),
    ('请假流程是什么', QueryType.RAG_QUERY, ConfidenceLevel.HIGH),
    ('我想请假，需要什么流程', QueryType.RAG_QUERY, ConfidenceLevel.HIGH),
    ('我想报销，应该怎么走流程', QueryType.RAG_QUERY, ConfidenceLevel.HIGH),

    # TOOL_QUERY
    ('张三的年假还有多少天', QueryType.TOOL_QUERY, ConfidenceLevel.HIGH),
    ('张三考勤怎么样', QueryType.TOOL_QUERY, ConfidenceLevel.HIGH),

    # TOOL_ACTION — 强/弱操作词
    ('我要请假', QueryType.TOOL_ACTION, ConfidenceLevel.HIGH),
    ('帮我请假', QueryType.TOOL_ACTION, ConfidenceLevel.HIGH),
    ('我想报销，帮我提交一下', QueryType.TOOL_ACTION, ConfidenceLevel.HIGH),
    ('我想请假', QueryType.LOW_CONFIDENCE, ConfidenceLevel.LOW),

    # DEPENDENT_TASKS
    ('张三的年假还有多少天，顺便帮提交申请', QueryType.DEPENDENT_TASKS, ConfidenceLevel.MEDIUM),
]

all_pass = True
for query, expected_type, expected_level in test_cases:
    result = classify_intent(query)

    type_ok = result.query_type == expected_type
    level_ok = result.confidence_level == expected_level
    status = 'OK' if type_ok and level_ok else 'FAIL'

    if status == 'FAIL':
        all_pass = False

    print(f'{status:4} | {query}')
    print(f'     类型: {result.query_type.value:20} (期望: {expected_type.value})')
    print(f'     置信度: {result.confidence_level.value:10} (期望: {expected_level.value})')
    print(f'     分数: rag={result.rule_scores.rag_score:.1f}, action={result.rule_scores.action_score:.1f}, gap={result.rule_scores.gap:.1f}')
    if result.rule_scores.matched_keywords:
        print(f'     命中: {result.rule_scores.matched_keywords[:4]}')
    print()

print("=" * 70)
print("路由验证（含 Embedding 阻断）")
print("=" * 70)

routing_cases = [
    '我想请假，需要什么流程',
    '我想报销，应该怎么走流程',
    '我想报销，帮我提交一下',
    '张三的工资多少？另外婚假有几天',
    '我想请假',
]
for q in routing_cases:
    r, meta = apply_confidence_routing(classify_intent(q), q)
    route = map_intent_to_route(r)
    print(f'{q}')
    print(f'  → type={r.query_type.value}, route={route["intent"]}, resolved={meta["confidence_resolved_by"]}')

print()
print("=" * 70)
print("DAG 执行计划测试")
print("=" * 70)

result = classify_intent("张三的年假还有多少天，顺便帮提交申请")
print(f"类型: {result.query_type.value}")
print(f"置信度: {result.confidence_level.value} ({result.confidence:.2f})")
for st in result.sub_tasks:
    deps = f', depends={st.depends_on}' if st.depends_on else ''
    print(f'  [{st.task_id}] {st.tool_name}: {deps}')

print()
print("=" * 70)
print('All tests passed!' if all_pass else 'Some tests may need adjustment!')
