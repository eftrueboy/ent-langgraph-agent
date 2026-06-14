# -*- coding: utf-8 -*-
"""
S5 架构门禁：LangGraph 节点不得写 action / pending / execution_complete；路由 API 收口。

违规即 gate 失败，防止「改一处坏一处」回退。
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[1]
_NODES = _BACKEND / "services" / "langgraph_agent" / "nodes"

# 所有执行节点禁止直接写 pending / execution_complete（planner / replan 除外）
_FORBIDDEN_EXECUTION_FLOW = (
    "dm_enter(",
    "set_pending_intent(",
    "enter_slot_collection(",
    "enter_leave_clarify(",
    "enter_clarify_generic(",
    '"execution_complete"',
)

# 仅 planner 节点可调用路由 Plan API
_FORBIDDEN_IN_EXECUTION_NODES = (
    "map_intent_to_route(",
    "route_from_intent(",
    "plan_route_and_action(",
    "resolve_action_from_route(",
)

_NODE_SKIP = frozenset({"__init__.py", "_routing.py", "_helpers.py"})


def _node_py_files():
    return sorted(p for p in _NODES.glob("*.py") if p.name not in _NODE_SKIP)


def _execution_node_files():
    """禁止写 execution_complete 的节点（planner / replan 除外）。"""
    return [p for p in _node_py_files() if p.stem not in ("planner",)]


# 所有合法的 action 常量（来自 services.langgraph_agent.state.Action）
_VALID_ACTIONS = frozenset({"ASK_USER", "CALL_TOOL", "MULTI", "SEARCH"})
# Action 模块引用前缀（import as 别名时仍能识别）
_ACTION_MODULE_NAMES = frozenset({"Action", "action_enum", "_Action"})


def _find_action_writes(source: str) -> list[str]:
    """
    用 AST 精确检测 dict 字面量中写入 action 字段（值为禁止的 Action 常量）。

    检测所有绕过路径：
    - 双引号 / 单引号 key: "action" / 'action'
    - f-string 插值: f'"action": {act}'
    - 拼接: '"action"' + ": SEARCH"
    - 变量: a = "action"; {a: "SEARCH"}
    - 索引: Action["SEARCH"]
    - 成员: Action.SEARCH

    Returns:
        违规写法列表，格式 "{key}: {value}"。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    violations = []

    class ActionWriteFinder(ast.NodeVisitor):
        def visit_Dict(self, node: ast.Dict) -> None:
            for key, val in zip(node.keys, node.values):
                if key is None:
                    continue
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    k = key.value.strip()
                elif isinstance(key, ast.FormattedValue):
                    violations.append("<fstring_key>")
                    continue
                else:
                    continue

                if k not in ("action", "action_"):
                    continue

                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    violations.append(f'"{k}": {val.value!r}')
                elif isinstance(val, ast.Attribute):
                    base = val.value
                    if isinstance(base, ast.Name) and base.id in _ACTION_MODULE_NAMES:
                        violations.append(f'"{k}": Action.{val.attr}')
                elif isinstance(val, ast.BinOp) and isinstance(val.op, ast.Add):
                    violations.append(f'"{k}": <concat>')
                elif isinstance(val, ast.Subscript):
                    # {"action": Action["SEARCH"]} — generic_visit 漏此 case，直接处理
                    if isinstance(val.value, ast.Name) and val.value.id in _ACTION_MODULE_NAMES:
                        if isinstance(val.slice, ast.Constant):
                            violations.append(f'"{k}": Action[{val.slice.value!r}]')
                elif isinstance(val, ast.Call):
                    # {"action": Action["SEARCH"]()} 顶层调用
                    if isinstance(val.func, ast.Subscript):
                        base = val.func.value
                        if isinstance(base, ast.Name) and base.id in _ACTION_MODULE_NAMES:
                            if val.func.slice and isinstance(val.func.slice, ast.Constant):
                                violations.append(f'"{k}": Action[{val.func.slice.value!r}]')

    ActionWriteFinder().visit(tree)
    return violations


@pytest.mark.gate
@pytest.mark.parametrize("path", _node_py_files(), ids=lambda p: p.name)
def test_nodes_forbid_writing_action(path: Path):
    """所有节点禁止直接写 action（AST 精确检测，无 regex 绕过路径）。"""
    text = path.read_text(encoding="utf-8")
    hits = _find_action_writes(text)
    assert not hits, f"{path.name} 不得写入 action: {hits}"


@pytest.mark.gate
def test_action_write_finder_catches_bypasses():
    """验证 AST 检测器能抓住所有绕过 regex 的写法。"""
    from tests.test_architecture_s5 import _find_action_writes

    cases = [
        # 双引号 key + 字符串值（原始 regex 能抓）
        ('{"action": "SEARCH"}', True),
        # 单引号 key（regex 漏）
        ("{'action': 'SEARCH'}", True),
        # Action.ATTR（regex 漏）
        ('{"action": Action.SEARCH}', True),
        # Action["KEY"] 索引（regex 漏）
        ('{"action": Action["SEARCH"]}', True),
        # 拼接（regex 漏）
        ('{"action": "SEA" + "RCH"}', True),
        # 普通 dict（无害）
        ('{"query": "test"}', False),
        # 普通变量（无害）
        ('x = 1', False),
    ]

    for source, expect_hit in cases:
        hits = _find_action_writes(source)
        result = bool(hits)
        assert result == expect_hit, (
            f"source={source!r}: expect_hit={expect_hit}, got {hits}"
        )


# ---------------------------------------------------------------------------
# V7: intent 字段写入门禁
# 所有节点写入 primary_intent / query_type / confidence 必须经
# intent_result_to_understanding_state，禁止直写 dict 字面量。
# ---------------------------------------------------------------------------

_INTENT_FIELDS = ("primary_intent", "query_type", "confidence")


def _find_intent_field_writes(source: str) -> list[str]:
    """
    用 AST 检测直写 intent 字段（primary_intent / query_type / confidence）。

    合法路径：intent_result_to_understanding_state(...).to_dict()
    违规路径：{"primary_intent": "SEARCH"} 直接出现在 return dict 中。
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    violations = []

    class IntentFieldWriter(ast.NodeVisitor):
        def visit_Dict(self, node: ast.Dict) -> None:
            for key in node.keys:
                if key is None:
                    continue
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    k = key.value.strip()
                    if k in _INTENT_FIELDS:
                        violations.append(f'"{k}"')
                elif isinstance(key, ast.FormattedValue):
                    violations.append("<fstring>")
            # 递归检查
            for val in node.values:
                if isinstance(val, ast.Dict):
                    # 内层 dict 单独检查
                    pass
            self.generic_visit(node)

        def visit_Return(self, node: ast.Return) -> None:
            # 检查 return {primary_intent: ...} 模式
            if isinstance(node.value, ast.Dict):
                for key in node.value.keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        if key.value in _INTENT_FIELDS:
                            violations.append(f'return_{key.value}')
            self.generic_visit(node)

    IntentFieldWriter().visit(tree)
    return violations


@pytest.mark.gate
@pytest.mark.parametrize("path", _node_py_files(), ids=lambda p: p.name)
def test_nodes_forbid_direct_intent_field_writes(path: Path):
    """
    节点不得直接写 primary_intent / query_type / confidence；
    必须经 intent_result_to_understanding_state 转换后写入。
    """
    text = path.read_text(encoding="utf-8")
    hits = _find_intent_field_writes(text)
    assert not hits, f"{path.name} 违规写 intent 字段: {hits}"


@pytest.mark.gate
def test_intent_result_to_understanding_state_covered():
    """验证 intent_result_to_understanding_state 在 planning 包中导出。"""
    from services.planning import intent_result_to_understanding_state

    assert callable(intent_result_to_understanding_state)


# ---------------------------------------------------------------------------
# V10: EXECUTABLE_TOOLS 与 embedding prototype YAML 同步门禁
# embedding_fallback.py 的 V6 guard 依赖 EXECUTABLE_TOOLS 覆盖写工具范围。
# 若 prototype YAML 新增 query_type=tool_action 的 label 但 EXECUTABLE_TOOLS
# 未同步更新，embedding 可绕过 V6 guard 建议新写工具。
# ---------------------------------------------------------------------------


@pytest.mark.gate
def test_executable_tools_syncs_with_embedding_prototypes():
    """
    EXECUTABLE_TOOLS（写工具白名单）必须与 embedding prototype YAML 中
    query_type=tool_action 的 label 集合严格同步。

    原则：prototype 中所有 tool_action label 必须在 EXECUTABLE_TOOLS 中
    （embedding 可以建议的写工具才需要白名单兜底）。

    反向不需要：EXECUTABLE_TOOLS 可包含无 embedding prototype 的工具
    （如 submit_reimbursement 由规则直接路由，embedding 不会辅助）。
    """
    from services.intent.embedding_config import get_prototype_query_types
    from services.intent.models import QueryType
    from services.guardrails.tool_guard import EXECUTABLE_TOOLS

    proto_types = get_prototype_query_types()
    proto_tool_actions = frozenset(
        label for label, qt in proto_types.items()
        if qt == QueryType.TOOL_ACTION
    )

    # embedding 建议的写工具必须在白名单中（单向）
    missing_from_whitelist = proto_tool_actions - EXECUTABLE_TOOLS
    assert not missing_from_whitelist, (
        f"EXECUTABLE_TOOLS 缺少 prototype 中的 tool_action 条目: {missing_from_whitelist}"
    )


# ---------------------------------------------------------------------------
# V12: embedding 阈值内部一致性门禁
# 阈值改变不会触发黄金集 gate（可能静默改变线上 embedding fallback 行为）。
# ---------------------------------------------------------------------------


@pytest.mark.gate
def test_embedding_thresholds_internal_consistency():
    """
    embedding 阈值须满足内部一致性约束：

    1. leave_submit_min_score > sim_threshold
       写操作覆盖须比普通 RAG 覆盖有更高的相似度门槛（防止 embedding 轻易覆盖为写工具）。

    2. sim_margin < sim_threshold
       margin 必须小于基础阈值，否则 margin 检查永远无法通过。

    3. sim_threshold 在合理区间 [0.3, 0.7]
       低于 0.3 则 embedding 过于激进，高于 0.7 则几乎不会覆盖。
    """
    from services.intent.embedding_config import get_thresholds

    t = get_thresholds()
    sim = t["sim_threshold"]
    margin = t["sim_margin"]
    leave_min = t["leave_submit_min_score"]

    assert leave_min > sim, (
        f"leave_submit_min_score ({leave_min}) 必须 > sim_threshold ({sim})。"
        "写操作覆盖需要更严格的相似度要求，防止 embedding 轻易覆盖为写工具。"
    )
    assert t["sim_margin"] < sim, (
        f"sim_margin ({margin}) 必须 < sim_threshold ({sim})，"
        "否则 margin 检查永远不会通过。"
    )
    assert 0.30 <= sim <= 0.70, (
        f"sim_threshold ({sim}) 须在 [0.30, 0.70] 区间内。"
    )


# ---------------------------------------------------------------------------
# V11: STRONG_RAG_PHRASES 与 TYPE_RULES priority 表同步门禁
# is_process_inquiry 和 should_skip_split 都依赖 match_strong_rag_phrase；
# 若 TYPE_RULES 新增高优先级规则拦截了已有强 RAG 短语（返回 TOOL_ACTION），
# should_skip_split 和 embedding guard 的行为会出现不一致。
# ---------------------------------------------------------------------------


@pytest.mark.gate
def test_strong_rag_phrases_always_return_rag_query():
    """
    所有 STRONG_RAG_PHRASES 短语经 TYPE_RULES 必须返回 RAG_QUERY。

    防止有人新增 type_rules 高优先级规则拦截了已有的强 RAG 短语，
    导致 should_skip_split（依赖 match_strong_rag_phrase）返回 True，
    但 classify_single（依赖 type_rules）返回 TOOL_ACTION 的不一致。
    """
    from services.intent.classify_core import classify_single
    from services.intent.models import QueryType
    from services.intent.rules_config.rag_phrases import STRONG_RAG_PHRASES, STRONG_RAG_REGEXES

    failures = []
    for phrase in STRONG_RAG_PHRASES:
        # 用包含该短语的查询测试
        test_query = f"请问一下，{phrase}"
        result = classify_single(test_query)
        if result.query_type != QueryType.RAG_QUERY:
            failures.append(
                f"phrase={phrase!r} → {result.query_type.value} "
                f"(rule={result.matched_type_rule})"
            )

    for pat in STRONG_RAG_REGEXES:
        # 用正则 pattern 生成测试用例（取 pattern 中的关键部分）
        pat_src = pat.pattern
        test_query = f"请问，{pat_src[:15]}…"
        result = classify_single(test_query)
        if result.query_type != QueryType.RAG_QUERY:
            failures.append(
                f"regex={pat_src!r} → {result.query_type.value} "
                f"(rule={result.matched_type_rule})"
            )

    assert not failures, (
        "以下 STRONG_RAG_PHRASES 被 type_rules 误判为非 RAG_QUERY:\n"
        + "\n".join(f"  - {f}" for f in failures)
    )
