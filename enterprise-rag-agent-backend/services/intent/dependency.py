# -*- coding: utf-8 -*-
"""
任务依赖分析模块（P2a 重构：规则驱动）。

每条规则定义：condition（触发条件）+ source_match/target_match（源/目标 SubTask 选择）
+ 可选 params_fn（合并参数）。新增依赖只需在 dependency_rules.py 中追加配置。

【与旧实现对比】
旧：_set_leave_dependency / _set_reimburse_dependency 硬编码两对依赖
新：analyze_dependencies 遍历 DEPENDENCY_RULES，按 priority 顺序匹配并执行
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from .models import SubTask
from .dependency_rules import DEPENDENCY_RULES
from .dag import DAG, build_dag, generate_execution_plan

_logger = logging.getLogger(__name__)


def analyze_dependencies(
    sub_tasks: List[SubTask],
    full_query: str = "",
) -> List[SubTask]:
    """
    分析任务依赖关系（规则驱动）。

    对 DEPENDENCY_RULES 中每条 enabled=True 的规则：
      1. 检查 condition(sub_tasks, full_query) 是否满足
      2. 若满足，从 sub_tasks 中找 source_match(source) 和 target_match(target)
      3. 将 target.depends_on 添加 source.task_id
      4. 若有 params_fn，调用 params_fn(target, source) 合并参数

    同一 target 可被多条规则命中（params_fn 会多次合并，以最后一次为准）。

    Args:
        sub_tasks: SubTask 列表
        full_query: 原始查询字符串（供 condition 参考）

    Returns:
        更新后的 sub_tasks（含 depends_on 和 params 合并）
    """
    if len(sub_tasks) < 2:
        return sub_tasks

    # 按 priority 排序，只取 enabled 的规则
    enabled_rules = sorted(
        (r for r in DEPENDENCY_RULES if r.get("enabled", True)),
        key=lambda r: r.get("priority", 999),
    )
    _logger.info(
        "[analyze_dependencies] rules=%d sub_tasks=%d full_query=%r",
        len(enabled_rules), len(sub_tasks), (full_query or "")[:50],
    )

    for rule in enabled_rules:
        rule_name = rule.get("name", "?")
        try:
            condition_fn = rule.get("condition")
            if not condition_fn:
                _logger.warning("[analyze_dependencies] rule=%r has no condition", rule_name)
                continue

            if not condition_fn(sub_tasks, full_query):
                continue

            _logger.info("[analyze_dependencies] rule=%r triggered", rule_name)
            _apply_rule(sub_tasks, rule)

        except Exception as exc:
            _logger.exception(
                "[analyze_dependencies] rule=%r error: %s",
                rule_name, exc,
            )
            # 单条规则失败不阻断其他规则

    return sub_tasks


def _apply_rule(sub_tasks: List[SubTask], rule: Dict[str, Any]) -> None:
    """对单条规则执行依赖绑定和参数合并。"""
    source_match = rule.get("source_match")
    target_match = rule.get("target_match")
    params_fn = rule.get("params_fn")

    if not source_match or not target_match:
        return

    sources = [st for st in sub_tasks if source_match(st)]
    targets = [st for st in sub_tasks if target_match(st)]

    for target in targets:
        # 取第一个匹配的 source（与旧逻辑一致：取第一个）
        source = next((s for s in sources if s != target), None)
        if source is None:
            continue

        # 设置 depends_on
        if source.task_id not in target.depends_on:
            target.depends_on.append(source.task_id)
            _logger.debug(
                "[_apply_rule] rule=%r target=%r depends_on += %r",
                rule.get("name"), target.task_id, source.task_id,
            )

        # 合并 params（可选）
        if params_fn:
            try:
                new_params = params_fn(target, source)
                if new_params:
                    target.params.update(new_params)
                    _logger.debug(
                        "[_apply_rule] rule=%r target=%r params updated: %r",
                        rule.get("name"), target.task_id, list(new_params.keys()),
                    )
            except Exception as exc:
                _logger.warning(
                    "[_apply_rule] rule=%r params_fn error: %s",
                    rule.get("name"), exc,
                )


def has_dependencies(sub_tasks: List[SubTask]) -> bool:
    return any(st.depends_on for st in sub_tasks)


def build_task_dag(sub_tasks: List[SubTask]) -> DAG:
    return build_dag(sub_tasks)


def get_execution_plan(sub_tasks: List[SubTask]) -> dict:
    dag = build_dag(sub_tasks)
    return generate_execution_plan(dag)


def get_execution_order(sub_tasks: List[SubTask]) -> List[List[str]]:
    dag = build_dag(sub_tasks)
    return dag.execution_layers
