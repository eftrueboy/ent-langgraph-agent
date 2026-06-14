# 对外 API 命名约定（Phase 5）

跨模块、SSE、评估脚本统一使用下表名称；内部实现可保留历史字段别名。

## Intent 理解层（公共）

| 对外名 | 类型 | 含义 | 内部别名（兼容） |
|--------|------|------|------------------|
| `primary_intent` | string? | 主工具或 `HYBRID` / `MULTI_TOOL` | `IntentResult.primary_intent` |
| `slots` | object | 已抽取槽位 | `params`、`IntentUnderstanding.slots` |
| `missing` | string[] | schema 级缺参 | `missing_fields` |
| `hints` | object | 置信度、复合子句、多轮来源等 | `plan_context` 历史字段已迁入 `understanding.hints` |

**容器：** `AgentState.understanding` = `{ primary_intent, slots, missing, hints }`

## Planner / 执行层（非 Intent 公共）

| 对外名 | 含义 | 产出模块 |
|--------|------|----------|
| `route_intent` | 图路由用 intent 字段 | `plan_route_and_action` → `state.intent` |
| `action` | `ASK_USER` / `CALL_TOOL` / `MULTI` / `SEARCH` | `planner_node` |
| `execution_mode` | `parallel` / `hybrid` / `dependent` | Planner |
| `sub_tasks` | 含 `route: tool\|rag` 的执行计划 | Planner（非理解层公共契约） |

**Replan 续跑函数（`services.planning`）：**

| 函数 | 用途 | 调用方 |
|------|------|--------|
| `replan_after_rag(state, completed_rag_tasks)` | RAG 后统一续跑（search_node 专用） | `search_node` |
| `replan_dependent_after_rag(state, completed_tasks)` | DEPENDENT DAG 找下一步 tool | `replan_after_rag` |
| `replan_dag_call_next(state, next_task, completed_tasks)` | DAG 成功一步后继续 | `call_tool_*` 节点 |
| `replan_collect_slots(session_id, tool_name, params, missing_fields, query?, reason?, ttl_seconds?)` | 缺槽追问 | 各执行节点 |
| `replan_guard_ask_user(thought)` | 闸门拒绝 → ASK_USER | 各执行节点 |
| `replan_tool_missing_from_error(...)` | 工具缺参错误 → ASK_USER | `call_tool_*` 节点 |
| `find_next_dependent_tool(sub_tasks, completed_task_ids)` | DAG 找下一可执行 tool | `replan_dependent_after_rag` |

**禁止从 `services.intent` 导入：** `map_intent_to_route`、`route_from_intent` → 使用 `services.planning`。

## 单轮 / 跨轮状态

| 枚举 | 作用域 |
|------|--------|
| `ConversationPhase` | 单轮 LangGraph 节点（SSE `conversation_phase`） |
| `DMState` | 跨轮 `pending.state` |

## Guardrails

| 函数 | 用途 |
|------|------|
| `validate_query` | 入站 |
| `check_tool_execution_allowed` | 工具闸门（Planner 路由内） |
| `guard_stream_delta` | 流式 chunk |
| `finalize_output` | 出站全文 |

## 主链路（现网）

```text
Input → validate_query
  → intent_classifier (understanding)
  → slot_filling (slots/missing only)
  → planner (route + action)
  → call_tool | rewrite_query → search | ask_user
  → executor → finalize_output → stream
```

## 架构铁律（S5，gate 强制）

| 铁律 | 允许模块 |
|------|----------|
| 写 `action` | `plan_from_intent.py`、`replan.py`、`clarify_decision.py` |
| 澄清 → ASK_USER | **仅** `resolve_clarify_decision`（route 后统一消费 `clarify_thought`） |
| 写 pending | `services/write_action_flow.py`（经 `enter_*`） |
| 路由 `map_intent_to_route` | `services/planning`（**禁止** `langgraph_agent/nodes` 导入） |
| LangGraph 节点 | 只读 `action`；续跑调用 `planning.replan_after_rag` |
| 黄金集评估 | 与 `planner_node` 同轨：`plan_route_and_action`（禁止单独 `route_from_intent` + plan 双轨） |

违规检测：`tests/test_architecture_s5.py`（`pytest -m gate`）。
