# 架构演进路线图（Vision → 现网 → 下一步）

对照「Input → Guard → Intent → Slot → Planner → Graph → Tool/RAG → Output Guard → Memory → Stream」目标架构，以及 ind-11 已落地能力，列出后续三阶段改造范围。

**现状摘要（2026-05-31）**

| 能力 | 状态 |
|------|------|
| Input Guard | ✅ `guardrails/input_guard` |
| Intent 理解（无 action） | ✅ `intent_classifier_node` |
| 路由映射 | ✅ 仅 `plan_route_and_action`（Planner） |
| Planner 唯一 action | ✅ `plan_from_intent` |
| Rewrite 主链路 | ✅ `rewrite_query` → `search` |
| 多轮 DM 状态 | ✅ `DMState` + `pending.state` |
| 单轮运行时 FSM | ✅ Phase 1 `ConversationPhase`（可观测） |
| Slot 独立节点 | ✅ `slot_filling` 图节点 |
| Intent 契约 `IntentUnderstanding` | ✅ Phase 2 |
| Output Guard 热路径 | ✅ Phase 4 |
| Planner `MULTI` action | ✅ Phase 4 |

---

## Phase 1 — 运行时 FSM（可观测）✅ 已落地

**目标：** 单轮 `/ask` 在 LangGraph 各节点显式写入 `conversation_phase`，SSE metadata 可观测。

| 文件 | 改动 |
|------|------|
| `services/langgraph_agent/conversation_phase.py` | 新增 `ConversationPhase` + `with_phase()` |
| `services/langgraph_agent/state.py` | `AgentState.conversation_phase` |
| `nodes/*.py` | 各节点 return 带 phase |
| `langgraph_agent/app.py` | metadata 透出 `conversation_phase`；结束 emit `DONE` |
| `tests/test_conversation_phase.py` | gate 断言 |

**与 `DMState` 关系：** `DMState` = 跨轮 pending；`ConversationPhase` = 单轮图内阶段。`WAITING_SLOT` 与 `COLLECT_SLOTS` 语义对齐。

---

## Phase 2 — Intent 输出瘦身 ✅ 已落地（公共 API）

**目标：** 对外契约 `{ primary_intent, slots, missing, hints }`；`route_map` 仅 Planner 内部。

| 文件 | 改动 |
|------|------|
| `services/intent/models.py` | `IntentUnderstanding` + `IntentResult.to_understanding()` |
| `services/planning/intent_state.py` | `understanding` 字段；`plan_context` 仅 `conf_meta` |
| `services/intent/route_map.py` | 标注内部 API；经 `services.planning` 导出 |
| `AgentState.understanding` | SSE metadata 透出 primary_intent / missing |
| `tests/test_intent_understanding.py` | gate |

**后续（可选）：** `classify_core` 直接返回 `IntentUnderstanding`，逐步减少 `IntentResult` 对外暴露。

---

## Phase 3 — Slot Filling 独立节点 ✅ 已落地（方案 A）

**目标：** 图结构 `intent_classifier → slot_filling → planner`。

| 文件 | 改动 |
|------|------|
| `services/planning/slot_filling.py` | `route_and_fill_slots` / `apply_slot_filling_to_route` |
| `services/langgraph_agent/nodes/slot_filling.py` | 路由 + try_fill，不写 action |
| `services/planning/plan_from_intent.py` | `plan_action_from_routed_state`；`resolve_action_from_route(slot_fill_applied=)` |
| `services/langgraph_agent/graph.py` | 加边 slot_filling |
| `tests/test_slot_filling_node.py` | gate |

**方案 A：** slot 节点只做补槽归一化；Planner 仍唯一产出 action 并 `enter_slot_collection`。

---

## Phase 4 — Output Guard + MULTI Action ✅ 已落地

| 项 | 文件 |
|----|------|
| `finalize_output` / `guard_stream_delta` | `guardrails/output_guard.py` |
| Executor 出站校验 | `nodes/executor.py` |
| SSE content 校验 | `langgraph_agent/app.py` |
| MULTI_TOOL → `action: MULTI` | `plan_from_intent`、`Action.MULTI`、`edges.py`、`call_tool.py` |
| 测试 | `tests/test_phase4_output_multi.py` |

---

## 推荐实施顺序

```text
Phase 1～5 ✅（铁律 S1–S5 见 [public_api.md](./public_api.md)）
```

**铁律进展（Phase 5+）**

| 铁律 | 状态 |
|------|------|
| Pending 单入口 `enter_slot_collection` | ✅ S1：MULTI_TOOL 缺参已统一 |
| 澄清不重复 `clarify_resolved` | ✅ S2 |
| 补槽单出口 `apply_slot_filling_to_route` | ✅ S3 |
| 执行续跑 `planning/replan.py` | ✅ S4 |
| 架构 gate `test_architecture_s5.py` | ✅ S5 |
| 澄清单路径 + 无 LOW_CONFIDENCE 硬编码 | ✅ ④ 短期 |
| 评估单路径 `plan_route_and_action` | ✅ ⑤ |
| 续跑 Plan 文档（`replan.py`） | ✅ ② |
| LLM 澄清写入 clarify_thought（`llm_clarify`） | ✅ ④ 长期 |
| HYBRID action = SEARCH；DEPENDENT intent 保持 DEPENDENT_TASKS | ✅ ① |
| MULTI_TOOL/HYBRID 全系列 action 标注 | ✅ ② |
| archive `_route_intent_result` 标注废弃 | ✅ ⑤ |
| replan_after_rag() 导出 + 架构门禁 | ✅ ③ |
| public_api.md 补全 replan 函数签名表 | ✅ ④ |
