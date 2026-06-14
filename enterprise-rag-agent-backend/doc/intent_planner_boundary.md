# Intent 与 Planner 职责边界（ind-11）

本文定义 **Intent 理解层** 与 **Planner 决策层** 的契约与现网函数清单。改路由/规划前先读本文，避免在错误层级打补丁。

相关文档：

- [ARCHITECTURE.md](./ARCHITECTURE.md) — 分层与 `/ask` 路径
- [evolution_roadmap.md](./evolution_roadmap.md) — Vision 演进三阶段
- [dialogue_state_machine.md](./dialogue_state_machine.md) — 跨轮 DM / pending

---

## 1. 为什么要分边界

现网一次 `/ask` 中，**语义理解**与**执行决策**已拆到两个 LangGraph 节点：

```text
intent_classifier_node     planner_node
  ├─ classify_intent         └─ plan_route_and_action（唯一 Plan 入口）
  ├─ apply_confidence_routing    ├─ route_from_intent + route_map（内部）
  └─ IntentUnderstanding          ├─ resolve_clarify_decision
                                 ├─ apply_slot_filling_to_route（唯一补槽）
                                 └─ resolve_action_from_route / enter_slot_collection

续跑 Plan（S4，图内 search / DAG / 工具报错后）→ ``services/planning/replan.py``
  ├─ replan_dependent_after_rag / replan_dag_call_next
  ├─ replan_collect_slots / replan_tool_missing_from_error
  └─ replan_guard_ask_user

planner ─┬─ ask_user
         ├─ call_tool
         └─ rewrite_query → search → executor
```

划界后应能明确回答：

- **route_intent**（`SEARCH` / `DEPENDENT_TASKS` / tool_name）→ `plan_route_and_action` 产出（内部 `route_from_intent`）
- **action**（`ASK_USER` / `CALL_TOOL` / `SEARCH` / `MULTI`）→ **首轮** `plan_route_and_action`；**续跑** `replan.py`

---

## 2. 目标契约（North Star）

### 2.1 Intent 层：只回答「用户要什么」（Phase 2 ✅）

**输入**：`query`、`history`、`pending`  
**对外契约**：`IntentUnderstanding`（`services/intent/models.py`）

| 公共字段 | 含义 | 示例 |
|----------|------|------|
| `primary_intent` | 主工具或复合标记 | `submit_leave_approval` / `HYBRID` |
| `slots` | 已抽取槽位 | `{name: 张三, days: 3}` |
| `missing` | 仍缺槽（schema 级） | `[employee_name, start_date]` |
| `hints` | 非路由元数据 | `query_type`、`confidence_*`、`classified_sub_tasks`、多轮 `dialogue_resolved_by` |

**LangGraph `AgentState` 镜像**（兼容）：`understanding` + `params`/`missing_fields` 与 slots/missing 同步；`plan_context.conf_meta` 供 Planner。

**内部仍用 `IntentResult`**：`classify_intent` → `to_understanding()`；Planner 经 `understanding_to_intent_result()` 还原。

**非 Intent 公共 API**：`services/intent/route_map.py` → 仅 `services.planning.route_from_intent` / `map_intent_to_route`。

**Intent 层不应产出**：

- `route_intent`（`SEARCH` / `DEPENDENT_TASKS` / tool_name）
- `action` / `execution_mode` / `sub_tasks.route`（执行计划属 Planner）
- `enter_slot_collection` / `dm_enter` 副作用

> 例外（可保留在 Intent 邻域）：**多轮续接**（`pending_fsm`、`dialogue_context`）属于「理解当前句在对话中的语义」，仍归 Intent/DM，不归 Planner。

### 2.2 Planner 层：只回答「下一步怎么做」

**首轮 Plan**（`plan_route_and_action` / `plan_from_intent`）：理解层 state → route + clarify + 补槽 + action。

**续跑 Plan**（`services/planning/replan.py`）：LangGraph 在 search / DAG / 工具缺参报错后更新 action；**有意**的第二 action 出口，不属于 Intent。

| 调用方 | 函数示例 |
|--------|----------|
| `planner_node` | `plan_route_and_action` |
| `call_tool_dag_node` | `replan_dag_call_next`、`replan_tool_missing_from_error` |
| search 后 dependent 首步 | `replan_dependent_after_rag` |

**输入**：`IntentResult` + `session_id` + 已有 `AgentState`  
**输出**：`Plan` → 写入 `AgentState.action` 及执行字段

| 字段 | 含义 |
|------|------|
| `action` | `ASK_USER` / `CALL_TOOL` / `MULTI` / `SEARCH` |
| `thought` | 面向用户的进度/澄清话术 |
| `execution_mode` | `single` / `parallel` / `hybrid` / `dependent` |
| `sub_tasks` / `rag_tasks` / `current_task_id` | DAG 执行计划 |
| `missing_fields` | Planner 二次校验后仍缺的槽 |

**Planner 层负责**：

- `IntentResult` → `action` 映射（含 HYBRID / MULTI_TOOL / DEPENDENT）
- 低置信 / 模糊 → 是否 ASK_USER（含澄清话术选择）
- 写工具闸门（`tool_route_guard`）**或** 明确委托给 `guardrails/tool_guard`
- 槽位仍缺 → `enter_slot_collection` / `dm_enter`
- DEPENDENT_TASKS 的第一步选 RAG 还是 tool

### 2.3 两层之间的标准接口（规划）

```python
# 目标接口（尚未独立成模块，本文作为演进契约）
@dataclass
class Plan:
    action: str                    # Action enum value
    intent: str                    # route_intent：SEARCH | tool_name | HYBRID | ...
    params: Dict[str, Any]
    missing_fields: List[str]
    thought: str
    execution_mode: Optional[str] = None
    sub_tasks: List[Dict] = field(default_factory=list)
    rag_tasks: List[Dict] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)  # resolved_by, degraded_code, ...
```

现网等价物：`intent_classifier_node` 返回的 dict ≈ `Plan` + 置信度字段；`planner_node` 在其上补全或覆盖 `action`。

---

## 3. 现网函数清单与职责对照

### 3.1 Intent 理解（应保持 / 归属 Intent）

| 模块 | 函数 | 职责 |
|------|------|------|
| `dialogue_context.py` | `resolve_before_classify` | 阶段 A：pending / 姓名 / 制度续问 / vague |
| `pending_fsm.py` | `advance_pending` | 多轮 pending 唯一入口 |
| `dialogue_preprocess.py` | `is_vague_query`, `merge_person_anchor_with_followup` | 模糊句 / anchor 合并 |
| `classifier.py` | `classify_intent` | 阶段 A+B 编排入口 |
| `classify_core.py` | `classify_single`, `classify_multi`, `determine_type` | 规则分类 + 槽位抽取 |
| `type_rules.py` | `match_type_rules` | 单轮类型表驱动 |
| `route_map.py` | `map_intent_to_route` | **Planner 内部**：IntentResult → route_intent（非 Intent 公共 API） |
| `leave_params.py` / `reimburse_params.py` | `parse_*`, `*_missing_fields` | 写操作槽位解析 |
| `dependency.py` | `analyze_dependencies` | 复合句依赖边 |
| `confidence.py` | `calculate_scores`, `calculate_confidence` | 规则打分 |
| `embedding_fallback.py` | `resolve_with_embedding` | 中置信语义兜底 |
| `llm_arbitration.py` | `arbitrate_with_llm` | 低置信 LLM 仲裁 |

### 3.2 今天「越界」在 Intent 节点的逻辑（演进时应下沉 Planner）

| 模块 | 函数 | 今天在做什么 | 目标归属 |
|------|------|--------------|----------|
| `confidence_routing.py` | `apply_confidence_routing` | 低置信时写 `clarify_*` plan_context | `planning/clarify_decision` |
| `nodes/_routing.py` | `_route_intent_result` | 兼容 re-export → `route_map` | 新代码用 `map_intent_to_route` |
| `planning/plan_from_intent.py` | `route_from_intent`, `plan_from_intent` | guard + action 决策 | Planner |
| `guardrails/tool_guard.py` | `check_tool_execution_allowed` | 拦截误路由 → ASK_USER | Guard 层；由 Planner 调用 |
| `intent_classifier.py` | `intent_classifier_node` | 合并上述全部 + 写 `action` | 拆为 `understand_intent_node` + `plan_node` |

### 3.3 Planner 节点（今天实际在做什么）

| 模块 | 函数 | 职责 | 备注 |
|------|------|------|------|
| `planner.py` | `planner_node` | 读 `state.action` / `intent`，映射 Action | 若 action 已预置则几乎透传 |
| `planner.py` | （内联） | `try_fill_missing` + `enter_slot_collection` | 槽位补全 — **合理归属 Planner** |
| `planner.py` | （内联） | DEPENDENT 第一步选 SEARCH / CALL_TOOL | **合理归属 Planner** |
| `edges.py` | `route_after_planner` | `action` → 图边 | 纯编排，不变 |

### 3.4 不属于 Intent 也不属于 Planner（邻域）

| 模块 | 职责 |
|------|------|
| `query_guard.py` | 输入 Guardrail（shim → `guardrails/input_guard`） |
| `guardrails/tool_guard.py` / `call_tool_guard.py` | 工具执行 Guard |
| `rag_service.py` + `nodes/rewrite_query.py` | RAG 子链路（rewrite 独立节点 + `retrieve_docs_core`） |
| `dialogue_manager.py` | 跨轮 pending 存储与 `dm_enter`/`dm_clear` |
| `write_action_flow.py` | 写操作 anchor / 槽位续接单源 |

---

## 4. 现网数据流（单轮）

```mermaid
sequenceDiagram
    participant U as User /ask
    participant IC as intent_classifier_node
    participant P as planner_node
    participant RM as map_intent_to_route
    participant TG as tool_guard
    participant PF as plan_from_intent
    participant G as LangGraph edges

    U->>IC: query, history, pending
    IC-->>P: 理解层 state（无 route/action）
    P->>PF: plan_from_intent
    PF->>RM: map_intent_to_route
    RM-->>PF: route_intent, params, missing
    PF->>TG: check_tool_execution_allowed
    PF->>PF: resolve_action_from_route
    P-->>G: action → ask_user | call_tool | search
```

---

## 5. 重叠热点（改代码前必查）

| # | 现象 | 根因位置 | 改意图规则时 | 改 Planner 时 |
|---|------|----------|--------------|---------------|
| H1 | 模糊句直接 ASK_USER | `clarify_decision` + `plan_from_intent` | ✓ 语境规则在 intent | ✓ action 在 Planner |
| H2 | HYBRID / MULTI_TOOL 结构 | `route_map.map_intent_to_route` | ✓ 先查 | 结构在映射层 |
| H3 | 写工具被拦回澄清 | `guardrails/tool_guard`（Planner 内调用） | 语境规则在 intent | 决策在 guard/planner |
| H4 | 缺姓名追问 | `missing_fields` 在 Intent；`enter_slot_collection` 在 Planner | 槽位定义在 intent | 追问时机在 planner |
| H5 | DEPENDENT 先 RAG 再报销 | `route_map` 建 DAG；Planner 选首步 action | sub_tasks 在 intent | 首步在 plan_from_intent |

---

## 6. 演进路线（建议分三期，不 Big Bang）

### Phase A — 契约显式化（不改行为）

- [x] `IntentResult` 结构化 metadata（`dialogue_resolved_by`, `route_source`, …）
- [x] 本文档 + ARCHITECTURE 交叉引用
- [x] `evaluate_intent` 注释标明：`route_intent` 由 `route_from_intent` 产出；`action` 由 `plan_from_intent` 产出

### Phase B — 决策下沉（不改行为）

1. [x] 新增 `services/planning/plan_from_intent.py`  
   - 迁入 `_route_intent_result` + 澄清/tool_guard + planner action 映射  
   - `classify_intent` 纯输出理解层 state
2. [x] `intent_classifier_node` 瘦身为：DM 预处理 → classify → confidence → 理解层 state  
3. [x] `planner_node` 调用 `plan_from_intent` 成为 **唯一** `action` 产出点  

### Phase C — Guard 与 RAG 显式化

1. [x] `services/guardrails/`：`input_guard`、`tool_guard`（实现已迁入，`tool_route_guard.py` 为 shim）、`output_guard`
2. [x] RAG：`nodes/rewrite_query.py` + `retrieve_docs_core`；trace stage `rag_rewrite` / `rag_retrieve`
3. [x] `clarify_decision` 替代 `preresolved_action`；Planner 为唯一 action 产出点

---

## 7. 什么不要动（避免过度拆分）

| 保留在 Intent | 理由 |
|---------------|------|
| `pending_fsm` / `dialogue_context` | 属于「这句话在对话里是什么意思」 |
| `parse_leave_submit_params` 等 | 槽位抽取是理解的一部分 |
| `type_rules` / `determine_type` | 语义分类，不是执行计划 |
| `QueryType.DEPENDENT_TASKS` 识别 | 复合句理解；**执行顺序**才归 Planner |

| 保留在 Planner / 编排 | 理由 |
|-----------------------|------|
| `try_fill_missing` | 执行前最后一轮槽位校验 |
| `enter_slot_collection` | 产生 ASK_USER 回合与 pending 写入 |
| DEPENDENT 首步 SEARCH vs CALL_TOOL | 运行时计划 |
| `route_after_*` 条件边 | LangGraph 编排 |

---

## 8. 快速决策表（改功能时用）

| 我要改… | 先看 | 通常改 |
|---------|------|--------|
| 「这句话算请假还是查制度」 | `type_rules` / `rules_config` | Intent |
| 「帮我请 3 天」缺 start_date | `leave_params` | Intent |
| 「我想请假」先澄清 | `clarify_decision` + `plan_from_intent` | Planner |
| 「顺便提交报销」走 HYBRID | `route_map.map_intent_to_route` | Intent 映射 |
| 补姓名后仍 ASK_USER | `plan_from_intent` + `write_action_flow` | Planner + DM |
| 误触发写工具 | `guardrails/tool_guard` | Guard（Planner 调用） |
| 检索前是否 rewrite | `nodes/rewrite_query.py` | RAG 子步（LangGraph 节点） |

---

## 9. 与 legacy 的区别

| 项 | `archive/legacy/planner_service.py` | 现网 |
|----|-------------------------------------|------|
| 入口 | `analyze_and_route()` | `classify_intent()` + `plan_from_intent()` |
| 路由 | 单函数内混合 | `route_map` + `route_from_intent`（无 action） |
| Action | 混在路由函数 | **仅** `plan_from_intent` |
| Rewrite | 可能在 planner 路径 | `rewrite_query` 节点 + `retrieve_docs_core` |
| Guard | 散落 | `services/guardrails/` 三入口 |

**勿用 legacy 函数名讨论现网边界**；以本文 §3 清单为准。

---

## 10. 变更记录

| 日期 | 说明 |
|------|------|
| 2026-05-31 | ind-11 初稿：Intent vs Planner 目标契约 + 现网对照 + 三期演进 |
| 2026-05-31 | ⑤ 评估单路径：`run_pipeline` 仅 `plan_route_and_action`；② 续跑 Plan = `replan.py` |
| 2026-06-04 | 移除黄金集相关引用（golden set 已废弃，纯规则系统无需维护） |
| 2026-06-08 | P1-2 重构：移除 slot_filling 空节点，槽位补全统一在 planner_node → plan_route_and_action 唯一执行 |
