# 对话状态机设计（ind-5）

本文定义企业 Agent 助手 **跨轮对话**的状态模型，并与现网 `pending_intent`、DM 模块对照。

> **实现**：`services/dialogue_manager.py`（ind-6 已落地）。架构总览见 [ARCHITECTURE.md](./ARCHITECTURE.md) §5。

相关代码：

- 存储：`services/memory_service.py` / `memory_backends.py`
- **阶段 A**：`services/intent/dialogue_context.resolve_before_classify`（pending / 姓名 / 制度续问 / vague）
- **阶段 A 预处理**：`services/intent/dialogue_preprocess.py`（ind-9，原 `vague_query` 实现；`vague_query.py` 仅 re-export）
- **Pending FSM**：`services/intent/pending_fsm.advance_pending`（ind-8，多轮 pending 唯一入口）
- **阶段 B 类型规则**：`services/intent/type_rules.py`（ind-10，`match_type_rules` 表驱动 `determine_type`）
- **相对日期锚点**：`services/intent/reference_date.py`（黄金集 `meta.updated`，避免「下周一」跨日 flaky）
- **阶段 B**：`services/intent/classifier.classify_intent` 对 `effective_query` 做 split + `determine_type`
- 专名判定单源：`services/intent/person_name.py`
- DM 薄封装：`dialogue_manager.dm_pre_classify` → 阶段 A
- 写入 pending：`write_action_flow.enter_slot_collection`、`planner_node`、`intent_classifier_node`、`call_tool_dag`

---

## 1. 设计目标

| 目标 | 说明 |
|------|------|
| 单一语义 | 跨 HTTP `/ask` 的「对话阶段」有明确状态名，便于日志与测试 |
| 与图解耦 | LangGraph 单次请求内节点流转（EXECUTE）与跨请求 DM 分离 |
| 兼容现网 | 第一阶段可映射到现有 `pending_intent` 结构，减少迁移成本 |
| 可扩展 | 预留 `CONFIRM`、非请假工具的统一 COLLECT_SLOTS |

---

## 2. 状态一览

### 2.1 跨请求 DM 状态（Redis / memory）

| 状态 | 含义 | 用户侧表现 |
|------|------|------------|
| **IDLE** | 无未完成对话任务 | 每轮独立意图分类 |
| **CLARIFY_LEAVE** | 模糊请假，需区分「查制度」vs「提交申请」 | 「我想请假」→ 澄清话术 |
| **CLARIFY_GENERIC** | 其它低置信/模糊句 | 「帮我查一下」→ 通用澄清 |
| **COLLECT_SLOTS** | 已锁定工具意图，缺参补全 | 「请问您是谁？」→ 用户补姓名 |
| **CONFIRM** | （规划）提交前确认 | 「确认为王五请 3 天年假？」→ 是/否 |

### 2.2 单次 `/ask` 内执行态（LangGraph，非 DM）

| 状态 | 含义 |
|------|------|
| **EXECUTE** | 图内 planner → call_tool / search / executor |
| **ASK_TURN** | `ask_user` 节点结束本轮 SSE，等待下一 `/ask` |

单次请求结束后 DM 状态保持（除非工具成功并应清除 pending，见 §5 差距）。

---

## 3. 状态图（跨请求 + 与 LangGraph 交界）

```mermaid
stateDiagram-v2
    [*] --> IDLE

    IDLE --> CLARIFY_LEAVE: 模糊请假\n(我想请假)
    IDLE --> CLARIFY_GENERIC: vague_query /\nLOW_CONFIDENCE
    IDLE --> COLLECT_SLOTS: 工具意图缺参\n(planner/call_tool)
    IDLE --> EXECUTE: 意图完整\n(同轮图内执行)

    CLARIFY_LEAVE --> COLLECT_SLOTS: 用户补充\n(帮我请3天年假)
    CLARIFY_LEAVE --> EXECUTE: 用户改问制度\n(需要什么流程) → SEARCH
    CLARIFY_GENERIC --> EXECUTE: 用户补充明确意图
    CLARIFY_GENERIC --> IDLE: 超时 TTL / DELETE /state

    COLLECT_SLOTS --> COLLECT_SLOTS: 仍缺参\n(继续 ASK_USER)
    COLLECT_SLOTS --> EXECUTE: 槽位齐\n→ call_tool 成功
    COLLECT_SLOTS --> IDLE: 超时 / 会话清除\n(应 clear pending)
    COLLECT_SLOTS --> CONFIRM: （规划）槽位齐待确认

    CONFIRM --> EXECUTE: 用户确认
    CONFIRM --> COLLECT_SLOTS: 用户修改参数
    CONFIRM --> IDLE: 取消

    EXECUTE --> IDLE: 工具成功且应清 pending\n(目标行为)
    EXECUTE --> COLLECT_SLOTS: 工具报错缺参\n(call_tool 写 pending)
    EXECUTE --> ASK_TURN: ask_user 结束 SSE
    ASK_TURN --> IDLE: 仅 history 追加\n(DM 不变)

    note right of COLLECT_SLOTS
        现网载体: pending_intent
        {intent, params, missing_fields, ttl}
    end note

    note right of CLARIFY_LEAVE
        现网: pending intent=
        submit_leave_approval
        params._anchor_query
    end note
```

### 3.1 典型多轮请假（现网已支持）

```text
T1  IDLE ──「我想请假」──► CLARIFY_LEAVE (set_pending + ASK_USER) ──► ASK_TURN
T2  CLARIFY_LEAVE ──「帮我请3天年假…」──► COLLECT_SLOTS (缺 employee_name) ──► ASK_TURN
T3  COLLECT_SLOTS ──「王五」──► EXECUTE (submit_leave) ──► IDLE (应 clear，见 §5)
```

### 3.2 无 pending 的 history 兜底（现网）

```text
T3' COLLECT_SLOTS 丢失/过期时:
    history 含「请问您是谁」+ 用户「王五」
    → resolve_contextual_name_reply（不读 Redis）
    → EXECUTE
```

---

## 4. 与现网 `pending_intent` 对照表

### 4.1 存储结构

| 字段 | 类型 | 说明 |
|------|------|------|
| `intent` | string | 锁定工具名，如 `submit_leave_approval`、`query_salary` |
| `params` | object | 已填槽；澄清场景含 `_anchor_query` |
| `missing_fields` | string[] | 仍缺字段；`name` / `employee_name` 混用 |
| `created_at` | float | 内存后端 |
| `ttl_seconds` | int | 默认 300；澄清 600 |

Redis key：`{prefix}{session_id}:pending`（与 history 分离）。

### 4.2 DM 状态 ↔ pending ↔ 代码入口

| DM 状态 | pending 是否存在 | intent 典型值 | missing / params 特征 | set 位置 | get 消费位置 |
|---------|------------------|---------------|------------------------|----------|--------------|
| **IDLE** | 否 | — | — | — | `classify_intent` 正常路径 |
| **CLARIFY_LEAVE** | 是 | `submit_leave_approval` | `params._anchor_query`=原句；missing=`leave_type,start_date,days` | `intent_classifier_node`（`rules:clarify` + `CLARIFICATION_LEAVE`） | `classifier_pending.resolve_pending_leave_submit`（合并 anchor+本轮） |
| **CLARIFY_GENERIC** | 否* | — | 仅 ASK_USER，**多数未写 pending** | `confidence_routing` → ASK_USER | 下轮重新 `classify_intent` |
| **COLLECT_SLOTS**（planner） | 是 | 任意 `TOOL_SCHEMAS` | `try_fill_missing` 后仍缺的字段 | `planner_node`（missing_fields） | `classifier_pending.resolve_pending_intent` / 正常分类+planner |
| **COLLECT_SLOTS**（缺姓名） | 是 | `submit_leave_approval` 等 | missing 含 `employee_name`/`name` | 同上；或首轮 `submit_leave_missing_fields` | `classifier_pending.resolve_pending_intent` / `resolve_pending_leave_submit` |
| **COLLECT_SLOTS**（工具校验失败） | 是 | 当前 tool | 从错误信息解析 missing | `call_tool_dag`（缺参补槽） | 下一轮 `get_pending_intent` |
| **history 兜底** | 否 | — | 从 history 恢复 anchor + 姓名 | — | `classifier_pending.resolve_contextual_name_reply`（在 pending 之前） |

\*「我想请假」走 CLARIFY_LEAVE 会写 pending；「帮我查一下」等 CLARIFY_GENERIC **当前不写 pending**。

### 4.3 阶段 A 优先级（ind-7 + ind-8）

```text
dialogue_context.resolve_before_classify
  1. pending_fsm.advance_pending(pending)     ← Pending FSM 唯一入口
  2. pending_fsm.resume_from_history_name   ← G5 history 合成 pending 再走 FSM
  3. 制度续问 → effective_query 合并
  4. is_vague_query → LOW_CONFIDENCE
  5. 默认 → 阶段 B classify_intent
```

**Pending FSM 调度表**（`pending_fsm._DISPATCH`，顺序不可打乱）：

| 顺序 | 条件 | Handler |
|------|------|---------|
| 1 | `CLARIFY_GENERIC` | 合并 anchor → 重跑规则分类 |
| 2 | `submit_leave_approval` | 请假：补姓名 / anchor 合并 |
| 3 | `submit_reimbursement` | 报销：补姓名+DAG / 补费用 |
| 4 | 其它 COLLECT_SLOTS | 通用补姓名 |

### 4.5 结构化路由元数据（ind-9 / ind-10）

**ind-9 — 模糊/续问与阶段 A 解耦**

| 模块 | 职责 |
|------|------|
| `dialogue_preprocess.py` | `is_vague_query`、`is_contextual_follow_up`、`merge_person_anchor_with_followup` 等 |
| `dialogue_context.py` | 调用 preprocess，写入 `IntentResult.dialogue_resolved_by` |
| `vague_query.py` | 兼容 re-export，外部 import 路径不变 |

**ind-10 — 类型规则表 + 置信度路由结构化字段**

| 字段 | 含义 |
|------|------|
| `dialogue_resolved_by` | `pending` / `name_reply` / `contextual_rag` / `vague` / `none` |
| `route_source` | `pending_fsm` / `dialogue_context` / `rules` |
| `route_transition` | Pending FSM 转移名或 `contextual_rag` |
| `matched_type_rule` | `type_rules.TYPE_RULES` 命中规则名 |

`confidence_routing.apply_confidence_routing` 优先读上述字段；`reasoning` 子串匹配仅作过渡 fallback。

**相对日期**：含「下周一」「明天」的槽位断言以 pytest session fixture 注入的固定日期（2026-05-25）为「今天」；`reference_date` 模块统一提供该锚点。

### 4.4 LangGraph 与 DM 分工

| 层次 | 存储 | 生命周期 | 内容 |
|------|------|----------|------|
| **DM** | Redis `history` + `pending` | 跨 `/ask` | 用户/助手轮次、未完成意图 |
| **Checkpoint** | SQLite/Redis | 同 session thread | 图变量；每轮入口 history 由 Redis 整段替换 |
| **AgentState** | 单次图 | 单次 `/ask` | intent/params/missing/action；`pending_*` 字段仅部分节点回写，**不持久化到 Redis** |

---

## 5. 现网差距（ind-6 输入）

| # | 差距 | 影响 | 建议 |
|---|------|------|------|
| G1 | **工具成功后未 `clear_pending_intent`** | 提交成功后 pending 仍残留，依赖 TTL | EXECUTE 成功路径统一 clear（Phase 2 ✅） |
| G2 | **CLARIFY_GENERIC 无 pending** | 用户只回半句时无 anchor | `enter_clarify_generic` + `resolve_pending_clarify_generic`（✅） |
| G3 | **状态名隐式** | 仅 `{intent, missing}`，无 `dm_state` 字段 | pending 增 `state: CLARIFY_LEAVE \| COLLECT_SLOTS`（✅ dm_enter） |
| G4 | **`name` / `employee_name` 双轨** | 黄金集与工具 schema 不一致 | ind-7 槽位归一（✅ slot_schema） |
| G5 | **contextual 与 pending 双路径** | 同一「补姓名」两种实现 | `synthesize_pending_from_name_reply` → `resolve_pending_intent`（✅） |
| G6 | **CONFIRM 未实现** | 提交无二次确认 | 规划态，可选 |

---

## 6. 目标 pending schema（ind-6 建议）

在现结构上演进，增加显式 DM 字段：

```yaml
# Redis: {prefix}{session_id}:pending
state: COLLECT_SLOTS          # CLARIFY_LEAVE | CLARIFY_GENERIC | COLLECT_SLOTS | CONFIRM
intent: submit_leave_approval
params:
  days: 3
  leave_type: 年假
  _anchor_query: "我想请假"      # 仅 CLARIFY_* 使用
missing_fields:
  - employee_name
slot_schema: submit_leave      # ind-7: 对齐 tool_schema
created_at: 1716643200
ttl_seconds: 600
version: 1
```

**状态迁移与 API（规划）**

| 函数 | 作用 |
|------|------|
| `dm_enter(state, intent, params, missing)` | 替代散落 `set_pending_intent` |
| `dm_continue(session_id, user_query, history)` | 统一 pending + contextual + vague |
| `dm_clear(session_id, reason)` | 成功/取消/超时 |
| `dm_get(session_id) -> DialogueState` | 替代裸 `get_pending_intent` |

---

## 7. 事件 ↔ 状态迁移表

| 事件 | 当前处理 | 目标 DM 迁移 |
|------|----------|--------------|
| 用户发话 | `POST /ask` | 若 IDLE/CLLECT/CLARIFY → 先 `dm_continue` |
| 规则判定模糊请假 | `rules:clarify` + set_pending | IDLE → CLARIFY_LEAVE |
| 规则判定 vague | `LOW_CONFIDENCE` ASK_USER | IDLE → CLARIFY_GENERIC（可选 pending） |
| planner 缺参 | set_pending + ASK_USER | → COLLECT_SLOTS |
| 用户补槽仍不足 | 再 ASK_USER | COLLECT_SLOTS 保持 |
| 用户补槽完成 | call_tool | COLLECT_SLOTS → EXECUTE → IDLE |
| 工具返回缺参 | call_tool set_pending | EXECUTE → COLLECT_SLOTS |
| 工具异常 | clear_pending | → IDLE |
| DELETE /state | clear history + pending | → IDLE |
| pending TTL 过期 | get 返回 None | → IDLE |

---

## 8. 测试与黄金集

| DM 场景 | 黄金集 ID 示例 | 断言要点 |
|---------|----------------|----------|
| CLARIFY_LEAVE | AMB-001 | `LOW_CONFIDENCE` + `rules:clarify` |
| CLARIFY → COLLECT | LEAVE-MT-CHAIN T2 | `submit_leave` + missing |
| COLLECT 补姓名 | LEAVE-MT-001 | `history` + `pending` 或 contextual |
| COLLECT planner | 工具缺 name | `missing_fields: [name]` |

扩展黄金集时可增 `expected.pending_state`（输入 fixture）与 `expected.pending_after`（Planner 写入后，✅ ind-5 已启用）。

---

## 9. 相关文档

| 文档 | 内容 |
|------|------|
| [intent_golden_schema.md](./intent_golden_schema.md) | ~~`pending` / `history` 标注~~（已废弃） |
| [session_history.py](../services/session_history.py) | history 与 checkpoint 分工 |
| ind-6（已完成） | 统一 DM 模块实现（`services/dialogue_manager.py`） |
| ind-7（已完成） | 槽位 schema 与 `name` 归一（`services/slot_schema.py`） |
| ind-8（已完成） | Pending FSM 唯一入口（`services/intent/pending_fsm.py`） |
| ind-9（已完成） | 模糊/续问迁入 `dialogue_preprocess`，结构化 `dialogue_resolved_by` |
| ind-10（已完成） | `type_rules` 表驱动 + `IntentResult` 路由元数据 + `reference_date` 锚点 |
