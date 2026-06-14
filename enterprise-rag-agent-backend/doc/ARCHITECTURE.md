# 代码架构说明

本文档描述 **enterprise-rag-agent-backend** 的分层、数据流与目录职责。改功能前先对照此文档定位模块，避免在 `tests/` 或 legacy 兼容层里找「主逻辑」。

---

## 1. 分层总览

```
┌─────────────────────────────────────────────────────────────────┐
│  接入层    app_langgraph.py          FastAPI / SSE / 健康检查    │
├─────────────────────────────────────────────────────────────────┤
│  编排层    services/langgraph_agent/  LangGraph 图 + 节点 + 边   │
├──────────┬──────────────────────┬───────────────────────────────┤
│  意图层  │  services/intent/    │  规则 / 置信度 / 多轮 pending │
│  对话层  │  dialogue_manager    │  COLLECT_SLOTS / CLARIFY      │
│  检索层  │  rag/ + rag_service  │  向量检索 + 关键词降级        │
│  工具层  │  tools/ + tool_service│ HR 读写（请假/报销/查询）     │
│  生成层  │  executor_service    │  调用 Executor LLM 组织答案   │
├──────────┴──────────────────────┴───────────────────────────────┤
│  状态层    session_history + memory_service + checkpointer       │
├─────────────────────────────────────────────────────────────────┤
│  数据层    data/hr.db  data/documents/  vector_db/               │
└─────────────────────────────────────────────────────────────────┘
```

**不是工程主逻辑的部分**：`tests/`（验证用）、`scripts/`（运维/构建）、`archive/legacy/`（已废弃）；CLI 实现在 `scripts/cli/`，根目录同名文件为兼容 shim。

---

## 2. 一次 /ask 的完整路径

| 步骤 | 模块 | 关键文件 |
|------|------|----------|
| 1. HTTP | 接入 | `app_langgraph.py` → `guardrails.validate_query`（`query_guard` 兼容 shim） |
| 2. 流式封装 | 编排 | `langgraph_agent/app.py` → `LangGraphApp.stream` |
| 3. 载入历史 | 状态 | `session_history.load_prior_history` |
| 4. 意图分类 | 意图 | `nodes/intent_classifier.py` → `classify_intent` |
| 4a. 多轮续接 | 对话 | `dialogue_manager` / `pending_fsm` |
| 4b. 槽位阶段 | 编排 | `nodes/slot_filling.py` → 透传（S3 补槽在 Planner） |
| 4c. 规划 | 编排 | `nodes/planner.py` → `plan_route_and_action`（路由 + action） |
| 4d. 工具闸门 | Guard | `guardrails/tool_guard.py`（Planner 路由内） |
| 4e. 执行续跑 | 编排 | `planning/replan.py`（search / DAG 续跑 action） |
| 6a. 工具 | 工具 | `nodes/call_tool.py`（分发）→ `call_tool_*` / `execute_tool` |
| 6b. 改写 | RAG | `nodes/rewrite_query.py`（trace: `rag_rewrite`） |
| 6c. 检索 | RAG | `nodes/search.py` → `rag_service.retrieve_docs_core`（trace: `rag_retrieve`） |
| 7. 生成 | 生成 | `nodes/executor.py` → `executor_service` |
| 8. 落盘 | 状态 | `session_history.persist_turn`、checkpoint |
| 8a. 运行时阶段 | 编排 | `AgentState.conversation_phase`（见 [evolution_roadmap.md](./evolution_roadmap.md)） |
| 9. SSE | 接入 | metadata / content / end |

**LangGraph 图结构**（`graph.py`）：

```
intent_classifier → slot_filling → planner ─┬─ ask_user → END
                                          ├─ call_tool ─┬─ rewrite_query → search ─┬─ executor → END
                                          │             │                          └─ handle_error
                                          └─ rewrite_query → search ──────────────┘
```
```

---

## 3. 目录职责（工程代码）

### 3.1 `services/intent/` — 意图与路由规则

| 模块 | 职责 |
|------|------|
| `classify_core.py` | **规则核心** `determine_type` / `classify_single` / `classify_multi` |
| `route_map.py` | **纯映射** `map_intent_to_route`（IntentResult → route_intent） |
| `classifier.py` | **入口** `classify_intent`：DM 前置 + 拆分编排 |
| `classifier_pending.py` | 多轮 pending 续接（`resolve_pending_*`） |
| `rules_config/` | 意图规则单源（按域拆分，见下表） |
| `rules_config/intent_rules.py` | **规则单源**：RAG/工具短语、澄清话术、报销/请假边界 |
| `leave_params.py` / `reimburse_params.py` | 写操作槽位解析 |
| `tool_route_guard.py` | 写工具执行闸门（与 call_tool 共用 `check_tool_execution_allowed`） |
| `dependency.py` / `dag.py` | 复合句 DAG（如 RAG→报销、余额→请假） |
| `confidence_routing.py` | 低置信 / Embedding / LLM 仲裁 |
| `embedding_fallback.py` | 中置信 Embedding 原型（`embedding_prototypes.yaml`）；**非** RAG 文档向量 |

> 改「用户说什么会进哪个意图」→ 先看 `rules_config/` 与 `classifier.py`，不要改 `tests/`。

### 3.2 `services/langgraph_agent/` — 运行时编排

| 模块 | 职责 |
|------|------|
| `graph.py` / `edges.py` | 图定义与条件边 |
| `state.py` | `AgentState`、`Action` |
| `app.py` | SSE 事件、与 FastAPI 对接 |
| `nodes/*` | 各节点实现（薄层：调 services/tools/rag） |
| `nodes/call_tool.py` | 工具节点入口（P0-4 按执行模式分发） |
| `nodes/call_tool_guard.py` | 闸门、`CallToolContext` |
| `nodes/call_tool_multi.py` | HYBRID / parallel（MULTI_TOOL） |
| `nodes/call_tool_dag.py` | 单工具、DEPENDENT_TASKS、缺参补槽 |
| `checkpointer.py` | 单次请求图状态（thread_id = session_id） |

> 节点内**不要**重复写意图规则；意图结果从 `intent_classifier` 传入 state。

### 3.3 `services/` 其它

| 文件 | 职责 |
|------|------|
| `dialogue_manager.py` | pending 状态机、`dm_enter` / `dm_clear` |
| `session_history.py` | 跨轮 user/assistant 历史 |
| `memory_service.py` | Redis 或内存 backend |
| `rag_service.py` | Query Rewrite + 检索编排 |
| `guardrails/` | 入站 / 工具 / 出站 Guard；出站热路径 `finalize_output`（Phase 4） |
| `planning/` | `plan_route_and_action`（首轮 Plan）、`replan.py`（续跑 Plan） |
| `rag_query_expand.py` | 检索词主题扩展 |
| `tool_service.py` | 工具结果格式化（`compose_tool_answer`、`generate_fallback_summary`） |
| `executor_service.py` | 最终答案流式生成 |
| `slot_schema.py` | 姓名槽、缺参字段规范 |

路由规则单源：`services/intent/rules_config/`（勿再使用已删除的 `services/planner_rules.py`）。

| `rules_config/` 子模块 | 职责 |
|------------------------|------|
| `rag_phrases.py` | 强/弱 RAG Phrase、`KNOWLEDGE_OBJECTS` |
| `tool_phrases.py` | 强 Tool、工具关键词、`PERSONAL_LEAVE_REGEX` |
| `write_action_rules.py` | 请假/报销提交语境、模糊/无域提交 |
| `clarifications.py` | `CLARIFICATION_*`、`get_clarification_message` |
| `split_rules.py` | `should_skip_split`、流程咨询判定 |
| `routing_signals.py` | `needs_search` / `needs_tool_call` |
| `intent_rules.py` | 薄 re-export（兼容旧 import） |
| `routing.py` | `routing_signals` 再导出 |

### 3.4 `tools/` — 可执行业务能力

| 文件 | 职责 |
|------|------|
| `sqlite_tool.py` | 考勤、薪资、员工信息 |
| `approval_tool.py` | 请假提交、报销提交、审批状态 |
| `tool_router.py` | `execute_tool` 分发 |
| `tool_schema.py` | JSON Schema（Planner / 校验） |
| `db_init.py` | `data/hr.db` 初始化 |

### 3.5 `rag/` — 检索基础设施

| 文件 | 职责 |
|------|------|
| `vector_store.py` | Chroma + 远程 BGE Embedding |
| `retriever.py` | 向量检索 + Rerank；失败时 `keyword_fallback` |
| `keyword_fallback.py` | Embedding 不可用时的关键词降级 |
| `reranker.py` | 远程 Rerank；失败时用粗排 |
| `document_loader.py` | 文档切块（ingest 用）；仅扫描 `Config.INGEST_DOCUMENT_DIR`（`enterprise/`） |

（`rag/graph.py` 已删除；历史实现见 `archive/legacy/rag_graph.py`。）

### 3.6 根目录 CLI（非 API 运行时）

| 文件 | 用途 |
|------|------|
| `ingest.py` / `ingest_incremental.py` | 构建向量库 |
| `evaluate_intent.py` | 黄金集评估 |
| `calibrate_embedding.py` | Embedding 阈值校准 |
| `config.py` / `constants.py` | 环境 URL、超时、检索 K |

运维脚本见 `scripts/ops/`（Rerank/向量库检查等）。

---

## 4. 状态存储（易混点）

| 存储 | 位置 | 存什么 | 生命周期 |
|------|------|--------|----------|
| 对话历史 | `memory_service` (Redis/memory) | user/assistant 消息列表 | 跨多轮 /ask |
| pending | 同上 `pending_intent` | 补槽 intent、params、missing | 澄清/补姓名期间 |
| checkpoint | LangGraph checkpointer | 图节点中间 state | 单次 /ask 或 thread |
| HR 数据 | `data/hr.db` | 员工、考勤、请假/报销单 | 持久 |
| 制度语料 | `data/documents/enterprise/` | RAG 入库白名单（P4-17） | 文件 + 向量库 |
| 本地杂项 | `data/documents/_dev/` | **不入库** | 仅本地参考 |

---

## 5. 写操作多轮（请假 / 报销）统一模型

**单源模块**：`services/write_action_flow.py`（P0-2）

| API | 职责 |
|-----|------|
| `preserve_anchor` / `recover_anchor` / `attach_anchor` | `_anchor_query` 锚点句管理 |
| `compute_missing_fields` / `merge_slot_from_reply` / `is_ready` | 槽位计算与合并 |
| `clarification_question` | 缺槽追问话术 |
| `enter_slot_collection` | `preserve_anchor` + `dm_enter` + 追问（planner / search / call_tool 共用） |
| `enter_leave_clarify` | 「我想请假」澄清 pending |
| `build_guard_route` / `should_bypass_write_guard` | 闸门路由快照 |

请假与报销共用同一套模式，避免各改各的：

```
首轮（明确或澄清后）→ enter_slot_collection / enter_leave_clarify
  ├─ intent: submit_leave_approval | submit_reimbursement
  ├─ params: 已收集槽位 + _anchor_query（首轮原句，禁止被补槽短句覆盖）
  └─ missing_fields: 仍缺字段

续轮 → dm_pre_classify → classifier_pending.resolve_pending_* → attach_anchor
  → check_tool_execution_allowed（槽位未齐 / 已齐 均放行）
  → planner → call_tool
```

闸门唯一入口：`tool_route_guard.check_tool_execution_allowed`（锚点/续接/ready 判定委托 `write_action_flow`）。

---

## 6. 测试与质量

| 路径 | 性质 |
|------|------|
| `tests/test_*.py` | pytest 自动化（默认收集） |
| `tests/manual/` | 手工脚本，不自动跑 |
| `tests/integration/` | 需 live 9000 / 模型服务 |
| `data/intent_golden.yaml` | ~~意图黄金集~~（已废弃） |

改 `services/intent/` 后应跑：`pytest -q`

---

## 7. 已知命名易混点

| 名称 | 实际含义 |
|------|----------|
| `planner_node` | LangGraph **路由节点**（ASK_USER / CALL_TOOL / SEARCH），不是 HTTP Planner |
| `Config.PLANNER_URL` / `Config.INTENT_LLM_URL` | 同一端点：意图 **LLM 仲裁**（`llm_arbitration.py`） |
| `AgentState.intent` | 工具名字符串（`submit_leave_approval` 等），见 `llm_schema.VALID_TOOLS` |
| `state.Intent` 枚举 | **已废弃**，仅保留类型占位，勿在新代码中使用 |

---

## 8. 模块边界说明（P3，大改暂缓）

| 模块 | 职责 | 说明 |
|------|------|------|
| `dependency.py` | 子句依赖分析（`analyze_dependencies`） | 与 `dag.py` 配套；复合句入口在 `classifier.classify_multi` |
| `dag.py` | DAG 构建与拓扑执行计划 | 不合并为一包，避免牵动 import 面 |
| `variable_binding.py` | DAG 变量（如年假余额 → 请假天数） | 仅 `call_tool_dag` / 依赖任务消费 |
| `embedding_fallback.py` | 意图层 Embedding 原型匹配 | 与 `rag/vector_store` 文档向量 **不同服务、不同用途** |
| `vague_query.py` | 极短句 / 续问放行 | 路由信号委托 `rules_config`；姓名提示见 `name_reply_hints` |
| `leave_params` / `reimburse_params` / `slot_schema` | 槽位与姓名规范 | 写操作多轮锚点见 `write_action_flow` |

---

## 9. 扩展新业务能力 checklist

1. **只读查询**：`tools/` + `tool_schema.py` + `rules_config/` + `VALID_TOOLS`
2. **写操作（提交类）**：同上 + `*_params.py` + `write_action_flow` + `tool_route_guard` + 黄金集
3. **制度问答**：`data/documents/enterprise/` → `ingest.py` / `ingest_incremental.py` → `rag_service`
4. **复合句 DAG**：`dependency.py` + `classifier.classify_multi`

---

## 10. 相关文档

- [dialogue_state_machine.md](./dialogue_state_machine.md) — pending / DM 状态详解
- [intent_planner_boundary.md](./intent_planner_boundary.md) — Intent 与 Planner 职责边界（ind-11）
- [intent_golden_schema.md](./intent_golden_schema.md) — ~~黄金集字段~~（已废弃）
- [intent_trace.md](./intent_trace.md) — 结构化日志
- [embedding_calibration.md](./embedding_calibration.md) — 阈值校准
- [../README.md](../README.md) — 安装、启动、CI
