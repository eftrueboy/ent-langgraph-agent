# 遗留 Planner 模块（已归档）

LangGraph 主链路已替代旧版 FastAPI + `planner_service` 架构，以下文件**不再被生产代码引用**：

| 文件 | 说明 |
|------|------|
| `planner_service.py` | 旧决策中枢，依赖已删除的 `services.intent_classifier` |
| `planner_guardrail.py` | 旧 LLM Planner 输出护栏，仅被 `planner_service` 使用 |
| `planner_rules.py` | 旧 Planner 路由规则（P1-5 自 `services/planner_rules.py` 迁入） |
| `rag_graph.py` | 旧 RAG 图：Planner → Query Rewrite → Chroma 检索（无工具/意图层） |

**现网等价能力**

- 意图：`services/intent/`（`classify_intent` 等）
- 多轮 pending：`services/intent/classifier_pending.py`
- 写操作多轮：`services/write_action_flow.py`
- 规划：`services/langgraph_agent/nodes/` → `planner_node`
- RAG 图：`services/langgraph_agent/graph.py`（意图 → 工具/检索 → Executor）
- 路由规则（活跃单源）：`services/intent/rules_config/`

请勿在新代码中 `import` 本目录模块。
