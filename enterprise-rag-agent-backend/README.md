# 基于LangGraph的企业级Agent助手 — Backend

现网入口：**`app_langgraph.py`**（LangGraph Agent，端口 **9000**）。

> 旧版 `app.py` / `services/planner_service.py` 已移除或归档，见 [archive/legacy](./archive/legacy/README.md)。

## 架构（与代码一致）

```
POST /ask (SSE)
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│ LangGraph (services/langgraph_agent/)                        │
│                                                              │
│  intent_classifier ──→ planner ──┬─→ ask_user ──→ END       │
│       (services/intent)          ├─→ call_tool ─┬→ search   │
│                                  └─→ search ────┤→ executor │
│                                                 └→ handle_error → END
└─────────────────────────────────────────────────────────────┘
    │
    ├── HR 工具: tools/sqlite_tool.py, approval_tool.py  (data/hr.db)
    ├── RAG: rag/ + vector_db/ + 外部 BGE/Rerank/Rewrite (可选)
    └── 会话: Redis/memory 对话历史 + pending_intent（见 session_history.py）
         LangGraph checkpoint: 单次 /ask 图状态（thread_id = session_id）
```

**Planner 节点**（`nodes.planner_node`）根据意图与 `missing_fields` 决定 `ASK_USER` / `CALL_TOOL` / `SEARCH`，**不是**独立 Router 服务。

## 环境要求

- Python 3.10+
- Windows / Linux 均可
- **必选（最小跑通）**：无 — 使用 `MEMORY_BACKEND=memory` 即可启动 API + 跑意图单测
- **完整问答**：Executor(8000)、BGE(8002)、Reranker(8003)、Query Rewrite(8004) 等，见 [doc/技术文档.txt](./doc/技术文档.txt)
- **可选**：Redis（跨请求会话历史；连不上会自动降级内存）

## 1. 安装

```powershell
cd enterprise-rag-agent-backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

复制环境变量示例（推荐本地先用内存会话，避免 Redis 依赖）：

```powershell
copy .env.example .env
# 编辑 .env，至少设置 MEMORY_BACKEND=memory
```

或在当前 PowerShell 会话：

```powershell
$env:MEMORY_BACKEND = "memory"
```

## 2. 初始化数据

启动 API 时会自动执行 `tools/db_init.py` 初始化 `data/hr.db`。

手工测试写操作后若年假/请假数据被改乱，可恢复示例基线：

```powershell
python -m tools.db_init --reset
# 或
python scripts/ops/reset_hr_sample.py
```

构建知识库向量（需能访问 Embedding 服务或本地模型，首次较慢）：

```powershell
.\.venv\Scripts\python.exe ingest.py
```

**制度文档**放在 `data/documents/enterprise/`（仅此目录入库）。本地笔记、安装教程等放 `data/documents/_dev/`，不会进入向量库。详见 [data/documents/README.md](./data/documents/README.md)。

## 3. 启动后端

```powershell
.\.venv\Scripts\python.exe -m uvicorn app_langgraph:app --host 0.0.0.0 --port 9000
```

或：

```powershell
.\.venv\Scripts\python.exe app_langgraph.py
```

健康检查：

```powershell
curl http://127.0.0.1:9000/health
```

## 4. 启动前端（可选）

```powershell
cd ..\enterprise-rag-agent-web
npm install
npm run dev
```

浏览器打开 `http://127.0.0.1:5000`。Vite 将 `/api` 代理到 `http://127.0.0.1:9000`（见 `vite.config.js`）。

## 5. 验证（无需 LLM）

```powershell
cd enterprise-rag-agent-backend
.\.venv\Scripts\python.exe test_intent.py
.\.venv\Scripts\python.exe test_p2_ambiguous.py
.\.venv\Scripts\python.exe test_graph_edges.py
.\.venv\Scripts\python.exe -c "from test_session_history import *; test_merge_history_replace(); test_persist_and_load(); print('session_history ok')"
```

## API 摘要

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/ask` | SSE 流式问答，`{"query","session_id"}` |
| GET | `/health` | 健康检查 |
| GET | `/state/{session_id}` | 图状态 + `dialogue_history` |
| DELETE | `/state/{session_id}` | 清除 checkpoint、Redis 历史、pending |

## 环境变量

见 [.env.example](./.env.example)。常用：

| 变量 | 说明 | 本地推荐 |
|------|------|----------|
| `MEMORY_BACKEND` | `memory` \| `redis` | `memory` |
| `REDIS_URL` | Redis 连接 | 使用 redis 时配置 |
| `EXECUTOR_URL` | 答案生成 OpenAI 兼容 API | `http://127.0.0.1:8000/v1` |

模型地址默认值在 `config.py`。

## 目录说明

完整分层与数据流见 **[doc/ARCHITECTURE.md](./doc/ARCHITECTURE.md)**（改代码前建议先读）。

```
enterprise-rag-agent-backend/
├── app_langgraph.py          # FastAPI 入口（现网）
├── config.py / constants.py
├── ingest.py                 # 向量库全量构建
├── ingest_incremental.py     # 增量入库
├── evaluate_intent.py        # 黄金集评估 CLI
├── calibrate_embedding.py    # Embedding 阈值校准
├── services/
│   ├── intent/               # 意图分类（规则 + 置信度 + 多轮 pending）
│   ├── langgraph_agent/      # LangGraph 图、节点、边、SSE 封装
│   ├── dialogue_manager.py   # pending 状态机
│   ├── session_history.py    # 跨请求对话历史
│   ├── memory_service.py     # Redis/memory + pending_intent
│   ├── rag_service.py        # RAG 检索编排
│   ├── tool_service.py       # 工具结果格式化（LangGraph）
│   ├── executor_service.py   # 答案生成
├── tools/                    # HR SQLite 工具（读写）
├── rag/                      # 向量库、检索、Rerank、关键词降级
├── data/                     # hr.db、documents/enterprise/（入库）、vector_db
├── doc/                      # 架构与设计文档（含 ARCHITECTURE.md）
├── scripts/                  # 黄金集构建、VCR、运维脚本 (scripts/ops/)
├── tests/                    # pytest（非工程运行时逻辑）
└── archive/legacy/           # 已归档：planner_service、planner_rules、rag_graph
    archive/scripts/          # 一次性迁移脚本（如 split_nodes.py）
```

## 更多文档

- **[doc/ARCHITECTURE.md](./doc/ARCHITECTURE.md)** — **代码分层、/ask 数据流、目录职责、扩展 checklist**
- [doc/技术文档.txt](./doc/技术文档.txt) — 模型服务端口与运维命令
- [doc/Enterprise-RAG-Agent项目解析报告.txt](./doc/Enterprise-RAG-Agent项目解析报告.txt) — 业务与模块说明（第二节已对齐 LangGraph）
- [doc/intent_golden_schema.md](./doc/intent_golden_schema.md) — ~~意图黄金集字段设计~~（已废弃）
- ~~[data/intent_golden.yaml](./data/intent_golden.yaml)~~ — ~~意图黄金集~~（已废弃）
- ~~[data/intent_golden.schema.yaml](./data/intent_golden.schema.yaml)~~ — ~~字段模板~~（已废弃）
- ~~重建/校验：`python scripts/build_intent_golden.py --write --validate`~~（已废弃）
- ~~评估准确率：`python evaluate_intent.py --tiers smoke,core --offline --fail-fast`~~（已废弃）
- Embedding 阈值校准（ind-8，需 BGE 8002）：`python calibrate_embedding.py --tiers core --write` → 见 [doc/embedding_calibration.md](./doc/embedding_calibration.md)
- 结构化意图日志（ind-9）：每条 `/ask` 输出 `INTENT_TRACE` JSON + SSE `metadata.intent` → 见 [doc/intent_trace.md](./doc/intent_trace.md)

### CI 门禁

修改 `services/intent/` 后应跑：`pytest tests/ -q`

工作流：`.github/workflows/`
- [doc/测试用例.txt](./doc/测试用例.txt) — 手工测试用例
