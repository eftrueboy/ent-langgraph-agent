# 基于LangGraph的企业级Agent助手

企业级 Agent 助手：基于 LangGraph 状态机，融合意图理解、RAG 知识库、HR 业务工具调用、规则 + Embedding + LLM 兜底的多层决策体系。

| 目录 | 说明 |
|------|------|
| [enterprise-rag-agent-backend](./enterprise-rag-agent-backend/README.md) | **后端**：FastAPI + LangGraph，`POST /ask` |
| [enterprise-rag-agent-web](./enterprise-rag-agent-web/) | **前端**：React + Vite，开发端口 5000 |
| [enterprise-rag-agent-backend/archive/legacy](./enterprise-rag-agent-backend/archive/legacy/README.md) | 已归档的旧 `planner_service` |

## 快速开始（新人）

请直接阅读后端 README，按步骤可在本机跑通健康检查与意图测试：

**[enterprise-rag-agent-backend/README.md](./enterprise-rag-agent-backend/README.md)**

最小命令：

```powershell
cd enterprise-rag-agent-backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:MEMORY_BACKEND = "memory"
python -m uvicorn app_langgraph:app --host 0.0.0.0 --port 9000
```

另开终端：

```powershell
cd enterprise-rag-agent-backend
.\.venv\Scripts\python.exe test_intent.py
```

完整对话（含 RAG/LLM）需按 README 配置 Executor 等模型服务并构建向量库。

**改意图规则后**请跑门禁：`cd enterprise-rag-agent-backend && pytest -m gate -x`
