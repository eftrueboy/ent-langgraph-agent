# 运维 / 调试脚本

需在 **backend 根目录** 下运行（或保证 `config` / `rag` 在 PYTHONPATH）：

```powershell
cd enterprise-rag-agent-backend
.\.venv\Scripts\python.exe scripts/ops/check_vector_db.py
.\.venv\Scripts\python.exe scripts/ops/debug_rerank.py
.\.venv\Scripts\python.exe scripts/ops/check_rerank_format.py
```

| 脚本 | 用途 |
|------|------|
| `check_vector_db.py` | 查看 Chroma 文档数量与样例 |
| `debug_rerank.py` | 探测 Rerank 服务 (8003) |
| `check_rerank_format.py` | 检查 Rerank 返回 JSON 格式 |

非 API 运行时逻辑，不参与 pytest。
