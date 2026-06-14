"""
LangGraph Agent — 现网对话编排

入口: app_langgraph.py → LangGraphApp (本包 app.py)

【模块结构】
- graph.py / edges.py: 图与条件路由（含 handle_error）
- nodes/: intent_classifier, planner, call_tool, search, executor, ask_user, _routing, _helpers
- state.py / session_history.py: 状态与跨请求历史分工见 README
- checkpointer.py: 单次 /ask 图 checkpoint
- app.py: astream 封装与 SSE 事件

【快速使用】
```python
from services.langgraph_agent import invoke, ainvoke

# 同步调用
result = invoke("张三的工资多少", session_id="xxx")

# 异步调用
result = await ainvoke("张三的工资多少", session_id="xxx")

# 使用 Redis Checkpointer
from services.langgraph_agent import get_agent, create_checkpointer
checkpointer = create_checkpointer("redis", redis_url="redis://...")
agent = get_agent(checkpointer)
```
"""
from .state import AgentState, create_initial_state, Action, Intent, Message
from .graph import (
    get_agent,
    compile_graph,
    invoke,
    ainvoke,
    astream,
)
from .checkpointer import (
    create_checkpointer,
    create_checkpointer_from_config,
    create_async_checkpointer,
    create_async_checkpointer_from_config,
    REDIS_SAVER_AVAILABLE,
    ASYNC_SQLITE_AVAILABLE,
)
from .app import (
    LangGraphApp,
)

__all__ = [
    # State
    "AgentState",
    "create_initial_state",
    "Action",
    "Intent",
    "Message",
    # Graph
    "get_agent",
    "compile_graph",
    "invoke",
    "ainvoke",
    "astream",
    # Checkpointer
    "create_checkpointer",
    "create_checkpointer_from_config",
    "create_async_checkpointer",
    "create_async_checkpointer_from_config",
    "REDIS_SAVER_AVAILABLE",
    "ASYNC_SQLITE_AVAILABLE",
    # App
    "LangGraphApp",
]
