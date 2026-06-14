# -*- coding: utf-8 -*-
"""一次性脚本：将 nodes.py 拆分为 nodes/ 包（已归档，勿在生产环境运行）。"""
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "services" / "langgraph_agent"
text = (root / "nodes.py").read_text(encoding="utf-8")
lines = text.splitlines(keepends=True)


def slice_lines(a: int, b: int) -> str:
    return "".join(lines[a - 1 : b])


pkg = root / "nodes"
pkg.mkdir(exist_ok=True)

HELPERS_HEADER = '''# -*- coding: utf-8 -*-
"""节点辅助：澄清、填槽、工具参数、DM 收尾。"""
from typing import Dict, Any, List
from datetime import datetime, timedelta

from tools.sqlite_tool import query_employee_info
from services.dialogue_manager import dm_on_tool_success
from services.slot_schema import (
    canonical_name_missing,
    get_person_name,
    has_person_name,
    is_name_field,
    missing_includes_name,
    normalize_params_for_tool,
)

'''

ROUTING_HEADER = '''# -*- coding: utf-8 -*-
"""意图结果 -> LangGraph 路由字段。"""
from typing import Dict, Any, List

from services.intent import QueryType
from services.slot_schema import (
    TOOLS_NEED_PERSON_NAME,
    canonical_name_missing,
    get_person_name,
    has_person_name,
    normalize_params_for_tool,
)
from ._helpers import _subtask_to_dict

'''

INTENT_HEADER = '''# -*- coding: utf-8 -*-
"""意图分类节点。"""
from typing import Dict, Any

from services.dialogue_manager import DMState, dm_enter, dm_pending_raw
from services.intent import classify_intent, apply_confidence_routing
from services.intent.rules_config import CLARIFICATION_LEAVE
from ..state import AgentState, Action
from ._routing import _confidence_state_fields  # _route_intent_result: 已迁入 planning (Phase B)

'''

PLANNER_HEADER = '''# -*- coding: utf-8 -*-
"""Planner / 询问用户节点。"""
from typing import Dict, Any

from tools.tool_schema import TOOL_SCHEMAS
from services.dialogue_manager import dm_enter
from services.slot_schema import TOOLS_NEED_PERSON_NAME
from ..state import AgentState, Action, Message
from ._helpers import generate_clarification_question, try_fill_missing

'''

CALL_TOOL_HEADER = '''# -*- coding: utf-8 -*-
"""工具调用节点。"""
import re
from typing import Dict, Any

from services.dialogue_manager import dm_clear, dm_enter
from services.slot_schema import (
    canonical_name_missing,
    get_person_name,
    has_person_name,
    is_name_field,
    normalize_params_for_tool,
)
from ..state import AgentState, Action, Message
from ._helpers import (
    _format_direct_tool_answer,
    _finalize_tool_result,
    _prepare_tool_call_args,
    generate_clarification_question,
)

'''

SEARCH_HEADER = '''# -*- coding: utf-8 -*-
"""知识库检索节点。"""
from typing import Dict, Any

from .state import AgentState

'''

EXECUTOR_HEADER = '''# -*- coding: utf-8 -*-
"""Executor 回答生成节点。"""
from typing import Dict, Any

from ..state import AgentState, Message

'''

ERROR_HEADER = '''# -*- coding: utf-8 -*-
"""错误处理节点。"""
from typing import Dict, Any

from .state import AgentState, Message

'''

INIT = '''# -*- coding: utf-8 -*-
"""
LangGraph Agent 节点（按职责拆分，对外 API 不变）。

1. intent_classifier_node - 意图分类
2. planner_node / ask_user_node - 决策与追问
3. call_tool_node - 工具
4. search_node - 检索
5. executor_node - 生成回答
6. handle_error_node - 错误
"""
from ._helpers import (
    get_employee_names,
    generate_clarification_question,
    try_fill_missing,
    _format_direct_tool_answer,
    _finalize_tool_result,
    _prepare_tool_call_args,
    _subtask_to_dict,
)
from ._routing import (
    _build_hybrid_result,
    _build_parallel_tools_result,
    _build_tool_result,
    _confidence_state_fields,
    _route_intent_result,  # DEPRECATED: 已迁入 services/planning (Phase B)
)
from .intent_classifier import intent_classifier_node
from .planner import planner_node, ask_user_node
from .call_tool import call_tool_node
from .search import search_node
from .executor import executor_node
from .handle_error import handle_error_node

__all__ = [
    "get_employee_names",
    "generate_clarification_question",
    "try_fill_missing",
    "_format_direct_tool_answer",
    "_finalize_tool_result",
    "_prepare_tool_call_args",
    "_subtask_to_dict",
    "_build_hybrid_result",
    "_build_parallel_tools_result",
    "_build_tool_result",
    "_confidence_state_fields",
    "_route_intent_result",  # DEPRECATED: 已迁入 services/planning (Phase B)
    "intent_classifier_node",
    "planner_node",
    "ask_user_node",
    "call_tool_node",
    "search_node",
    "executor_node",
    "handle_error_node",
]
'''

files = {
    "_helpers.py": (HELPERS_HEADER, 42, 157),
    "_routing.py": (ROUTING_HEADER, 159, 351),
    "intent_classifier.py": (INTENT_HEADER, 356, 438),
    "planner.py": (PLANNER_HEADER, 441, 619),
    "call_tool.py": (CALL_TOOL_HEADER, 622, 881),
    "search.py": (SEARCH_HEADER, 884, 928),
    "executor.py": (EXECUTOR_HEADER, 931, 1026),
    "handle_error.py": (ERROR_HEADER, 1029, 1038),
}

for name, (hdr, a, b) in files.items():
    (pkg / name).write_text(hdr + slice_lines(a, b), encoding="utf-8")

(pkg / "__init__.py").write_text(INIT, encoding="utf-8")
(root / "nodes.py").unlink()
print("split ok:", sorted(p.name for p in pkg.iterdir()))
