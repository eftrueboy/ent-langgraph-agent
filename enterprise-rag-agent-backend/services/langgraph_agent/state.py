"""
LangGraph Agent 核心：状态定义

【设计理念】
- 使用 TypedDict 定义严格的状态类型
- 状态包含对话的所有必要信息
- history 使用 merge_history：支持 Redis 整段替换与图内追加
"""
from typing import TypedDict, Annotated, List, Dict, Any, Optional
from enum import Enum

from services.session_history import merge_history
from services.langgraph_agent.conversation_phase import ConversationPhase


class Action(str, Enum):
    """可执行的 Action 类型"""
    ASK_USER = "ASK_USER"      # 询问用户补充信息
    CALL_TOOL = "CALL_TOOL"    # 调用工具（单工具 / HYBRID / DAG）
    MULTI = "MULTI"            # 并行多工具（MULTI_TOOL，Phase 4）
    SEARCH = "SEARCH"          # 知识库搜索
    EXECUTOR = "EXECUTOR"     # 生成回答
    END = "END"                # 结束


class Intent(str, Enum):
    """
    历史枚举；现网 ``AgentState['intent']`` 使用工具名字符串（如 submit_leave_approval）。

    新代码请对照 ``services.intent.llm_schema.VALID_TOOLS``，勿依赖本枚举。
    """
    QUERY_SALARY = "query_salary"
    QUERY_ATTENDANCE = "query_attendance"
    QUERY_EMPLOYEE_INFO = "query_employee_info"
    SUBMIT_LEAVE_APPROVAL = "submit_leave_approval"
    GET_APPROVAL_STATUS = "get_approval_status"
    SEARCH = "SEARCH"
    UNKNOWN = "UNKNOWN"


class Message(TypedDict):
    """对话消息"""
    role: str  # "user" | "assistant"
    content: str


class AgentState(TypedDict):
    """
    LangGraph Agent 主状态

    【字段说明】
    - query: 当前用户输入
    - session_id: 会话 ID（用于 checkpointing）
    - history: 对话历史（自动追加）
    - intent: 识别的意图
    - params: 提取的参数
    - missing: 缺少的字段
    - action: 当前决策的 action
    - thought: 思考过程/回复用户的文本
    - tool_result: 工具执行结果
    - search_context: 知识库检索结果
    - sources: 参考来源
    - full_answer: 最终回答
    - error: 错误信息
    """
    # 输入
    query: str
    session_id: str

    # 对话历史（图内追加；请求入口可用 __history_replace__ 整段替换为 Redis 历史）
    history: Annotated[List[Message], merge_history]

    # 意图识别
    intent: Optional[str]
    primary_intent: Optional[str]
    query_type: Optional[str]
    params: Dict[str, Any]
    slots: Dict[str, Any]        # Phase 2 合约：与 params 等价，Planner/CalTool 统一读写
    missing: List[str]
    reasoning: str

    # 决策
    action: Optional[str]
    thought: str

    # 执行结果
    tool_result: Optional[Dict[str, Any]]
    search_context: Optional[str]
    sources: List[str]
    source_mapping: Dict[str, Any]
    search_relevant: bool

    # 回答生成
    full_answer: Optional[str]

    # 错误处理
    error: Optional[str]

    # 多意图支持
    is_mixed: bool
    multi_intents: List[Dict[str, Any]]

    # Query Decomposition 子任务列表
    sub_tasks: List[Dict[str, Any]]  # 所有子任务
    rag_tasks: List[Dict[str, Any]]   # 待执行的 RAG 任务
    dag: Dict[str, Any]
    execution_layers: List[List[str]]
    next_task_id: Optional[str]

    # pending intent 状态（用于多轮对话补全）
    pending_intent: Optional[str]
    pending_params: Dict[str, Any]
    pending_missing: List[str]

    # ========== Variable Binding 支持 ==========
    # 依赖任务执行模式
    execution_mode: str  # "" | "dependent"
    completed_tasks: List[str]  # 已完成的任务ID列表
    execution_variables: Dict[str, Any]  # 执行上下文变量
    current_task_id: str  # 当前执行的任务ID
    pending_tasks: List[Dict[str, Any]]  # 待执行的任务列表
    has_next_task: bool  # 是否还有待执行的任务
    execution_complete: bool  # 执行是否完成

    # 置信度（意图分类 + 升级处理）
    confidence: float
    confidence_level: str  # high | medium | low
    confidence_resolved_by: str  # rules | embedding_* | llm_*

    # Phase 2：Intent 对外契约 {primary_intent, slots, missing, hints}
    understanding: Optional[Dict[str, Any]]

    # ind-11：置信度元数据（Planner 消费）
    plan_context: Dict[str, Any]

    # Phase 3/S3：路由后补槽由 Planner 写入 slot_fill_applied
    slot_fill_applied: bool

    # MULTI_TOOL / DAG 完成时直出 formatted，跳过 Executor
    skip_executor: bool
    dag_tool_pairs: List[Any]  # DAG 各步 (tool_call, tool_result) 供合并输出

    # RAG 子链路（rewrite_query 节点产出）
    rewritten_query: Optional[str]
    rag_rewrite_raw: Optional[str]

    # 单轮运行时阶段（ConversationPhase，SSE 可观测）
    conversation_phase: Optional[str]


def create_initial_state(
    query: str,
    session_id: str,
    prior_history: Optional[List[dict]] = None,
) -> AgentState:
    """
    创建初始状态

    Args:
        query: 用户输入
        session_id: 会话 ID
        prior_history: 跨请求已持久化的对话（来自 Redis）；不含当前 query

    Returns:
        AgentState: 初始状态
    """
    from services.session_history import wrap_prior_history

    return AgentState(
        query=query,
        session_id=session_id,
        history=wrap_prior_history(prior_history or []),
        intent=None,
        primary_intent=None,
        query_type=None,
        params={},
        slots={},
        missing=[],
        reasoning="",
        action=None,
        thought="",
        tool_result=None,
        search_context=None,
        sources=[],
        source_mapping={},
        search_relevant=False,
        full_answer=None,
        error=None,
        is_mixed=False,
        multi_intents=[],
        sub_tasks=[],
        rag_tasks=[],
        dag={},
        execution_layers=[],
        next_task_id=None,
        pending_intent=None,
        pending_params={},
        pending_missing=[],
        # Variable Binding 字段
        execution_mode="",
        completed_tasks=[],
        execution_variables={},
        current_task_id="",
        pending_tasks=[],
        has_next_task=False,
        execution_complete=False,
        confidence=1.0,
        confidence_level="high",
        confidence_resolved_by="rules",
        understanding=None,
        plan_context={},
        slot_fill_applied=False,
        skip_executor=False,
        dag_tool_pairs=[],
        rewritten_query=None,
        rag_rewrite_raw=None,
        conversation_phase=ConversationPhase.IDLE.value,
    )
