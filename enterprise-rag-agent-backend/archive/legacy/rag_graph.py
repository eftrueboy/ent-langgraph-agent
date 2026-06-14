# -*- coding: utf-8 -*-
"""
【已归档】原 ``rag/graph.py``（Planner → Query Rewrite → Chroma 检索）。

现网替代：``services/langgraph_agent/graph.py`` + ``app_langgraph.py``。
"""
from typing import TypedDict, List
from langchain_core.documents import Document
from langgraph.graph import StateGraph, END
from config import Config
import httpx
import json
import re
from rag.retriever import get_retriever
from rag.generator import format_docs

EXECUTOR_URL = f"{Config.EXECUTOR_URL}/chat/completions"
PLANNER_URL = f"{Config.PLANNER_URL}/chat/completions"
QUERY_REWRITE_URL = f"{Config.QUERY_REWRITE_URL}/chat/completions"

retriever = get_retriever(k=6)


class AgentState(TypedDict):
    query: str
    session_id: str
    history: List[dict]
    thought: str
    action: str
    initial_query: str
    final_search_query: str
    docs: List[Document]
    context: str
    sources: List[str]
    answer: str


async def call_planner(state: AgentState) -> AgentState:
    """调用 Planner 进行任务规划"""
    query = state["query"]
    history = state["history"]

    planner_prompt = f"""你是一个智能助理的规划中心。请根据用户的当前问题和对话历史，决定下一步操作。

对话历史：
{json.dumps(history, ensure_ascii=False)}

当前问题：{query}

请输出 JSON 格式，包含以下字段：
- intent: 用户意图总结
- steps: 执行步骤列表，每个步骤包含 tool 字段

示例：
{{"intent": "用户询问考勤制度，需要检索本地知识库", "steps": [{{"tool": "retrieval", "query": "公司考勤管理制度规定"}}]}}"""

    try:
        async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
            p_response = await client.post(PLANNER_URL, json={
                "model": "qwen3-planner",
                "messages": [{"role": "user", "content": planner_prompt}],
                "response_format": {"type": "json_object"}
            })
            p_response.raise_for_status()
            plan_res = p_response.json()
            plan = plan_res['choices'][0]['message']['content']

            clean_plan = re.sub(r'<think>.*?</think>', '', plan, flags=re.DOTALL).strip()
            if clean_plan.startswith("```"):
                clean_plan = re.sub(r'^```[a-zA-Z]*\n', '', clean_plan)
                clean_plan = re.sub(r'\n```$', '', clean_plan)

            plan_data = json.loads(clean_plan)
    except Exception:
        plan_data = {"intent": "parse_failed", "steps": [{"tool": "retrieval", "query": query}]}

    intent = plan_data.get("intent", "正在检索知识库...")
    steps = plan_data.get("steps", [])

    action = "SEARCH"
    initial_query = query

    for step in steps:
        if step.get("tool") == "retrieval":
            initial_query = step.get("query", query)
            break
        elif step.get("tool") == "answer":
            action = "DIRECT_ANSWER"
            break

    return {
        **state,
        "thought": intent,
        "action": action,
        "initial_query": initial_query
    }


async def rewrite_query(state: AgentState) -> AgentState:
    """调用 Query Rewrite 服务优化检索词"""
    initial_query = state["initial_query"]
    history = state["history"]

    try:
        rewrite_prompt = f"""你是一个专业的企业知识库查询优化助手。
请根据用户的原始问题和对话历史，将问题改写为更精准、更适合向量检索的关键词组合。
要求：
1. 如果是简单问题，直接提炼关键词。
2. 如果有上下文关联，请结合上下文。
3. 只输出优化后的查询词，不要解释。

原始问题：{initial_query}
对话历史：{json.dumps(history, ensure_ascii=False)}"""

        async with httpx.AsyncClient(timeout=15.0, trust_env=False) as client:
            response = await client.post(QUERY_REWRITE_URL, json={
                "model": "qwen3-rewriter",
                "messages": [{"role": "user", "content": rewrite_prompt}],
                "temperature": 0.1,
                "max_tokens": 100
            })
            response.raise_for_status()
            res = response.json()
            rewritten_raw = res['choices'][0]['message']['content'].strip()

            rewritten = rewritten_raw
            if "改写结果：" in rewritten_raw:
                rewritten = rewritten_raw.split("改写结果：")[-1].strip()
            elif "改写结果:" in rewritten_raw:
                rewritten = rewritten_raw.split("改写结果:")[-1].strip()

            if len(rewritten) > 50 or "你是一个" in rewritten or "专业的" in rewritten:
                rewritten = initial_query

            final_query = rewritten
    except Exception:
        final_query = initial_query

    return {
        **state,
        "final_search_query": final_query
    }


async def retrieve(state: AgentState) -> AgentState:
    """检索相关文档"""
    final_query = state["final_search_query"]

    docs = await retriever.ainvoke(final_query)
    context = format_docs(docs)
    sources = [doc.metadata.get('source', '未知') for doc in docs]

    return {
        **state,
        "docs": docs,
        "context": context,
        "sources": sources
    }


def should_continue(state: AgentState) -> str:
    """决定下一步是检索还是直接回答"""
    action = state["action"]
    if action == "SEARCH":
        return "rewrite_query"
    return "generate_answer"


def create_graph():
    """创建并编译 LangGraph 工作流"""
    workflow = StateGraph(AgentState)

    workflow.add_node("planner", call_planner)
    workflow.add_node("rewrite_query", rewrite_query)
    workflow.add_node("retrieve", retrieve)

    workflow.set_entry_point("planner")

    workflow.add_conditional_edges(
        "planner",
        should_continue,
        {
            "rewrite_query": "rewrite_query",
            "generate_answer": END
        }
    )

    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("retrieve", END)

    return workflow.compile()
