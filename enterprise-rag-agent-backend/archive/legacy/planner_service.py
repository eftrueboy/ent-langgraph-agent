"""
【已归档 — 勿在生产代码中引用】
见 archive/legacy/README.md。现网使用 services/intent + langgraph_agent。

Planner Service：任务规划服务（决策中枢）

【设计原则】
- Planner 是决策中枢，负责决定下一步操作
- Intent Classifier 只负责理解意图和提取参数
- Planner 根据 missing_fields 决定：询问用户 / 执行工具 / 搜索知识库

【职责边界】
- Intent Classifier：理解用户想做什么，提取已知参数，标记未知字段
- Planner：根据 missing_fields 做决策，判断是否需要询问用户
"""
import httpx
import json
import re
from typing import Tuple, List, Dict, Any
from datetime import datetime, timedelta

from config import Config
from constants import PLANNER_TIMEOUT
from utils.logger import log_flush
from tools.tool_schema import TOOL_SCHEMAS, format_tools_for_planner
from services.planner_guardrail import guard_plan_from_llm
from archive.legacy.planner_rules import (
    is_clear_tool_instruction,
    is_mixed_query,
    needs_tool_call,
)
from services.intent_classifier import analyze_and_route
from tools.sqlite_tool import query_employee_info


PLANNER_URL = f"{Config.PLANNER_URL}/chat/completions"


# ==================== Planner 决策核心 ====================

def decide_action(intent: str, parameters: Dict, missing_fields: List[str], query: str, history: List) -> Tuple[str, str, str, str, Dict]:
    """
    Planner 决策中枢：根据 Intent Classifier 的结果做决策

    决策规则：
    1. 如果有 missing_fields → 决定是"询问用户"还是"尝试推断"
    2. 如果没有 missing_fields → 执行工具或搜索
    3. 某些字段可以推断（如 start_date 默认为明天）

    返回: (action, thought, tool_call_json, search_query, intent_info)
        action: "ASK_USER" | "CALL_TOOL" | "SEARCH"
        intent_info: 完整的意图信息（用于状态机设置）
    """
    print(f"DEBUG: [Planner] 决策输入: intent={intent}, missing_fields={missing_fields}")

    # 准备完整的意图信息
    intent_info = {
        "intent": intent,
        "parameters": parameters,
        "missing_fields": missing_fields,
        "reasoning": f"意图: {intent}"
    }

    # 1. SEARCH 意图 → 直接搜索
    if intent == "SEARCH":
        return "SEARCH", "正在检索知识库...", "", query, intent_info

    # 2. 工具调用意图
    if intent in TOOL_SCHEMAS:
        # 检查是否有 missing_fields
        if missing_fields:
            # 尝试智能推断缺失参数
            corrected, still_missing = _try_fill_missing(intent, parameters, missing_fields)

            if still_missing:
                # 仍有缺失，需要询问用户
                question = _generate_clarification_question(intent, still_missing)
                # 更新 intent_info 的 missing_fields
                intent_info["missing_fields"] = still_missing
                return "ASK_USER", question, "", "", intent_info
            else:
                # 成功推断所有参数，执行工具
                tool_call = _build_tool_call(intent, corrected)
                intent_info["parameters"] = corrected
                intent_info["missing_fields"] = []
                return "CALL_TOOL", f"准备调用 {intent}...", json.dumps(tool_call), "", intent_info
        else:
            # 参数完整，直接执行
            tool_call = _build_tool_call(intent, parameters)
            return "CALL_TOOL", f"准备调用 {intent}...", json.dumps(tool_call), "", intent_info

    # 3. 未知意图 → 搜索
    return "SEARCH", "正在检索知识库...", "", query, intent_info


def _try_fill_missing(intent: str, parameters: Dict, missing_fields: List[str]) -> Tuple[Dict, List[str]]:
    """
    尝试智能推断缺失参数

    推断规则：
    - start_date 缺失 → 默认为明天
    - end_date 缺失 → 根据 days 计算
    - leave_type 缺失 → 需要询问（无法推断）
    - days 缺失 → 默认为 1
    - employee_name/name 缺失 → 需要询问（无法推断）
    """
    corrected = parameters.copy()
    still_missing = []

    for field in missing_fields:
        if field == "start_date":
            # 默认为明天
            start_date = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
            corrected["start_date"] = start_date
            print(f"DEBUG: [Planner] 推断 start_date={start_date}")

        elif field == "end_date":
            days = corrected.get("days", 1)
            end_date = (datetime.now() + timedelta(days=days)).strftime("%Y-%m-%d")
            corrected["end_date"] = end_date
            print(f"DEBUG: [Planner] 推断 end_date={end_date}")

        elif field == "days":
            corrected["days"] = 1
            print(f"DEBUG: [Planner] 推断 days=1")

        elif field == "leave_type":
            # 请假类型无法推断，需要询问
            still_missing.append(field)

        elif field in ["employee_name", "name"]:
            # 姓名无法推断，需要询问
            still_missing.append(field)

        else:
            # 其他未知字段，需要询问
            still_missing.append(field)

    return corrected, still_missing


def _generate_clarification_question(intent: str, missing_fields: List[str]) -> str:
    """
    生成友好的询问消息
    """
    if intent == "submit_leave_approval":
        if "employee_name" in missing_fields or "name" in missing_fields:
            return "请问您是谁？请告诉我您的姓名（例如：我是张三）。"
        if "leave_type" in missing_fields:
            return "请问您想请什么类型的假？（年假/事假/病假/婚假等）"
        if "days" in missing_fields:
            return "请问您想请几天假？"
        if "start_date" in missing_fields:
            return "请问您想从哪天开始请假？（例如：下周一）"
        return "请告诉我您的请假信息。"

    if intent == "query_attendance":
        return "请问您想查谁的考勤？"

    if intent == "query_salary":
        return "请问您想查谁的薪资？"

    if intent == "query_employee_info":
        return "请问您想查哪位员工的信息？"

    if intent == "get_approval_status":
        return "请问您是谁？请告诉我您的姓名。"

    return "请您补充更多信息。"


def _build_tool_call(intent: str, parameters: Dict) -> Dict:
    """构建工具调用"""
    return {
        "tool": intent,
        "args": parameters
    }


# ==================== 异步规划入口 ====================

async def plan_action(query: str, history: list, session_id: str = None):
    """
    任务规划入口

    流程：
    1. 调用 Intent Classifier 理解意图
    2. Planner 根据 missing_fields 做决策
    3. 返回 (action, thought, tool_call, search_query)

    【状态机支持】
    - session_id 用于检查 pending_intent 状态
    - 如果有待补全意图，则继续补全而不是分析新问题

    :return: (action, thought, initial_query, is_mixed, multi_intents)
        action: "ASK_USER" | "CALL_TOOL" | "SEARCH" | "MULTI"
        multi_intents: 多意图列表（用于混合问题处理）
    """
    mixed = is_mixed_query(query)
    print(f"DEBUG: [Planner] 是否混合问题: {mixed}")

    # ========== Step 1: 调用 Intent Classifier ==========
    print(f"DEBUG: [Planner] 调用 Intent Classifier 分析意图...")

    try:
        # 【状态机】传递 session_id
        classification = analyze_and_route(query, history, session_id)

        intent = classification.get("intent", "SEARCH")
        parameters = classification.get("parameters", {})
        missing_fields = classification.get("missing_fields", [])
        reasoning = classification.get("reasoning", "")
        is_mixed = classification.get("is_mixed", False)
        multi_intents = classification.get("multi_intents", [])

        print(f"DEBUG: [Planner] Intent: {intent}, 参数: {parameters}")
        print(f"DEBUG: [Planner] Missing: {missing_fields}, 推理: {reasoning}")
        print(f"DEBUG: [Planner] is_mixed: {is_mixed}, multi_intents数量: {len(multi_intents)}")

        # ========== 关键修复：混合问题处理 ==========
        if is_mixed and multi_intents and len(multi_intents) > 1:
            print(f"DEBUG: [Planner] 检测到多意图，将执行多工具调用")
            # 返回 MULTI action，让调用方处理多个意图
            return "MULTI", "检测到多个意图，正在并行处理...", "", True, multi_intents

        # ========== Step 2: Planner 决策 ==========
        action, thought, tool_call, search_query, intent_info = decide_action(
            intent, parameters, missing_fields, query, history
        )

        print(f"DEBUG: [Planner] 决策: action={action}")

        if action == "ASK_USER":
            # 【状态机】返回完整的意图信息
            return action, thought, intent_info, False, []

        if action == "CALL_TOOL":
            return action, thought, tool_call, False, []

        if action == "SEARCH":
            return action, thought, search_query, False, []

    except Exception as e:
        print(f"ERROR: [Planner] Intent Classifier 异常: {e}")
        import traceback
        traceback.print_exc()

    # ========== Fallback: 使用旧的 Planner LLM ==========
    print(f"DEBUG: [Planner] 降级到 LLM Planner...")

    # L1 明确指令检查
    is_clear, clear_desc = is_clear_tool_instruction(query)
    if is_clear:
        print(f"DEBUG: [Planner-L1] 明确指令，直接走 CALL_TOOL")
        action, thought, initial_query = guard_plan_from_llm(
            query,
            {
                "action": "CALL_TOOL",
                "thought": f"检测到明确指令：{clear_desc}，准备调用工具...",
                "search_query": query,
            },
            mixed,
            from_l1_clear=True,
        )
        return action, thought, initial_query, mixed, []

    print(f"DEBUG: [Planner-L2] 模糊问题，调用 Planner 智能决策")

    planner_prompt = f"""你是一个智能助理的规划中心。请根据用户的当前问题和对话历史，决定下一步操作。

对话历史：
{json.dumps(history, ensure_ascii=False)}

当前问题：{query}

可用的工具（当问题涉及员工信息、考勤、薪资、请假审批时使用 CALL_TOOL）：
{format_tools_for_planner()}

决策要求：
- 如果问题涉及查询员工信息、考勤、薪资、请假等 → action: CALL_TOOL
- 如果问题是关于公司制度、政策、流程等知识性问题 → action: SEARCH
- 如果问题模糊或缺少必要信息 → action: SEARCH

请以 JSON 格式输出决策：
{{
    "action": "CALL_TOOL" 或 "SEARCH",
    "thought": "解释为什么做这个决策",
    "search_query": "用于搜索的关键词"
}}"""

    try:
        async with httpx.AsyncClient(timeout=PLANNER_TIMEOUT) as client:
            response = await client.post(
                PLANNER_URL,
                json={
                    "model": Config.EXECUTOR_MODEL,
                    "messages": [
                        {"role": "system", "content": "你是一个严谨的任务规划助手。请严格按照JSON格式输出。"},
                        {"role": "user", "content": planner_prompt}
                    ],
                    "temperature": 0.1,
                    "max_tokens": 500,
                }
            )

            if response.status_code == 200:
                result = response.json()
                plan = result["choices"][0]["message"]["content"]
                print(f"DEBUG: [Planner] LLM 原始输出:\n{plan}")

                # 清理输出
                clean_plan = re.sub(
                    r"^```(?:json)?\s*", "", plan, flags=re.DOTALL
                ).strip()
                if clean_plan.startswith("```"):
                    clean_plan = re.sub(r"^```[a-zA-Z]*\n", "", clean_plan)
                    clean_plan = re.sub(r"\n```$", "", clean_plan)

                try:
                    plan_data = json.loads(clean_plan)
                except json.JSONDecodeError:
                    plan_data = {
                        "action": "SEARCH",
                        "thought": "解析 Planner 失败，降级为直接搜索",
                        "search_query": query,
                    }
            else:
                plan_data = {
                    "action": "SEARCH",
                    "thought": "Planner 服务异常，降级为直接搜索",
                    "search_query": query,
                }
    except Exception as e:
        print(f"ERROR: [Planner] Planner LLM 调用失败: {e}")
        plan_data = {
            "action": "SEARCH",
            "thought": "Planner 调用失败，降级为直接搜索",
            "search_query": query,
        }

    action = plan_data.get("action", "SEARCH")
    thought = plan_data.get("thought", "正在检索知识库...")
    initial_query = plan_data.get("search_query", query)

    if needs_tool_call(query) and action != "CALL_TOOL" and not mixed:
        print(f"DEBUG: [Planner] 检测到需要调用工具的模式，降级为 CALL_TOOL")
        action = "CALL_TOOL"
        thought = "检测到需要查询结构化数据，准备调用工具..."

    if mixed:
        action = "CALL_TOOL"
        thought = "检测到混合类型问题，将同时调用工具和检索知识库..."

    action, thought, initial_query = guard_plan_from_llm(
        query,
        {"action": action, "thought": thought, "search_query": initial_query},
        mixed,
    )

    return action, thought, initial_query, mixed, []
