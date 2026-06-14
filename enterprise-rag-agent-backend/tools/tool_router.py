from typing import Dict, Any, List, Optional
import json
import logging
import re
from tools.sqlite_tool import (
    query_employee_info,
    query_attendance,
    query_salary
)
from tools.approval_tool import (
    submit_leave_approval,
    submit_reimbursement,
    get_approval_status,
    approve_approval,
    query_leave_balance
)
from tools.db_init import DB_PATH
from tools.tool_schema import TOOL_SCHEMAS, list_tool_names
from tools.tool_validation import validate_and_normalize_tool_call

logger = logging.getLogger(__name__)

_employee_names_cache: Optional[List[str]] = None


def get_employee_names() -> List[str]:
    """从 HR 数据库加载员工姓名列表（带缓存）"""
    global _employee_names_cache
    if _employee_names_cache is not None:
        return _employee_names_cache
    import sqlite3
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM employees")
        _employee_names_cache = [row[0] for row in cursor.fetchall()]
        conn.close()
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.warning(
            "employee_names_load_failed",
            extra={"error_type": type(exc).__name__, "error": str(exc)[:200]},
        )
        _employee_names_cache = []
    return _employee_names_cache


AVAILABLE_TOOLS = {
    "query_employee_info": {
        "description": TOOL_SCHEMAS["query_employee_info"]["description"],
        "function": query_employee_info,
        "args": ["name", "employee_id"],
    },
    "query_attendance": {
        "description": TOOL_SCHEMAS["query_attendance"]["description"],
        "function": query_attendance,
        "args": ["name", "date", "status"],
    },
    "query_salary": {
        "description": TOOL_SCHEMAS["query_salary"]["description"],
        "function": query_salary,
        "args": ["name"],
    },
    "submit_leave_approval": {
        "description": TOOL_SCHEMAS["submit_leave_approval"]["description"],
        "function": submit_leave_approval,
        "args": ["employee_name", "leave_type", "start_date", "end_date"],
    },
    "submit_reimbursement": {
        "description": TOOL_SCHEMAS["submit_reimbursement"]["description"],
        "function": submit_reimbursement,
        "args": ["employee_name", "expense_type", "amount", "description"],
    },
    "get_approval_status": {
        "description": TOOL_SCHEMAS["get_approval_status"]["description"],
        "function": get_approval_status,
        "args": ["approval_id", "employee_name"],
    },
    "query_leave_balance": {
        "description": "查询员工的年假余额（支持 Variable Binding）",
        "function": query_leave_balance,
        "args": ["employee_name"],
    },
}


def extract_tool_call(plan_data: Dict[str, Any], original_query: str = "") -> Optional[Dict[str, Any]]:
    """
    从 Planner 的输出中提取工具调用信息
    """
    action = plan_data.get("action", "")
    search_query = plan_data.get("search_query", "")

    if action == "CALL_TOOL":
        tool_str = plan_data.get("tool_call", "") or search_query
        if tool_str:
            result = parse_tool_call(tool_str)
            if result:
                return result

    thought = plan_data.get("thought", "")
    query_text = thought + " " + search_query + " " + original_query

    if "考勤" in query_text or "打卡" in query_text:
        name = extract_name(plan_data, original_query)
        date = extract_date(original_query)
        args = {}
        if name:
            args["name"] = name
        if date:
            args["date"] = date
        return {
            "tool": "query_attendance",
            "args": args
        }

    if "迟到" in query_text or "缺勤" in query_text:
        name = extract_name(plan_data, original_query)
        date = extract_date(original_query)
        args = {"name": name} if name else {}
        if date:
            args["date"] = date
        if "迟到" in query_text:
            args["status"] = "late"
        elif "缺勤" in query_text:
            args["status"] = "absent"
        return {
            "tool": "query_attendance",
            "args": args if args else {}
        }

    if "薪资" in query_text or "工资" in query_text:
        name = extract_name(plan_data, original_query)
        if name:
            return {
                "tool": "query_salary",
                "args": {"name": name}
            }

    if "员工信息" in query_text or "员工资料" in query_text or "信息" in query_text:
        name = extract_name(plan_data, original_query)
        return {
            "tool": "query_employee_info",
            "args": {"name": name} if name else {}
        }

    if "请假" in query_text or "休假" in query_text or "年假" in query_text or "事假" in query_text or "病假" in query_text or "婚假" in query_text:
        submit_keywords = ["申请", "提交", "帮我", "我要", "想", "需要"]
        query_keywords = ["了吗", "记录", "有没有", "^查", "查一查", "查看", "看看", "过吗"]

        is_submit = any(kw in query_text for kw in submit_keywords)
        is_query = any(kw in query_text for kw in query_keywords)

        leave_days_match = re.search(r'请假(\d+)天', query_text)
        if leave_days_match and not any(kw in query_text for kw in submit_keywords):
            is_query = True
            is_submit = False

        if re.search(r'请假\d+天', query_text) and "申请" in query_text:
            is_submit = True
            is_query = False

        submit_patterns = [
            r"帮.*提交", r"提交.*申请", r"帮.*请.*假", r"我要请假", r"我想请假",
            r"需要请假"
        ]
        if any(re.search(p, query_text) for p in submit_patterns):
            is_submit = True
            is_query = False

        query_leave_patterns = [
            r".*请假了吗",
            r".*请假记录",
            r".*的请假记录",
            r".*请假情况",
            r".*的请假情况",
            r".*请过假吗",
            r".*请过假",
            r".*有没有请假",
            r".*最近请假"
        ]
        if any(re.search(p, query_text) for p in query_leave_patterns):
            is_query = True
            is_submit = False

        if is_submit and not is_query:
            return extract_leave_request(plan_data, original_query)
        elif is_query:
            name = extract_name(plan_data, original_query)
            return {
                "tool": "get_approval_status",
                "args": {"employee_name": name} if name else {}
            }
        else:
            name = extract_name(plan_data, original_query)
            return {
                "tool": "get_approval_status",
                "args": {"employee_name": name} if name else {}
            }

    if "部门" in query_text or "在哪个" in query_text:
        name = extract_name(plan_data, original_query)
        return {
            "tool": "query_employee_info",
            "args": {"name": name} if name else {}
        }

    return None


def extract_name(plan_data: Dict[str, Any], original_query: str = "") -> Optional[str]:
    """从 Planner 输出与用户问题中匹配数据库内的员工姓名"""
    thought = plan_data.get("thought", "")
    search_query = plan_data.get("search_query", "")
    text = thought + " " + search_query + " " + original_query
    for name in get_employee_names():
        if name in text:
            return name
    return None


def extract_date(query: str) -> Optional[str]:
    """从查询中提取日期（格式：YYYY-MM-DD）"""
    import re
    patterns = [
        r'(\d{4}-\d{1,2}-\d{1,2})',
        r'(\d{4}/\d{1,2}/\d{1,2})',
    ]
    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            date_str = match.group(1)
            date_str = date_str.replace('/', '-')
            parts = date_str.split('-')
            if len(parts) == 3:
                year, month, day = parts
                month = month.zfill(2)
                day = day.zfill(2)
                return f"{year}-{month}-{day}"
    return None


def extract_leave_request(plan_data: Dict[str, Any], original_query: str = "") -> Optional[Dict[str, Any]]:
    """提取请假申请信息；无法识别员工姓名时也返回一个默认结构"""
    name = extract_name(plan_data, original_query)
    thought = plan_data.get("thought", "")
    search_query = plan_data.get("search_query", "")
    full_text = thought + " " + search_query + " " + original_query

    leave_type = "年假"
    if "事假" in full_text:
        leave_type = "事假"
    elif "病假" in full_text:
        leave_type = "病假"
    elif "婚假" in full_text:
        leave_type = "婚假"

    from datetime import datetime, timedelta
    today = datetime.now()

    days = 1
    day_match = re.search(r'(\d+)天', full_text)
    if day_match:
        days = int(day_match.group(1))

    date_match = extract_date(full_text)
    if date_match:
        start_date = date_match
    else:
        start_date = (today + timedelta(days=1)).strftime("%Y-%m-%d")

    end_date = (today + timedelta(days=days)).strftime("%Y-%m-%d")

    args = {
        "leave_type": leave_type,
        "start_date": start_date,
        "end_date": end_date,
        "days": days,
    }
    if name:
        args["employee_name"] = name

    return {
        "tool": "submit_leave_approval",
        "args": args
    }


def parse_tool_call(tool_str: str) -> Optional[Dict[str, Any]]:
    """解析工具调用字符串"""
    try:
        data = json.loads(tool_str)
        if "tool" in data:
            return data
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    patterns = [
        r'{"tool":\s*"([^"]+)"[^}]*"args":\s*({[^}]+})}',
        r'tool:?\s*"([^"]+)"[^}]*args:?\s*({[^}]+})'
    ]
    for pattern in patterns:
        match = re.search(pattern, tool_str)
        if match:
            try:
                return {
                    "tool": match.group(1),
                    "args": json.loads(match.group(2))
                }
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    return None


def execute_tool(tool_call: Dict[str, Any]) -> Dict[str, Any]:
    """
    执行工具调用（先 Schema 校验，再调用函数）
    """
    ok, err_msg, normalized = validate_and_normalize_tool_call(tool_call)
    if not ok or not normalized:
        return {
            "status": "error",
            "message": err_msg or "工具参数校验失败",
            "available_tools": list_tool_names(),
        }

    tool_name = normalized["tool"]
    args = normalized["args"]
    tool_info = AVAILABLE_TOOLS[tool_name]
    function = tool_info["function"]

    try:
        valid_args = {k: v for k, v in args.items() if k in tool_info["args"]}
        result = function(**valid_args)
        return {
            "status": "success",
            "tool": tool_name,
            "args": valid_args,
            "result": result,
        }
    except (ValueError, TypeError, KeyError, RuntimeError) as exc:
        return {
            "status": "error",
            "tool": tool_name,
            "message": str(exc),
        }
