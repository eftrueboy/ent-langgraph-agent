"""
工具 JSON Schema 定义，供 Planner 提示与参数校验使用。
"""
from typing import Any, Dict, List

LEAVE_TYPES = ("年假", "事假", "病假", "婚假", "产假", "调休")

TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "query_employee_info": {
        "description": "查询员工基本信息（部门、职位、薪资、入职日期等）",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "员工姓名"},
                "employee_id": {"type": "integer", "description": "员工 ID（与姓名二选一）"},
            },
            "anyOf": [
                {"required": ["name"]},
                {"required": ["employee_id"]},
            ],
        },
    },
    "query_attendance": {
        "description": "查询员工考勤记录，可按姓名、日期或状态筛选；查「某天谁迟到」只需 date+status",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "员工姓名"},
                "date": {
                    "type": "string",
                    "description": "日期，格式 YYYY-MM-DD",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                },
                "status": {
                    "type": "string",
                    "description": "考勤状态：normal/late/absent/leave",
                    "enum": ["normal", "late", "absent", "leave"],
                },
            },
        },
    },
    "query_salary": {
        "description": "查询指定员工的薪资信息",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "员工姓名（必填）"},
            },
            "required": ["name"],
        },
    },
    "submit_leave_approval": {
        "description": "提交请假审批申请",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_name": {"type": "string", "description": "员工姓名（必填）"},
                "leave_type": {
                    "type": "string",
                    "description": "请假类型",
                    "enum": list(LEAVE_TYPES),
                },
                "start_date": {
                    "type": "string",
                    "description": "开始日期 YYYY-MM-DD",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                },
                "end_date": {
                    "type": "string",
                    "description": "结束日期 YYYY-MM-DD",
                    "pattern": r"^\d{4}-\d{2}-\d{2}$",
                },
            },
            "required": ["employee_name", "leave_type", "start_date", "end_date"],
        },
    },
    "submit_reimbursement": {
        "description": "提交费用报销申请",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_name": {"type": "string", "description": "员工姓名（必填）"},
                "expense_type": {
                    "type": "string",
                    "description": "费用类型",
                    "enum": ["差旅费", "交通费", "餐费", "办公用品", "其他"],
                },
                "amount": {"type": "number", "description": "报销金额（元）"},
                "description": {"type": "string", "description": "费用说明（可选）"},
            },
            "required": ["employee_name", "expense_type", "amount"],
        },
    },
    "get_approval_status": {
        "description": "查询请假审批状态",
        "parameters": {
            "type": "object",
            "properties": {
                "approval_id": {"type": "integer", "description": "审批单 ID"},
                "employee_name": {"type": "string", "description": "员工姓名"},
            },
            "anyOf": [
                {"required": ["approval_id"]},
                {"required": ["employee_name"]},
            ],
        },
    },
    "query_leave_balance": {
        "description": "查询员工的年假余额（用于 Variable Binding）",
        "parameters": {
            "type": "object",
            "properties": {
                "employee_name": {"type": "string", "description": "员工姓名（必填）"},
            },
            "required": ["employee_name"],
        },
    },
}


def list_tool_names() -> List[str]:
    return list(TOOL_SCHEMAS.keys())


def get_tool_schema(tool_name: str):
    return TOOL_SCHEMAS.get(tool_name)


def format_tools_for_planner() -> str:
    """生成供 Planner 阅读的工具说明文本"""
    lines = []
    for name, schema in TOOL_SCHEMAS.items():
        params = schema.get("parameters", {})
        props = params.get("properties", {})
        required = params.get("required", [])
        any_of = params.get("anyOf", [])
        req_hint = ""
        if required:
            req_hint = f"必填: {', '.join(required)}"
        elif any_of:
            req_hint = "必填: " + " 或 ".join(
                ", ".join(clause.get("required", [])) for clause in any_of
            )
        prop_lines = ", ".join(
            f"{k}({v.get('description', v.get('type', ''))})" for k, v in props.items()
        )
        lines.append(f"- {name}: {schema['description']}；参数: {prop_lines}；{req_hint}")
    return "\n".join(lines)
