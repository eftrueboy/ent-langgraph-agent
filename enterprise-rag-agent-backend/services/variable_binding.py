# -*- coding: utf-8 -*-
"""
Variable Binding 模块

【功能】
1. 从工具执行结果中提取变量
2. 将变量绑定到后续任务的参数
3. 支持跨任务的上下文传递
4. 变量追踪和验证

【核心概念】
- 变量引用: "$variable_name" 格式，如 "$leave_balance"
- 变量存储: 存储在 execution_context 中，供后续任务使用
- 变量追踪: 记录每个变量的来源任务
"""

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class VariableTrace:
    """变量追踪信息"""
    name: str
    value: Any
    source_task: str
    source_tool: str
    extracted_at: str
    usage: List[str] = field(default_factory=list)


def extract_leave_balance(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    从年假余额查询结果中提取变量
    """
    variables = {}
    result_list = result.get("result", [])

    if not isinstance(result_list, list):
        return variables

    leave_balance = {}
    for item in result_list:
        leave_type = item.get("leave_type", "")
        days = item.get("days", 0)
        used = item.get("used", 0)

        leave_balance[leave_type] = {
            "total": days,
            "used": used,
            "remaining": days - used
        }

        if leave_type == "年假":
            variables["remaining_days"] = days - used
            variables["total_annual_leave"] = days

    variables["leave_balance"] = leave_balance
    return variables


def extract_approval_status(result: Dict[str, Any]) -> Dict[str, Any]:
    """从审批状态查询结果中提取变量"""
    variables = {}
    result_list = result.get("result", [])

    if not isinstance(result_list, list):
        return variables

    status_count = {"pending": 0, "approved": 0, "rejected": 0}
    latest_record = None

    for item in result_list:
        status = item.get("status", "").lower()
        if "pending" in status or "待" in status:
            status_count["pending"] += 1
        elif "approved" in status or "通过" in status or "已" in status:
            status_count["approved"] += 1
        elif "rejected" in status or "拒绝" in status:
            status_count["rejected"] += 1

        if not latest_record or item.get("request_date", "") > latest_record.get("request_date", ""):
            latest_record = item

    variables["approval_status_count"] = status_count
    variables["approval_records"] = result_list
    if latest_record:
        variables["latest_approval"] = latest_record

    return variables


def extract_attendance(result: Dict[str, Any]) -> Dict[str, Any]:
    """从考勤查询结果中提取变量"""
    variables = {}
    result_list = result.get("result", [])

    if not isinstance(result_list, list):
        return variables

    if result_list:
        variables["attendance_record"] = result_list[0]
        variables["attendance_date"] = result_list[0].get("date", "")
        variables["attendance_status"] = result_list[0].get("status", "")

    variables["attendance_records"] = result_list
    return variables


def extract_salary(result: Dict[str, Any]) -> Dict[str, Any]:
    """从薪资查询结果中提取变量"""
    variables = {}
    salary_info = result.get("result", {})

    if isinstance(salary_info, dict):
        variables["salary_info"] = salary_info
        variables["salary_amount"] = salary_info.get("salary", 0)

    return variables


def extract_employee_info(result: Dict[str, Any]) -> Dict[str, Any]:
    """从员工信息查询结果中提取变量"""
    variables = {}
    emp_info = result.get("result", {})

    if isinstance(emp_info, dict):
        variables["employee_info"] = emp_info
        variables["department"] = emp_info.get("department", "")
        variables["position"] = emp_info.get("position", "")

    return variables


TOOL_EXTRACTORS = {
    "query_leave_balance": extract_leave_balance,
    "get_approval_status": extract_approval_status,
    "query_attendance": extract_attendance,
    "query_salary": extract_salary,
    "query_employee_info": extract_employee_info,
}


def _unwrap_tool_payload(result: Dict[str, Any]) -> Dict[str, Any]:
    """
    统一 execute_tool 返回格式与工具函数直接返回格式。
    execute_tool: {status, tool, args, result: {status, result: ...}}
    """
    inner = result.get("result", result)
    if isinstance(inner, dict) and inner.get("status") and "result" in inner:
        return inner
    return result


def extract_variables(tool_name: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """
    从工具执行结果中提取变量
    """
    payload = _unwrap_tool_payload(result)
    extractor = TOOL_EXTRACTORS.get(tool_name)
    if extractor:
        return extractor(payload)

    return {"raw_result": result}


def bind_variables(params: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
    """
    将参数中的变量引用替换为实际值
    """
    if not params:
        return params

    bound_params = {}

    for key, value in params.items():
        if isinstance(value, str) and value.startswith("$"):
            var_name = value[1:]
            actual_value = _get_nested_value(context, var_name)

            if actual_value is not None:
                bound_params[key] = actual_value
            else:
                logger.warning(
                    "variable_binding_missing_variable",
                    extra={"variable_name": var_name, "param_key": key},
                )
                bound_params[key] = value
        else:
            bound_params[key] = value

    return bound_params


def _get_nested_value(context: Dict[str, Any], key: str) -> Any:
    """
    从嵌套的上下文中获取值
    """
    if "." in key:
        parts = key.split(".")
        current = context
        for part in parts:
            if isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current

    return context.get(key)


class VariableTracker:
    """
    变量追踪器
    """

    def __init__(self):
        self._variables: Dict[str, VariableTrace] = {}

    def record(self, task_id: str, tool_name: str, variables: Dict[str, Any]) -> None:
        """
        记录变量提取
        """
        timestamp = datetime.now().isoformat()

        for name, value in variables.items():
            self._variables[name] = VariableTrace(
                name=name,
                value=value,
                source_task=task_id,
                source_tool=tool_name,
                extracted_at=timestamp,
                usage=[],
            )
            logger.debug(
                "variable_tracker_recorded",
                extra={
                    "task_id": task_id,
                    "tool_name": tool_name,
                    "variable_name": name,
                },
            )

    def add_usage(self, var_name: str, task_id: str) -> None:
        """记录变量的使用"""
        if var_name in self._variables:
            if task_id not in self._variables[var_name].usage:
                self._variables[var_name].usage.append(task_id)

    def get(self, name: str) -> Optional[Any]:
        """获取变量值"""
        trace = self._variables.get(name)
        return trace.value if trace else None

    def get_trace(self, name: str) -> Optional[VariableTrace]:
        """获取变量追踪信息"""
        return self._variables.get(name)

    def get_all(self) -> Dict[str, Any]:
        """获取所有变量值"""
        return {name: trace.value for name, trace in self._variables.items()}

    def has(self, name: str) -> bool:
        """检查变量是否存在"""
        return name in self._variables

    def validate_params(self, params: Dict[str, Any]) -> tuple:
        """
        验证参数中的变量引用
        Returns:
            (valid_params, missing_vars)
        """
        valid_params = {}
        missing_vars = []

        for key, value in params.items():
            if isinstance(value, str) and value.startswith("$"):
                var_name = value[1:]
                if self.has(var_name):
                    valid_params[key] = self.get(var_name)
                else:
                    missing_vars.append(var_name)
                    valid_params[key] = value
            else:
                valid_params[key] = value

        return valid_params, missing_vars

    def get_summary(self) -> Dict[str, Any]:
        """获取变量追踪摘要"""
        return {
            "total_variables": len(self._variables),
            "variables": [
                {
                    "name": t.name,
                    "source_task": t.source_task,
                    "source_tool": t.source_tool,
                    "usage_count": len(t.usage),
                }
                for t in self._variables.values()
            ]
        }


class ExecutionContext:
    """
    执行上下文管理器
    """

    def __init__(self):
        self.variables: Dict[str, Any] = {}
        self.task_results: List[Dict[str, Any]] = []
        self.pending_tasks: List[Dict[str, Any]] = []
        self.tracker = VariableTracker()

    def add_result(self, task_id: str, tool_name: str, result: Dict[str, Any]) -> None:
        """
        添加任务执行结果并提取变量
        """
        self.task_results.append({
            "task_id": task_id,
            "tool_name": tool_name,
            "result": result
        })

        extracted = extract_variables(tool_name, result)
        self.tracker.record(task_id, tool_name, extracted)

        for var_name, var_value in extracted.items():
            self.variables[var_name] = var_value

    def get_variable(self, name: str) -> Any:
        """获取变量值"""
        return self.variables.get(name)

    def get_all_variables(self) -> Dict[str, Any]:
        """获取所有变量"""
        return self.variables.copy()

    def bind_params(self, params: Dict[str, Any]) -> tuple:
        """
        绑定参数（带追踪）
        Returns:
            (bound_params, used_variables)
        """
        bound_params = {}
        used_variables = []

        for key, value in params.items():
            if isinstance(value, str) and value.startswith("$"):
                var_name = value[1:]
                actual_value = self.get_variable(var_name)

                if actual_value is not None:
                    bound_params[key] = actual_value
                    used_variables.append(var_name)
                    self.tracker.add_usage(var_name, "current_task")
                else:
                    logger.warning(
                        "execution_context_missing_variable",
                        extra={"variable_name": var_name, "param_key": key},
                    )
                    bound_params[key] = value
            else:
                bound_params[key] = value

        return bound_params, used_variables

    def bind_params_simple(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """简单参数绑定（不带追踪）"""
        return bind_variables(params, self.variables)

    def has_pending_tasks(self) -> bool:
        """是否有待执行的任务"""
        return len(self.pending_tasks) > 0

    def get_next_task(self) -> Optional[Dict[str, Any]]:
        """获取下一个待执行的任务"""
        if self.pending_tasks:
            return self.pending_tasks.pop(0)
        return None

    def add_pending_task(self, task: Dict[str, Any]) -> None:
        """添加待执行任务"""
        self.pending_tasks.append(task)

    def get_tracker_summary(self) -> Dict[str, Any]:
        """获取变量追踪摘要"""
        return self.tracker.get_summary()

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典（用于序列化）"""
        return {
            "variables": self.variables,
            "task_results": self.task_results,
            "pending_tasks": len(self.pending_tasks),
            "tracker_summary": self.get_tracker_summary(),
        }

    def merge(self, other: 'ExecutionContext') -> None:
        """
        合并另一个上下文
        """
        self.variables.update(other.variables)
        self.task_results.extend(other.task_results)
        self.pending_tasks.extend(other.pending_tasks)
