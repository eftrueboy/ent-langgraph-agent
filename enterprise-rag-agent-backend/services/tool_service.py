# -*- coding: utf-8 -*-
"""工具结果格式化（LangGraph call_tool / HYBRID / MULTI_TOOL 使用）。"""
import json
import logging

from tools.tool_router import execute_tool

logger = logging.getLogger(__name__)
logger.debug("tool_service_module_loaded")
logger.debug("tool_service_execute_tool_imported", extra={"execute_tool_repr": repr(execute_tool)[:200]})


def _resolve_person_name(tool_args: dict) -> str:
    from services.slot_schema import get_person_name

    return get_person_name(tool_args) or ""


def _unwrap_execute_result(tool_result: dict):
    """execute_tool 包装 → 业务 payload"""
    inner = tool_result.get("result", tool_result)
    if isinstance(inner, dict) and inner.get("status") and "result" in inner:
        return inner.get("result"), inner
    return inner, tool_result


def compose_tool_answer(query: str, pairs: list) -> str:
    """
    按用户问题合并多工具结果，去冗余、避免重复字段。
    pairs: [(tool_call dict, tool_result dict), ...]
    """
    if not pairs:
        return "未查询到相关业务数据。"

    tools = {tc["tool"]: (tc, tr) for tc, tr in pairs}
    name = ""
    for tc, _ in pairs:
        name = _resolve_person_name(tc.get("args", {}))
        if name:
            break

    if "query_employee_info" in tools and "query_attendance" in tools:
        tc_emp, tr_emp = tools["query_employee_info"]
        _, tr_att = tools["query_attendance"]
        emp_list = tr_emp.get("result", [])
        if isinstance(emp_list, dict):
            emp_list = [emp_list]
        emp = emp_list[0] if emp_list else {}
        display_name = emp.get("name") or name or "该员工"

        lines = [f"【{display_name}】"]
        if any(k in query for k in ("部门", "哪个部门")):
            lines.append(f"- 所属部门：{emp.get('department', '未知')}")
        if any(k in query for k in ("职位", "岗位")):
            lines.append(f"- 职位：{emp.get('position', '未知')}")
        if "考勤" in query:
            att_payload, _ = _unwrap_execute_result(tr_att)
            records = att_payload if isinstance(att_payload, list) else [att_payload]
            records = [
                r for r in records
                if not display_name or r.get("name") == display_name
            ]
            if records:
                lines.append("- 考勤记录：")
                status_map = {
                    "normal": "正常",
                    "late": "迟到",
                    "absent": "缺勤",
                    "leave": "请假",
                }
                for rec in records[:5]:
                    st = status_map.get(rec.get("status", ""), rec.get("status", "未知"))
                    lines.append(f"  · {rec.get('date', '未知')}：{st}")
            else:
                lines.append("- 考勤记录：暂无记录")
        if len(lines) == 1:
            lines.append(f"- 所属部门：{emp.get('department', '未知')}")
        return "\n".join(lines)

    if "query_leave_balance" in tools and "submit_leave_approval" in tools:
        tc_bal, tr_bal = tools["query_leave_balance"]
        tc_sub, tr_sub = tools["submit_leave_approval"]
        parts = [
            generate_fallback_summary(tc_bal, tr_bal).strip(),
            generate_fallback_summary(tc_sub, tr_sub).strip(),
        ]
        return "\n\n".join(p for p in parts if p)

    if "query_leave_balance" in tools and any(
        k in query for k in ("提交", "申请", "请假")
    ):
        tc_bal, tr_bal = tools["query_leave_balance"]
        return generate_fallback_summary(tc_bal, tr_bal).strip()

    return "\n\n".join(
        generate_fallback_summary(tc, tr).strip() for tc, tr in pairs
    )


def generate_fallback_summary(tool_call: dict, tool_result: dict) -> str:
    """
    工具结果格式化（工业级方案：直接展示结构化结果）
    """
    tool_name = tool_call.get("tool", "")
    tool_args = tool_call.get("args", {})

    if tool_result.get("status") == "error":
        labels = {
            "query_attendance": "考勤查询",
            "get_approval_status": "请假记录查询",
            "query_salary": "薪资查询",
            "query_employee_info": "员工信息查询",
            "query_leave_balance": "年假余额查询",
            "submit_leave_approval": "请假申请",
            "submit_reimbursement": "报销申请",
        }
        title = labels.get(tool_name, "查询")
        return f"【{title}】\n❌ {tool_result.get('message', '查询失败')}\n"

    result = tool_result.get("result", [])
    query_name = _resolve_person_name(tool_args)

    if tool_name == "query_leave_balance":
        payload, wrapper = _unwrap_execute_result(tool_result)
        if wrapper.get("status") == "error":
            return f"【年假余额查询】\n❌ {wrapper.get('message', '查询失败')}\n"
        rows = payload if isinstance(payload, list) else []
        annual = next((r for r in rows if r.get("leave_type") == "年假"), None)
        if not annual:
            return f"【年假余额查询】\n未查询到「{query_name or '该员工'}」的年假余额。\n"
        remaining = annual.get("remaining", 0)
        total = annual.get("days", 0)
        used = annual.get("used", 0)
        who = query_name or "该员工"
        return (
            f"【年假余额查询】\n"
            f"{who} 的年假剩余 {remaining} 天（总额 {total} 天，已用 {used} 天）。\n"
        )

    if tool_name == "query_employee_info":
        if not result or (isinstance(result, list) and len(result) == 0):
            return f"【员工信息查询结果】\n未查询到员工「{query_name}」的记录，请确认姓名是否正确。\n"
        emp = result[0] if isinstance(result, list) else result
        summary = f"【员工信息查询结果】\n"
        summary += f"姓名：{emp.get('name', '未知')}\n"
        summary += f"部门：{emp.get('department', '未知')}\n"
        summary += f"职位：{emp.get('position', '未知')}\n"
        summary += f"薪资：{emp.get('salary', '未知')}\n"
        summary += f"入职日期：{emp.get('join_date', '未知')}\n"
        summary += f"邮箱：{emp.get('email', '未知')}\n"
        return summary

    if tool_name == "query_attendance":
        tool_args = tool_call.get("args", {})
        query_date = tool_args.get("date")
        query_status = tool_args.get("status")
        status_text = {
            "normal": "正常",
            "late": "迟到",
            "absent": "缺勤",
            "leave": "请假",
        }
        if query_date and not query_name:
            records = result if isinstance(result, list) else []
            if query_status:
                records = [r for r in records if r.get("status") == query_status]
            label = status_text.get(query_status, "考勤异常") if query_status else "考勤"
            if not records:
                return (
                    f"【考勤汇总】\n"
                    f"{query_date} 无{label}记录。\n"
                )
            lines = [f"【考勤汇总】", f"{query_date} {label}人员："]
            for rec in records[:20]:
                name = rec.get("name", "未知")
                dept = rec.get("department", "")
                st = status_text.get(rec.get("status", ""), rec.get("status", "未知"))
                if dept:
                    lines.append(f"- {name}（{dept}）— {st}")
                else:
                    lines.append(f"- {name} — {st}")
            return "\n".join(lines) + "\n"

        filtered_result = result
        if query_name and isinstance(result, list):
            filtered_result = [rec for rec in result if rec.get('name') == query_name]

        if not filtered_result or (isinstance(filtered_result, list) and len(filtered_result) == 0):
            return f"【考勤记录查询结果】\n未查询到员工「{query_name}」的考勤记录。\n"

        summary = f"【考勤记录查询结果】\n"
        records = filtered_result if isinstance(filtered_result, list) else [filtered_result]
        displayed_names = set()

        for idx, rec in enumerate(records[:10], 1):
            name = rec.get('name', query_name or '未知')
            date = rec.get('date', '未知')
            status = rec.get('status', '未知')
            status_text = {"normal": "正常", "late": "迟到", "absent": "缺勤", "leave": "请假"}.get(status, status)
            name_display = name if name not in displayed_names else "(续)"
            displayed_names.add(name)
            dept = rec.get('department', '')
            if dept and name == query_name:
                summary += f"{idx}. {name} | {dept} | {date} | {status_text}\n"
            else:
                summary += f"{idx}. {name_display} | {date} | {status_text}\n"

        if len(records) > 10:
            summary += f"...（共 {len(records)} 条记录）\n"
        return summary

    if tool_name == "query_salary":
        if not result:
            return f"【薪资查询结果】\n未查询到员工「{query_name}」的薪资记录。\n"
        emp = result
        summary = f"【薪资查询结果】\n"
        summary += f"姓名：{emp.get('name', '未知')}\n"
        summary += f"部门：{emp.get('department', '未知')}\n"
        summary += f"职位：{emp.get('position', '未知')}\n"
        summary += f"薪资：{emp.get('salary', '未知')}\n"
        return summary

    if tool_name == "get_approval_status":
        if not result or (isinstance(result, list) and len(result) == 0):
            query_name = tool_args.get("employee_name", "该员工")
            return f"【{query_name}的请假申请记录】\n\n经查询，{query_name}近期没有请假申请记录。\n\n💡 如需了解请假政策，可查看员工手册或咨询人力资源部。\n"

        records = result if isinstance(result, list) else [result]
        status_map = {
            "pending": "⏳ 待审批",
            "approved": "✅ 已通过",
            "rejected": "❌ 已拒绝",
        }

        query_name = tool_args.get("employee_name", "")
        summary = f"【{query_name}的请假申请记录】\n\n"

        for idx, rec in enumerate(records, 1):
            status = rec.get('status', '未知')
            status_text = status_map.get(status, status)
            leave_type = rec.get('leave_type', '请假')

            summary += f"📋 申请单号：#{rec.get('id', '?')}\n"
            summary += f"   请假类型：{leave_type}\n"
            summary += f"   请假时间：{rec.get('start_date', '?')} ~ {rec.get('end_date', '?')} ({rec.get('days', '?')}天)\n"
            summary += f"   审批状态：{status_text}\n"
            if rec.get('approver'):
                summary += f"   审批人：{rec.get('approver')}\n"
            summary += "\n"

        return summary

    if tool_name == "submit_leave_approval":
        inner_result = tool_result.get("result", {})
        inner_status = inner_result.get("status", tool_result.get("status", ""))

        if inner_status == "success":
            msg = inner_result
            summary = f"【请假申请提交成功】\n\n"
            summary += f"✅ 员工：{msg.get('employee', '未知')}\n"
            summary += f"📅 请假类型：{msg.get('leave_type', '未知')}\n"
            summary += f"📆 天数：{msg.get('days', '未知')} 天\n"
            summary += f"⏳ 当前状态：{msg.get('current_status', 'pending')}（待审批）\n"
            summary += f"👤 审批人：{msg.get('approver', '未知')}\n"
            summary += f"🔖 申请单号：#{msg.get('approval_id', '未知')}\n"
            return summary
        else:
            return f"【请假申请提交失败】\n❌ {inner_result.get('message', tool_result.get('message', '未知错误'))}\n"

    if tool_name == "submit_reimbursement":
        inner_result = tool_result.get("result", {})
        inner_status = inner_result.get("status", tool_result.get("status", ""))
        if inner_status == "success":
            msg = inner_result
            summary = "【报销申请提交成功】\n\n"
            summary += f"✅ 员工：{msg.get('employee', '未知')}\n"
            summary += f"📋 费用类型：{msg.get('expense_type', '未知')}\n"
            summary += f"💰 金额：{msg.get('amount', '未知')} 元\n"
            summary += f"⏳ 当前状态：{msg.get('current_status', 'pending')}（待审批）\n"
            summary += f"👤 审批人：{msg.get('approver', '未知')}\n"
            summary += f"🔖 申请单号：#{msg.get('approval_id', '未知')}\n"
            return summary
        return (
            f"【报销申请提交失败】\n❌ "
            f"{inner_result.get('message', tool_result.get('message', '未知错误'))}\n"
        )

    if not result or (isinstance(result, list) and len(result) == 0):
        return f"【{tool_name}查询结果】\n未查询到相关记录。\n"
    return f"【工具执行结果】\n{json.dumps(result, ensure_ascii=False, indent=2)}\n"
