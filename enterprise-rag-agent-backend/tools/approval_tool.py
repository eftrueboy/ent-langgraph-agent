import logging
import sqlite3
from datetime import datetime
from typing import Dict, Any, List, Optional

from tools.db_init import DB_PATH
from tools.sqlite_tool import query_employee_info

logger = logging.getLogger(__name__)


def get_db_connection():
    """获取数据库连接"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def submit_leave_approval(
    employee_name: str,
    leave_type: str,
    start_date: str,
    end_date: str
) -> Dict[str, Any]:
    """
    提交请假审批
    """
    employees = query_employee_info(name=employee_name)
    if not employees:
        return {"status": "error", "message": f"未找到员工: {employee_name}"}

    employee = employees[0]
    employee_id = employee["id"]

    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    days = (end - start).days + 1

    approver_map = {
        "技术部": "技术主管A",
        "人力资源部": "HR经理",
        "财务部": "财务总监",
        "市场部": "市场总监"
    }
    approver = approver_map.get(employee["department"], "主管A")

    conn = get_db_connection()
    cursor = conn.cursor()

    try:
        cursor.execute('''
            INSERT INTO leave_approvals
            (employee_id, leave_type, start_date, end_date, days, status, approver, request_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            employee_id, leave_type, start_date, end_date, days,
            "pending", approver, datetime.now().strftime("%Y-%m-%d")
        ))

        approval_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return {
            "status": "success",
            "message": "请假申请已提交",
            "approval_id": approval_id,
            "employee": employee["name"],
            "leave_type": leave_type,
            "days": days,
            "approver": approver,
            "current_status": "pending"
        }
    except sqlite3.IntegrityError as e:
        conn.close()
        existing = get_approval_status(employee_name=employee_name)
        pending = [r for r in existing if r.get('status') == 'pending' and r.get('leave_type') == leave_type]
        if pending:
            return {
                "status": "error",
                "message": f"您已经提交过 {start_date} 开始的 {leave_type} 申请，当前状态为「待审批」，请勿重复提交。"
            }
        return {
            "status": "error",
            "message": f"系统检测到重复申请，请修改请假日期后重试。"
        }
    except (sqlite3.Error, OSError, ValueError) as e:
        conn.close()
        return {
            "status": "error",
            "message": f"提交失败: {str(e)}"
        }


def get_approval_status(approval_id: Optional[int] = None, employee_name: Optional[str] = None) -> List[Dict[str, Any]]:
    """
    查询审批状态
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    query = '''
        SELECT la.id, e.name, e.department, la.leave_type,
               la.start_date, la.end_date, la.days, la.status,
               la.approver, la.request_date
        FROM leave_approvals la
        JOIN employees e ON la.employee_id = e.id
        WHERE 1=1
    '''
    params = []

    if approval_id:
        query += " AND la.id = ?"
        params.append(approval_id)

    if employee_name:
        query += " AND e.name LIKE ?"
        params.append(f"%{employee_name}%")

    query += " ORDER BY la.id DESC"

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def approve_approval(approval_id: int, approver: str, decision: str = "approved") -> Dict[str, Any]:
    """
    审批（通过/拒绝）
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM leave_approvals WHERE id = ?", (approval_id,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        return {"status": "error", "message": f"未找到审批记录: {approval_id}"}

    cursor.execute('''
        UPDATE leave_approvals
        SET status = ?
        WHERE id = ?
    ''', (decision, approval_id))

    conn.commit()
    conn.close()

    return {
        "status": "success",
        "message": f"审批已{decision}",
        "approval_id": approval_id,
        "status": decision
    }


def query_leave_balance(employee_name: Optional[str] = None) -> Dict[str, Any]:
    """
    查询员工年假余额（支持 Variable Binding）
    """
    DEFAULT_ANNUAL_LEAVE = 10
    DEFAULT_SICK_LEAVE = 3

    if employee_name:
        employees = query_employee_info(name=employee_name)
        if not employees:
            return {"status": "error", "message": f"未找到员工: {employee_name}"}
        employee = employees[0]
    else:
        employee = None

    conn = get_db_connection()
    cursor = conn.cursor()

    if employee:
        cursor.execute("SELECT id FROM employees WHERE name LIKE ?", (f"%{employee_name}%",))
        row = cursor.fetchone()
        if row:
            employee_id = row[0]
        else:
            conn.close()
            return {"status": "error", "message": f"未找到员工: {employee_name}"}
    else:
        conn.close()
        return {"status": "error", "message": "缺少必填参数: employee_name"}

    cursor.execute('''
        SELECT leave_type, SUM(days) as used_days
        FROM leave_approvals
        WHERE employee_id = ? AND status IN ('pending', 'approved')
        GROUP BY leave_type
    ''', (employee_id,))
    used_rows = cursor.fetchall()
    conn.close()

    used_map = {}
    for row in used_rows:
        used_map[row[0]] = row[1]

    result = {
        "status": "success",
        "result": [
            {
                "leave_type": "年假",
                "days": DEFAULT_ANNUAL_LEAVE,
                "used": used_map.get("年假", 0),
                "remaining": DEFAULT_ANNUAL_LEAVE - used_map.get("年假", 0)
            },
            {
                "leave_type": "病假",
                "days": DEFAULT_SICK_LEAVE,
                "used": used_map.get("病假", 0),
                "remaining": DEFAULT_SICK_LEAVE - used_map.get("病假", 0)
            },
            {
                "leave_type": "事假",
                "days": 0,
                "used": used_map.get("事假", 0),
                "remaining": -1
            },
        ]
    }

    return result


def submit_reimbursement(
    employee_name: str,
    expense_type: str,
    amount: float,
    description: str = "",
) -> Dict[str, Any]:
    """
    提交费用报销申请
    """
    employees = query_employee_info(name=employee_name)
    if not employees:
        return {"status": "error", "message": f"未找到员工: {employee_name}"}

    employee = employees[0]
    employee_id = employee["id"]

    approver_map = {
        "技术部": "技术主管A",
        "人力资源部": "HR经理",
        "财务部": "财务总监",
        "市场部": "市场总监",
    }
    approver = approver_map.get(employee["department"], "财务总监")

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            '''
            CREATE TABLE IF NOT EXISTS reimbursement_approvals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                employee_id INTEGER NOT NULL,
                expense_type TEXT NOT NULL,
                amount REAL NOT NULL,
                description TEXT,
                status TEXT NOT NULL DEFAULT 'pending',
                approver TEXT,
                request_date TEXT NOT NULL,
                FOREIGN KEY (employee_id) REFERENCES employees (id)
            )
            '''
        )
        cursor.execute(
            '''
            INSERT INTO reimbursement_approvals
            (employee_id, expense_type, amount, description, status, approver, request_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ''',
            (
                employee_id,
                expense_type,
                float(amount),
                description or "",
                "pending",
                approver,
                datetime.now().strftime("%Y-%m-%d"),
            ),
        )
        approval_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return {
            "status": "success",
            "message": "报销申请已提交",
            "approval_id": approval_id,
            "employee": employee["name"],
            "expense_type": expense_type,
            "amount": float(amount),
            "approver": approver,
            "current_status": "pending",
        }
    except (sqlite3.Error, OSError, ValueError) as e:
        conn.close()
        return {"status": "error", "message": f"提交失败: {str(e)}"}
