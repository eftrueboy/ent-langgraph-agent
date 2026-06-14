import sqlite3
from typing import Optional, Dict, Any, List
from tools.db_init import DB_PATH


def get_db_connection():
    """获取数据库连接"""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def query_employee_info(name: Optional[str] = None, employee_id: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    查询员工信息
    :param name: 员工姓名（模糊查询）
    :param employee_id: 员工ID（精确查询）
    :return: 员工信息列表
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    if employee_id:
        cursor.execute("SELECT * FROM employees WHERE id = ?", (employee_id,))
    elif name:
        cursor.execute("SELECT * FROM employees WHERE name LIKE ? LIMIT 1", (f"%{name}%",))
    else:
        cursor.execute("SELECT * FROM employees")

    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def query_attendance(
    name: Optional[str] = None,
    date: Optional[str] = None,
    status: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    查询考勤记录
    :param name: 员工姓名（可选）
    :param date: 日期（可选，格式：YYYY-MM-DD）
    :param status: 考勤状态（可选：normal/late/absent/leave）
    :return: 考勤记录列表
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    query = """
        SELECT a.id, e.name, e.department, a.date, a.status
        FROM attendance a
        JOIN employees e ON a.employee_id = e.id
        WHERE 1=1
    """
    params = []

    if name:
        query += " AND e.name LIKE ?"
        params.append(f"%{name}%")

    if date:
        query += " AND a.date = ?"
        params.append(date)

    if status:
        query += " AND a.status = ?"
        params.append(status)

    query += " ORDER BY a.date DESC, e.name ASC"

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    return [dict(row) for row in rows]


def query_salary(name: str) -> Optional[Dict[str, Any]]:
    """
    查询员工薪资
    :param name: 员工姓名
    :return: 薪资信息
    """
    employees = query_employee_info(name=name)
    if employees:
        emp = employees[0]
        return {
            "name": emp["name"],
            "department": emp["department"],
            "position": emp["position"],
            "salary": emp["salary"],
        }
    return None
