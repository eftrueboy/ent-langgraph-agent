# -*- coding: utf-8 -*-
"""
HR 数据库初始化与示例数据。

- init_database(): 建表 + 员工（INSERT OR IGNORE）+ 首次写入示例业务数据
- reset_sample_data(): 清空请假/考勤/报销示例并恢复为文档基线（手工测试后执行）

命令行:
  python -m tools.db_init
  python -m tools.db_init --reset
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from config import BASE_DIR

logger = logging.getLogger(__name__)

DB_PATH = BASE_DIR / "data" / "hr.db"

EMPLOYEES: List[Tuple] = [
    ("张三", "技术部", "高级工程师", 25000, "2020-03-15", "zhangsan@company.com"),
    ("李四", "人力资源部", "HR专员", 15000, "2021-06-01", "lisi@company.com"),
    ("王五", "财务部", "财务经理", 30000, "2018-09-10", "wangwu@company.com"),
    ("赵六", "市场部", "市场专员", 12000, "2022-01-20", "zhaoliu@company.com"),
    ("孙七", "研发部", "后端工程师", 22000, "2019-11-05", "sunqi@company.com"),
    ("周八", "法务部", "法务专员", 18000, "2020-07-20", "zhouba@company.com"),
    ("吴九", "产品部", "产品经理", 20000, "2021-03-08", "wujiu@company.com"),
]

ATTENDANCE_SEED: List[Tuple[str, str, str]] = [
    ("张三", "2026-05-15", "normal"),
    ("张三", "2026-05-16", "normal"),
    ("张三", "2026-05-17", "late"),
    ("李四", "2026-05-15", "normal"),
    ("李四", "2026-05-17", "normal"),
    ("王五", "2026-05-15", "normal"),
    ("王五", "2026-05-16", "normal"),
    ("赵六", "2026-05-15", "normal"),
    ("赵六", "2026-05-17", "normal"),
    ("孙七", "2026-05-17", "late"),
]

LEAVE_SEED: List[Tuple] = [
    ("张三", "年假", "2026-06-01", "2026-06-03", 3, "pending", "技术主管A", "2026-05-17"),
    ("李四", "病假", "2026-05-16", "2026-05-16", 1, "approved", "HR经理", "2026-05-13"),
    ("王五", "年假", "2026-04-10", "2026-04-12", 3, "approved", "财务总监", "2026-04-08"),
    ("孙七", "事假", "2026-05-20", "2026-05-20", 1, "pending", "研发主管", "2026-05-18"),
]

REIMBURSEMENT_SEED: List[Tuple] = [
    ("李四", "交通费", 80.0, "出差打车", "approved", "HR经理", "2026-05-10"),
    ("赵六", "办公用品", 120.0, "采购文具", "pending", "市场总监", "2026-05-12"),
]


def _employee_ids(cursor: sqlite3.Cursor) -> Dict[str, int]:
    cursor.execute("SELECT id, name FROM employees")
    return {row[1]: row[0] for row in cursor.fetchall()}


def _ensure_reimbursement_table(cursor: sqlite3.Cursor) -> None:
    cursor.execute(
        """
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
        """
    )


def _insert_attendance(cursor: sqlite3.Cursor, ids: Dict[str, int]) -> int:
    n = 0
    for name, date, status in ATTENDANCE_SEED:
        eid = ids.get(name)
        if eid is None:
            continue
        cursor.execute(
            """
            INSERT OR IGNORE INTO attendance (employee_id, date, status)
            VALUES (?, ?, ?)
            """,
            (eid, date, status),
        )
        n += cursor.rowcount
    return n


def _insert_leave(cursor: sqlite3.Cursor, ids: Dict[str, int]) -> int:
    n = 0
    for row in LEAVE_SEED:
        name = row[0]
        eid = ids.get(name)
        if eid is None:
            continue
        cursor.execute(
            """
            INSERT OR IGNORE INTO leave_approvals
            (employee_id, leave_type, start_date, end_date, days, status, approver, request_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (eid,) + row[1:],
        )
        n += cursor.rowcount
    return n


def _insert_reimbursement(cursor: sqlite3.Cursor, ids: Dict[str, int]) -> int:
    n = 0
    for row in REIMBURSEMENT_SEED:
        name = row[0]
        eid = ids.get(name)
        if eid is None:
            continue
        cursor.execute(
            """
            INSERT INTO reimbursement_approvals
            (employee_id, expense_type, amount, description, status, approver, request_date)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (eid,) + row[1:],
        )
        n += 1
    return n


def seed_sample_data(cursor: sqlite3.Cursor, *, force: bool = False) -> None:
    """
    写入示例考勤/请假/报销。
    force=False 时仅在 leave_approvals 为空时写入（避免覆盖手工测试数据）。
    force=True 时先清空业务表再写入（见 reset_sample_data）。
    """
    ids = _employee_ids(cursor)
    if not ids:
        return

    if not force:
        cursor.execute("SELECT COUNT(*) FROM leave_approvals")
        if cursor.fetchone()[0] > 0:
            return

    _insert_attendance(cursor, ids)
    _insert_leave(cursor, ids)
    _ensure_reimbursement_table(cursor)
    cursor.execute("SELECT COUNT(*) FROM reimbursement_approvals")
    if force or cursor.fetchone()[0] == 0:
        if force:
            cursor.execute("DELETE FROM reimbursement_approvals")
        _insert_reimbursement(cursor, ids)


def reset_sample_data(verbose: bool = True) -> None:
    """清空示例业务数据并恢复为基线（员工表保留）。"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM leave_approvals")
        cursor.execute("DELETE FROM attendance")
        _ensure_reimbursement_table(cursor)
        cursor.execute("DELETE FROM reimbursement_approvals")
        conn.commit()

        seed_sample_data(cursor, force=True)
        conn.commit()

        if verbose:
            ids = _employee_ids(cursor)
            logger.info(
                "db_sample_data_reset",
                extra={"db_path": str(DB_PATH), "employee_count": len(ids)},
            )
            for name in ("王五", "赵六", "张三"):
                if name not in ids:
                    continue
                eid = ids[name]
                cursor.execute(
                    """
                    SELECT COALESCE(SUM(days), 0) FROM leave_approvals
                    WHERE employee_id = ? AND leave_type = '年假'
                      AND status IN ('pending', 'approved')
                    """,
                    (eid,),
                )
                used = cursor.fetchone()[0]
                logger.info(
                    "db_sample_leave_balance",
                    extra={"employee_name": name, "used_days": used, "remaining_days": 10 - used},
                )
    finally:
        conn.close()


def init_database(*, reset_sample: bool = False) -> None:
    """初始化 HR 数据库，创建表和示例数据。"""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS employees (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            position TEXT NOT NULL,
            salary INTEGER NOT NULL,
            join_date TEXT NOT NULL,
            email TEXT,
            UNIQUE(name, email)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees (id),
            UNIQUE(employee_id, date)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS leave_approvals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            employee_id INTEGER NOT NULL,
            leave_type TEXT NOT NULL,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            days INTEGER NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            approver TEXT,
            request_date TEXT NOT NULL,
            FOREIGN KEY (employee_id) REFERENCES employees (id),
            UNIQUE(employee_id, leave_type, start_date)
        )
        """
    )

    _ensure_reimbursement_table(cursor)

    cursor.executemany(
        """
        INSERT OR IGNORE INTO employees (name, department, position, salary, join_date, email)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        EMPLOYEES,
    )

    if reset_sample:
        conn.commit()
        conn.close()
        reset_sample_data(verbose=True)
        return

    seed_sample_data(cursor, force=False)
    conn.commit()
    conn.close()

    logger.info("db_initialized", extra={"db_path": str(DB_PATH)})


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="HR 数据库初始化 / 重置示例数据")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="保留员工表，清空并重载请假/考勤/报销示例（手工测试后恢复基线）",
    )
    args = parser.parse_args(argv)
    if args.reset:
        init_database()
        reset_sample_data()
    else:
        init_database()


if __name__ == "__main__":
    main()
