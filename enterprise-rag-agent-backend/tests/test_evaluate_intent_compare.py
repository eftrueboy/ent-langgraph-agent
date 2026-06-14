# -*- coding: utf-8 -*-
"""evaluate_intent.compare_expected 加固断言。"""
from evaluate_intent import compare_expected, _compare_sub_tasks


def test_missing_fields_exact():
    err = compare_expected(
        {"missing_fields": ["employee_name"], "missing_fields_match": "exact"},
        {"missing_fields": ["employee_name"]},
    )
    assert err == []


def test_missing_fields_exact_fail():
    err = compare_expected(
        {"missing_fields": ["employee_name"], "missing_fields_match": "exact"},
        {"missing_fields": ["employee_name", "start_date"]},
    )
    assert any("exact" in e for e in err)


def test_missing_fields_subset():
    err = compare_expected(
        {"missing_fields": ["employee_name"], "missing_fields_match": "subset"},
        {"missing_fields": ["employee_name", "start_date"]},
    )
    assert err == []


def test_sub_tasks_partial_match():
    err = _compare_sub_tasks(
        [{"task_id": "T1", "route": "tool", "tool_name": "query_salary"}],
        [
            {
                "task_id": "T1",
                "route": "tool",
                "tool_name": "query_salary",
                "query": "张三工资",
            }
        ],
    )
    assert err == []


def test_execution_mode():
    err = compare_expected(
        {"execution_mode": "hybrid"},
        {"execution_mode": "hybrid"},
    )
    assert err == []
