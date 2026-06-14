# -*- coding: utf-8 -*-
"""split_query 与 should_skip_split 单测。"""
from services.intent.splitter import split_query
from services.intent.rules_config import should_skip_split
from services.intent.handlers.leave_handler import is_leave_submit_request


def test_split_leave_submit_whole():
    q = "帮我请 3 天年假，从下周一"
    assert split_query(q) == [q]
    assert should_skip_split(q) is True
    assert is_leave_submit_request(q) is True


def test_split_dependent_clause():
    parts = split_query("张三的年假还有多少天，顺便帮提交年假申请")
    assert len(parts) == 2
    assert "张三" in parts[0]
    assert "提交" in parts[1] or "帮" in parts[1]


def test_split_hybrid_comma():
    parts = split_query("张三的工资多少？另外婚假有几天")
    assert len(parts) >= 2


def test_split_question_marks():
    parts = split_query("年假有几天？婚假多少天")
    assert parts == ["年假有几天", "婚假多少天"]


def test_skip_split_process_inquiry():
    assert should_skip_split("我想请假，需要什么流程") is True


def test_no_skip_split_concurrent_tool():
    assert should_skip_split("李四在哪个部门，请假流程是什么") is False
