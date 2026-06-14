# -*- coding: utf-8 -*-
"""
Handler 模式测试。

验证：
1. LeaveHandler 和 ReimburseHandler 基本功能
2. 注册器模式
3. 与现有代码的兼容性
"""
from __future__ import annotations

import sys
from pathlib import Path

# 添加项目根目录到路径
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from services.intent.handlers import (
    get_handler,
    HANDLER_REGISTRY,
    is_write_tool,
    TOOL_SUBMIT_LEAVE,
    TOOL_SUBMIT_REIMBURSE,
)
from services.intent.handlers.leave_handler import LeaveHandler
from services.intent.handlers.reimburse_handler import ReimburseHandler


def test_handler_registry():
    """测试注册器基本功能。"""
    print("=== 测试注册器 ===")

    # 初始化
    HANDLER_REGISTRY._init_handlers()

    # 检查注册的工具
    print(f"已注册工具: {HANDLER_REGISTRY.tool_names}")
    print(f"写操作工具: {HANDLER_REGISTRY.write_tool_names}")

    assert "submit_leave_approval" in HANDLER_REGISTRY.tool_names
    assert "submit_reimbursement" in HANDLER_REGISTRY.tool_names
    print("✓ 注册器初始化成功")


def test_leave_handler():
    """测试 LeaveHandler。"""
    print("\n=== 测试 LeaveHandler ===")

    handler = get_handler(TOOL_SUBMIT_LEAVE)
    assert handler is not None, "LeaveHandler 未注册"
    assert isinstance(handler, LeaveHandler), f"类型错误: {type(handler)}"
    print(f"Handler: {handler}")
    print(f"必填槽位: {handler.required_slots}")

    # 测试参数解析
    test_cases = [
        ("帮我请3天年假", {"days": 3, "leave_type": "年假"}),
        ("请5天事假", {"days": 5, "leave_type": "事假"}),
        ("申请2天婚假", {"days": 2, "leave_type": "婚假"}),
    ]

    for query, expected in test_cases:
        params = handler.parse_params(query)
        print(f"  查询: {query}")
        print(f"  解析: {params}")
        for key, val in expected.items():
            assert params.get(key) == val, f"{key}: {params.get(key)} != {val}"
        print(f"  ✓ 解析正确")

    # 测试缺失字段计算
    params = {"days": 3, "leave_type": "年假"}
    missing = handler.missing_fields(params)
    print(f"  部分参数 {params} 的缺失: {missing}")
    assert "employee_name" in missing or "name" in missing, "应该缺少姓名"
    assert "start_date" in missing, "应该缺少开始日期"

    # 测试追问话术
    question = handler.clarification_question(["employee_name"])
    print(f"  姓名追问: {question}")
    assert "姓名" in question

    question = handler.clarification_question(["leave_type"])
    print(f"  类型追问: {question}")
    assert "假" in question

    print("✓ LeaveHandler 测试通过")


def test_reimburse_handler():
    """测试 ReimburseHandler。"""
    print("\n=== 测试 ReimburseHandler ===")

    handler = get_handler(TOOL_SUBMIT_REIMBURSE)
    assert handler is not None, "ReimburseHandler 未注册"
    assert isinstance(handler, ReimburseHandler), f"类型错误: {type(handler)}"
    print(f"Handler: {handler}")
    print(f"必填槽位: {handler.required_slots}")

    # 测试参数解析
    test_cases = [
        ("报销500元差旅费", {"amount": 500.0, "expense_type": "差旅费"}),
        ("提交300元交通费", {"amount": 300.0, "expense_type": "交通费"}),
        ("报销200块餐费", {"amount": 200.0, "expense_type": "餐费"}),
    ]

    for query, expected in test_cases:
        params = handler.parse_params(query)
        print(f"  查询: {query}")
        print(f"  解析: {params}")
        for key, val in expected.items():
            assert params.get(key) == val, f"{key}: {params.get(key)} != {val}"
        print(f"  ✓ 解析正确")

    # 测试缺失字段计算（姓名优先追问）
    params = {"amount": 500.0}
    missing = handler.missing_fields(params)
    print(f"  部分参数 {params} 的缺失: {missing}")
    assert "employee_name" in missing or "name" in missing, "姓名优先级最高，应该优先缺少"

    # 测试只缺少费用类型（姓名已提供）
    params = {"amount": 500.0, "name": "张三"}
    missing = handler.missing_fields(params)
    print(f"  有姓名时 {params} 的缺失: {missing}")
    assert "expense_type" in missing, "应该缺少费用类型"

    # 测试追问话术
    question = handler.clarification_question(["expense_type"])
    print(f"  类型追问: {question}")
    assert "费用类型" in question or "报销" in question

    print("✓ ReimburseHandler 测试通过")


def test_is_write_tool():
    """测试 is_write_tool 判断。"""
    print("\n=== 测试 is_write_tool ===")

    assert is_write_tool("submit_leave_approval") == True
    assert is_write_tool("submit_reimbursement") == True
    assert is_write_tool("query_employee_info") == False
    assert is_write_tool("SEARCH") == False
    print("✓ is_write_tool 测试通过")


def test_merge_slots():
    """测试槽位合并功能。"""
    print("\n=== 测试槽位合并 ===")

    handler = get_handler(TOOL_SUBMIT_LEAVE)
    assert handler is not None

    # 测试多轮槽位合并
    current = {"days": 3, "leave_type": "年假"}
    query = "下周一开始"
    merged = handler.merge_slot_from_reply(current, query)

    print(f"  当前: {current}")
    print(f"  新输入: {query}")
    print(f"  合并后: {merged}")

    assert merged.get("days") == 3, "天数应该保留"
    assert merged.get("leave_type") == "年假", "类型应该保留"
    assert "start_date" in merged, "应该解析出开始日期"

    print("✓ 槽位合并测试通过")


def test_validate():
    """测试参数验证。"""
    print("\n=== 测试参数验证 ===")

    leave_handler = get_handler(TOOL_SUBMIT_LEAVE)
    assert leave_handler is not None

    # 不完整参数
    incomplete = {"days": 3}
    assert leave_handler.validate(incomplete) == False, "缺少姓名应该无效"
    print("  ✓ 不完整参数验证失败")

    # 完整参数
    complete = {
        "name": "张三",
        "days": 3,
        "leave_type": "年假",
        "start_date": "2024-01-15"
    }
    assert leave_handler.validate(complete) == True, "完整参数应该有效"
    print("  ✓ 完整参数验证成功")

    print("✓ 参数验证测试通过")


def main():
    """运行所有测试。"""
    print("=" * 60)
    print("Handler 模式测试")
    print("=" * 60)

    try:
        test_handler_registry()
        test_leave_handler()
        test_reimburse_handler()
        test_is_write_tool()
        test_merge_slots()
        test_validate()

        print("\n" + "=" * 60)
        print("所有测试通过! ✓")
        print("=" * 60)
        return 0
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
