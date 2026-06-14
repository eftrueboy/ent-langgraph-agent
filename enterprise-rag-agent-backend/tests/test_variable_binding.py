# -*- coding: utf-8 -*-
"""变量绑定 + 追踪测试"""
import sys
sys.stdout.reconfigure(encoding='utf-8')

from services.variable_binding import (
    ExecutionContext,
    VariableTracker,
    bind_variables,
    extract_variables,
)

print("=" * 70)
print("变量绑定测试")
print("=" * 70)

# 测试 1: 基本变量绑定
print("\n【测试 1】基本变量绑定")
params = {"days": "$remaining_days", "leave_type": "年假"}
context = {"remaining_days": 5, "total_annual_leave": 10}
result = bind_variables(params, context)
print(f"输入参数: {params}")
print(f"上下文: {context}")
print(f"绑定结果: {result}")
assert result["days"] == 5, "days 应该被替换为 5"
assert result["leave_type"] == "年假", "leave_type 应该保持不变"
print("✓ 通过")

# 测试 2: 嵌套变量
print("\n【测试 2】嵌套变量绑定")
params = {"detail": "$leave_balance.年假"}
context = {"leave_balance": {"年假": {"total": 10, "remaining": 5}}}
result = bind_variables(params, context)
print(f"输入参数: {params}")
print(f"绑定结果: {result}")
assert result["detail"] == {"total": 10, "remaining": 5}
print("✓ 通过")

# 测试 3: 变量提取
print("\n【测试 3】变量提取")
leave_result = {
    "status": "success",
    "result": [
        {"leave_type": "年假", "days": 10, "used": 3},
        {"leave_type": "病假", "days": 5, "used": 1}
    ]
}
variables = extract_variables("query_leave_balance", leave_result)
print(f"年假结果: {leave_result}")
print(f"提取变量: {variables}")
assert variables["remaining_days"] == 7, "年假剩余应该是 7"
assert variables["total_annual_leave"] == 10, "年假总额应该是 10"
assert "leave_balance" in variables
print("✓ 通过")

# 测试 4: 变量追踪器
print("\n【测试 4】变量追踪器")
tracker = VariableTracker()

# 记录变量
tracker.record("T1", "query_leave_balance", {
    "remaining_days": 7,
    "total_annual_leave": 10,
})
tracker.record("T2", "query_attendance", {
    "attendance_status": "正常",
})

# 记录使用
tracker.add_usage("remaining_days", "T3")

# 获取追踪摘要
summary = tracker.get_summary()
print(f"变量摘要: {summary}")
assert summary["total_variables"] == 3, "应该有 3 个变量"
print("✓ 通过")

# 测试 5: ExecutionContext
print("\n【测试 5】ExecutionContext")
ctx = ExecutionContext()

# 添加任务结果
ctx.add_result("T1", "query_leave_balance", leave_result)
print(f"当前变量: {ctx.get_all_variables()}")

# 绑定参数
params = {"days": "$remaining_days", "leave_type": "年假"}
bound, used = ctx.bind_params(params)
print(f"绑定参数: {bound}")
print(f"使用变量: {used}")
assert bound["days"] == 7
assert "remaining_days" in used
print("✓ 通过")

# 追踪摘要
print(f"追踪摘要: {ctx.get_tracker_summary()}")

print("\n" + "=" * 70)
print("All tests passed!")
