# -*- coding: utf-8 -*-
"""Debug regex patterns - more tests"""
import re

test_cases = [
    "今天张三请假了",
    "张三和李四谁的年假多",
    "查张三",
    "的张三",
    "张三的工资",
]

# 测试不同的模式
print("=" * 50)
print("Testing '的张三':")
text = "的张三"
# 检查是否以"的"开头
print(f"  startswith('的'): {text.startswith('的')}")
# 检查正则
pattern = r"的([\u4e00-\u9fa5]{2,4})"
match = re.match(pattern, text)
print(f"  regex match: {match}")
if match:
    print(f"  matched: '{match.group(1)}'")

print("\n" + "=" * 50)
print("Testing '张三请假':")
text = "张三请假"
for length in [2, 3, 4]:
    pattern = rf"^([\u4e00-\u9fa5]{{{length}}})(?:的)?(?:请假|请|工资|考勤|年假|审批|旷工)"
    match = re.match(pattern, text)
    if match:
        print(f"  length={length}: matched '{match.group(1)}'")
    else:
        print(f"  length={length}: no match")

print("\n" + "=" * 50)
print("Testing '张三的工资':")
text = "张三的工资"
for length in [2, 3, 4]:
    pattern = rf"^([\u4e00-\u9fa5]{{{length}}})(?:的)?(?:请假|请|工资|考勤|年假|审批|旷工)"
    match = re.match(pattern, text)
    if match:
        print(f"  length={length}: matched '{match.group(1)}'")
    else:
        print(f"  length={length}: no match")

print("\n" + "=" * 50)
print("Testing '今天张三请假了':")
text = "今天张三请假了"
# 时间模式
time_pattern = r"(?:今天|昨天|明天|本周|本月|今年|上周)([\u4e00-\u9fa5]{2,4})"
match = re.search(time_pattern, text)
if match:
    print(f"  time pattern matched: '{match.group(0)}' -> '{match.group(1)}'")
else:
    print(f"  time pattern: no match")
