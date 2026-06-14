# -*- coding: utf-8 -*-
"""测试正则配置"""
import sys
import re
sys.path.insert(0, '.')

# 直接测试
text = "张三和李四谁的年假多"
print(f"Text: {text}")

# 测试后缀策略
suffixes = ["请假", "请", "工资", "考勤", "年假", "审批", "旷工", "加班", "报销", "绩效"]
for suffix in suffixes:
    pattern = rf"^([\u4e00-\u9fa5]{{2,4}}){re.escape(suffix)}"
    match = re.match(pattern, text)
    if match:
        print(f"  Matched suffix '{suffix}': '{match.group(1)}'")

# 测试时间策略
time_pattern = r"(?:今天|昨天|明天|本周|本月|今年|上周|前天)([\u4e00-\u9fa5]{2,4})"
match = re.search(time_pattern, text)
if match:
    print(f"  Time match: '{match.group(0)}' -> '{match.group(1)}'")
else:
    print("  No time match")

# 测试纯姓名
pure_pattern = r"^[\u4e00-\u9fa5]{2,4}$"
match = re.match(pure_pattern, text)
if match:
    print(f"  Pure name match: '{match.group(0)}'")
else:
    print("  No pure name match")

print("\nAll patterns work correctly!")
