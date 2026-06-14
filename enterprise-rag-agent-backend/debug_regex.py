# -*- coding: utf-8 -*-
"""调试正则提取"""
import re

text = "帮我查张三"

# 测试正则
pattern = r"查([\u4e00-\u9fa5]{2,4})$"
match = re.search(pattern, text)

print(f"Text: {text}")
print(f"Pattern: {pattern}")
print(f"Match: {match}")

if match:
    print(f"Extracted: {match.group(1)}")
