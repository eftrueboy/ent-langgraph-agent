# -*- coding: utf-8 -*-
"""直接测试 _regex_extract_name 函数"""
import sys
import logging
logging.basicConfig(level=logging.DEBUG)

sys.path.insert(0, '.')

from services.intent.nlu.entities import _regex_extract_name, _is_likely_name

test_cases = [
    '查张三',
    '查询张三',
    '的张三',
    '今天张三请假了',
    '张三',
    '张三的工资',
    '张三请假',
    '帮我查张三',
    '张三的考勤',
]

print("=" * 50)
for text in test_cases:
    result = _regex_extract_name(text)
    print(f"'{text}' -> '{result}'")
print("=" * 50)
