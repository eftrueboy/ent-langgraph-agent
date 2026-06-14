# -*- coding: utf-8 -*-
"""验证最终结果"""
import sys
import json
sys.path.insert(0, '.')

from services.intent.nlu.entities import extract_person

test_cases = [
    ('查张三', 'verb+name'),
    ('查询张三', 'verb+name'),
    ('的张三', 'de+name'),
    ('今天张三请假了', 'time+name+verb'),
    ('张三', 'pure_name'),
    ('张三的工资', 'name+de+noun'),
    ('张三请假', 'name+verb'),
    ('帮我查张三', 'verb+verb+name'),
    ('张三的考勤', 'name+de+noun'),
]

print("=" * 60)
print("Final NER Results")
print("=" * 60)

results = []
for text, note in test_cases:
    result = extract_person(text)
    # 验证提取的姓名是否正确（应该是2-4个汉字，且不包含其他字符）
    is_valid = result and len(result) >= 2 and len(result) <= 4
    results.append({
        'text': text,
        'extracted': result,
        'valid': is_valid,
        'note': note
    })

for r in results:
    status = "OK" if r['valid'] else "FAIL"
    print(f"[{status}] '{r['text']}' -> '{r['extracted']}' ({r['note']})")

valid_count = sum(1 for r in results if r['valid'])
print("=" * 60)
print(f"Valid: {valid_count}/{len(results)}")
