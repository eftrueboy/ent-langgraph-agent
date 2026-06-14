# -*- coding: utf-8 -*-
"""测试 NER 混合策略改进效果"""
import sys
sys.path.insert(0, '.')

from services.intent.nlu.entities import extract_person

# 测试用例
test_cases = [
    # 之前 GLiNER 失败的场景
    ('查张三', 'verb+name (句尾)'),
    ('查询张三', 'verb+name (句尾)'),
    ('的张三', 'de+name'),
    ('今天张三请假了', 'time+name+verb'),
    
    # 之前成功的场景（确保没退化）
    ('张三', 'pure_name'),
    ('张三的工资', 'name+de+noun'),
    ('张三请假', 'name+verb'),
    
    # 边界情况
    ('帮我查张三', 'verb+verb+name'),
    ('张三的考勤', 'name+de+noun'),
]

print("=" * 60)
print("Testing NER Hybrid Strategy (GLiNER + Regex Fallback)")
print("=" * 60)

success = 0
for text, note in test_cases:
    result = extract_person(text)
    status = "OK" if result else "FAIL"
    if result:
        success += 1
    print(f"\n[{status}] '{text}' ({note})")
    if result:
        print(f"      -> Extracted: '{result}'")
    else:
        print(f"      -> Not extracted")

print("\n" + "=" * 60)
print(f"Summary: {success}/{len(test_cases)} recognized")
print("=" * 60)
