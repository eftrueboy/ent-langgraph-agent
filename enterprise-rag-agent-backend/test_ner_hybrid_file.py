# -*- coding: utf-8 -*-
"""测试 NER 混合策略改进效果 - 输出到文件"""
import sys
import json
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

results = []
for text, note in test_cases:
    result = extract_person(text)
    results.append({
        'text': text,
        'note': note,
        'extracted': result,
        'success': result is not None
    })

with open('ner_hybrid_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

success = sum(1 for r in results if r['success'])
print(f"Results saved. Success: {success}/{len(results)}")
