# -*- coding: utf-8 -*-
import httpx
import json

transport = httpx.HTTPTransport(local_address='127.0.0.1')

# 企业场景常见查询
test_cases = [
    # 句首人名 - 应该都能识别
    ('张三', 'pure'),
    ('张三请假', 'name_verb'),
    ('张三工资', 'name_noun'),
    ('张三的工资', 'name_de_noun'),
    ('张三请假申请', 'name_verb_noun'),
    ('张三的考勤', 'name_de_noun2'),
    ('张三的年假', 'name_de_noun3'),
    
    # 查询语句
    ('查张三', 'verb_name'),
    ('查张三的', 'verb_name_de'),
    ('看看张三', 'verb_name'),
    ('帮我查张三', 'verb_verb_name'),
    
    # 句子中间
    ('今天张三请假了', 'time_name_verb'),
    ('我想查张三的', 'I_want_name'),
]

results = []
with httpx.Client(transport=transport, timeout=30) as client:
    for text, note in test_cases:
        r = client.post('http://127.0.0.1:8005/v1/ner',
            json={'text': text, 'labels': ['person'], 'threshold': 0.3})
        data = r.json()
        entities = data.get('entities', [])
        results.append({
            'note': note,
            'text': text,
            'entities': entities,
        })

with open('gliner_enterprise_test.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("=== Enterprise Scenario Test Results ===\n")
success = 0
total = len(results)
for r in results:
    status = "OK" if r['entities'] else "EMPTY"
    if r['entities']:
        success += 1
    print(f"[{status:5}] {r['text']}")
    for e in r['entities']:
        print(f"       -> '{e['text']}' (score={e['score']:.3f})")

print(f"\n=== Summary: {success}/{total} recognized ===")
