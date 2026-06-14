# -*- coding: utf-8 -*-
import httpx
import json

transport = httpx.HTTPTransport(local_address='127.0.0.1')

# 之前失败的测试用例
test_cases = [
    ('张三', 'pure_name'),
    ('张三的工资', 'name+de+noun'),
    ('今天张三去了北京', 'name_in_middle'),
    ('今天我和张三去了北京', 'name_with_others'),
    ('查询张三', 'verb+name'),
    ('的张三', 'de+name'),
    ('腾讯的马化腾今天发言了', 'complex_sentence'),
]

results = []
with httpx.Client(transport=transport, timeout=30) as client:
    for text, note in test_cases:
        try:
            r = client.post('http://127.0.0.1:8005/v1/ner',
                json={'text': text, 'labels': ['person'], 'threshold': 0.3})
            data = r.json()
            entities = data.get('entities', [])
            results.append({
                'note': note,
                'text': text,
                'entities': entities,
                'found': len(entities) > 0
            })
        except Exception as e:
            results.append({
                'note': note,
                'text': text,
                'error': str(e)
            })

with open('gliner_multi_test.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("=== GLiNER Multi v2.1 Test Results ===\n")
for r in results:
    print(f"[{r['note']}] {r['text']}")
    if 'entities' in r:
        if r['entities']:
            for e in r['entities']:
                print(f"  FOUND: {e['text']} (score: {e['score']:.3f}, label: {e['label']})")
        else:
            print("  EMPTY")
    elif 'error' in r:
        print(f"  ERROR: {r['error']}")
    print()
