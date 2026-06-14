# -*- coding: utf-8 -*-
import httpx
import json

transport = httpx.HTTPTransport(local_address='127.0.0.1')

# 测试不同 threshold
thresholds = [0.5, 0.3, 0.2, 0.1]

# 之前失败的用例
test_cases = [
    ('今天张三去了北京', 'name_in_middle'),
    ('今天我和张三去了北京', 'name_with_others'),
    ('查询张三', 'verb+name'),
    ('的张三', 'de+name'),
    ('腾讯的马化腾今天发言了', 'complex'),
    ('张三今天去北京', 'name_start'),
]

print("=== Testing Different Thresholds ===\n")

with httpx.Client(transport=transport, timeout=30) as client:
    for text, note in test_cases:
        print(f"[{note}] {text}")
        for thresh in thresholds:
            r = client.post('http://127.0.0.1:8005/v1/ner',
                json={'text': text, 'labels': ['person'], 'threshold': thresh})
            data = r.json()
            entities = data.get('entities', [])
            if entities:
                for e in entities:
                    print(f"  thresh={thresh}: FOUND '{e['text']}' (score={e['score']:.3f})")
            else:
                print(f"  thresh={thresh}: EMPTY")
        print()
