# -*- coding: utf-8 -*-
"""测试 NER 缓存功能"""
import sys
import time
sys.path.insert(0, '.')

from services.intent.nlu.ner_mesh import extract_person_mesh, get_ner_stats, clear_ner_cache
from services.intent.nlu.ner_cache import get_cache_stats

print("=" * 60)
print("Testing NER Cache Functionality")
print("=" * 60)

# 清空缓存
clear_ner_cache()
print("\n1. Cache cleared")

# 测试查询
queries = [
    "查张三",
    "张三请假",
    "张三的工资",
    "张三的考勤",
    "查张三",  # 重复查询
    "张三请假",  # 重复查询
]

print("\n2. Running queries:")
for i, query in enumerate(queries):
    result = extract_person_mesh(query, max_layers=1, use_cache=True)
    cache_info = " (from cache)" if result.from_cache else ""
    print(f"  [{i+1}] '{query}' -> '{result.final_name}'{cache_info}")

print("\n3. Cache stats:")
stats = get_cache_stats()
for key, value in stats.items():
    print(f"  {key}: {value}")

print("\n4. NER stats:")
ner_stats = get_ner_stats()
print(f"  Cache enabled: {ner_stats['config']['cache_enabled']}")

print("\n" + "=" * 60)
print("Cache test completed!")
print("=" * 60)
