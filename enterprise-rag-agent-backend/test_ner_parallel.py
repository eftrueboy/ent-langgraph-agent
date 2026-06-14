# -*- coding: utf-8 -*-
"""测试 NER 并行功能"""
import sys
import time
sys.path.insert(0, '.')

from services.intent.nlu.ner_parallel import (
    extract_persons_batch,
    extract_persons_batch_parallel,
    extract_person_parallel,
)

print("=" * 60)
print("Testing NER Parallel Features")
print("=" * 60)

# 测试查询
queries = [
    "查张三",
    "张三请假",
    "张三的工资",
    "张三的考勤",
    "今天张三请假了",
]

# 1. 批量处理测试
print("\n1. Batch Processing Test:")
print("-" * 40)
t0 = time.perf_counter()
results = extract_persons_batch(queries, max_layers=1)
batch_time = time.perf_counter() - t0
for i, result in enumerate(results):
    print(f"  [{i+1}] '{queries[i]}' -> '{result.final_name}'")
print(f"  Total time: {batch_time*1000:.1f}ms")

# 2. 并行批量处理测试
print("\n2. Parallel Batch Test:")
print("-" * 40)
t0 = time.perf_counter()
results = extract_persons_batch_parallel(queries, max_layers=1, max_workers=4)
parallel_time = time.perf_counter() - t0
for i, result in enumerate(results):
    print(f"  [{i+1}] '{queries[i]}' -> '{result.final_name}'")
print(f"  Total time: {parallel_time*1000:.1f}ms")
print(f"  Speedup: {batch_time/parallel_time:.2f}x")

# 3. 并行单查询测试
print("\n3. Single Query Parallel Test:")
print("-" * 40)
for strategy in ["fast", "parallel", "accurate"]:
    t0 = time.perf_counter()
    result = extract_person_parallel("张三请假", strategy=strategy)
    latency = (time.perf_counter() - t0) * 1000
    print(f"  Strategy '{strategy}': '{result.final_name}' ({latency:.1f}ms)")

print("\n" + "=" * 60)
print("Parallel test completed!")
print("=" * 60)
