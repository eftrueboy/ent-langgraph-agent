# -*- coding: utf-8 -*-
"""测试三层 NER Mesh 架构"""
import sys
import json
sys.path.insert(0, '.')

from services.intent.nlu.ner_mesh import extract_person_mesh, NERMeshResult

# 测试用例
test_cases = [
    # 简单场景 - L1 正则应该能处理
    ('查张三', 'L1: verb+name'),
    ('查询张三', 'L1: verb+name'),
    ('的张三', 'L1: de+name'),
    ('张三', 'L1: pure_name'),
    ('帮我查张三', 'L1: verb+verb+name'),
    
    # 中等复杂度 - L2 GLiNER
    ('张三的工资', 'L2: name+de+noun'),
    ('张三请假', 'L2: name+verb'),
    ('张三的考勤', 'L2: name+de+noun'),
    
    # 复杂场景 - 可能需要 L3/L4
    ('今天张三请假了', 'L2: time+name+verb'),
    ('张三和李四谁的年假多', 'L3/L4: multi-names'),
]

print("=" * 70)
print("Testing 3-Layer NER Mesh Architecture")
print("=" * 70)

results = []
for text, note in test_cases:
    mesh_result = extract_person_mesh(text, max_layers=4)
    
    results.append({
        'text': text,
        'note': note,
        'extracted': mesh_result.final_name,
        'score': mesh_result.final_score,
        'layer': mesh_result.used_layers[-1].value if mesh_result.used_layers else 'failed',
        'latency_ms': mesh_result.total_latency_ms,
        'success': mesh_result.final_name is not None
    })
    
    status = "OK" if mesh_result.final_name else "FAIL"
    print(f"\n[{status}] '{text}' ({note})")
    print(f"      Extracted: '{mesh_result.final_name}'")
    print(f"      Layer: {mesh_result.used_layers[-1].value if mesh_result.used_layers else 'failed'}")
    print(f"      Score: {mesh_result.final_score:.2f}")
    print(f"      Latency: {mesh_result.total_latency_ms:.0f}ms")

print("\n" + "=" * 70)
success = sum(1 for r in results if r['success'])
print(f"Summary: {success}/{len(results)} recognized")

# 按层级统计
layer_stats = {}
for r in results:
    layer = r['layer']
    layer_stats[layer] = layer_stats.get(layer, 0) + 1

print("\nLayer Distribution:")
for layer, count in sorted(layer_stats.items()):
    print(f"  {layer}: {count}")

# 保存详细结果
with open('ner_mesh_results.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\nDetailed results saved to ner_mesh_results.json")
print("=" * 70)
