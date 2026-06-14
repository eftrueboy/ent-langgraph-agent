
from rag.vector_store import get_vector_store
import sys

print("=" * 60)
print("检查向量数据库内容")
print("=" * 60)

try:
    vector_store = get_vector_store()
    
    # 获取集合中的文档数量
    collection = vector_store._collection
    count = collection.count()
    print(f"向量数据库中的文档总数: {count}")
    
    if count > 0:
        # 获取一些文档看看内容
        results = collection.get(limit=5)
        print(f"\n前 {len(results['documents'])} 个文档预览:")
        for i, (doc, meta) in enumerate(zip(results['documents'], results['metadatas'])):
            print(f"\n--- 文档 {i+1} ---")
            print(f"来源: {meta.get('source', '未知')}")
            print(f"内容前100字: {doc[:100]}...")
    else:
        print("\n向量数据库为空！请先运行 ingest.py 或上传文档。")
        
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 60)
