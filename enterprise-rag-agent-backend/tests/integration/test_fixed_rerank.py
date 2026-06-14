
import asyncio
from rag.reranker import rerank_documents
from langchain_core.documents import Document

async def test_fixed_rerank():
    print("=" * 70)
    print("测试修复后的 Rerank 功能")
    print("=" * 70)
    
    query = "结婚如何处理"
    
    docs = [
        Document(page_content="公司考勤管理制度规定，员工婚假为3天，晚婚可增加7天。", metadata={"source": "doc1"}),
        Document(page_content="员工手册中关于婚姻假期的说明：员工结婚需提前一周申请婚假。", metadata={"source": "doc2"}),
        Document(page_content="劳动合同法规定，用人单位应当给予员工法定婚假。", metadata={"source": "doc3"}),
        Document(page_content="这是一段不相关的内容，比如公司食堂的菜单。", metadata={"source": "doc4"}),
        Document(page_content="另一段不相关的内容，比如办公室装修计划。", metadata={"source": "doc5"})
    ]
    
    print(f"查询: {query}")
    print(f"输入文档数: {len(docs)}")
    print()
    
    result = await rerank_documents(query, docs, top_k=3)
    
    print()
    print(f"Rerank 后文档数: {len(result)}")
    print()
    
    print("Rerank 结果:")
    for i, doc in enumerate(result):
        print(f"  [{i+1}] {doc.metadata.get('source')}: {doc.page_content[:80]}...")
    
    print()
    print("=" * 70)

if __name__ == "__main__":
    asyncio.run(test_fixed_rerank())
