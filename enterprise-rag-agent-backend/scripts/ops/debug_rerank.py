
import asyncio
import httpx
from config import Config

async def debug_rerank():
    print("=" * 60)
    print("调试 Rerank 服务")
    print("=" * 60)
    
    # 测试数据
    query = "结婚如何处理"
    sample_docs = [
        "公司考勤管理制度规定，员工婚假为3天，晚婚可增加7天。",
        "员工手册中关于婚姻假期的说明：员工结婚需提前一周申请婚假。",
        "劳动合同法规定，用人单位应当给予员工法定婚假。",
        "关于员工福利的补充说明：婚假期间工资照发，不影响绩效考核。",
        "违反劳动法有关劳动合同规定的赔偿办法中未涉及婚假内容。"
    ]
    
    print(f"测试查询: {query}")
    print(f"测试文档数量: {len(sample_docs)}")
    print(f"Rerank 服务地址: {Config.RERANKER_URL}")
    print()
    
    try:
        payload = {
            "query": query,
            "documents": sample_docs
        }
        
        print("正在调用 Rerank 服务...")
        async with httpx.AsyncClient(trust_env=False, timeout=60.0) as client:
            response = await client.post(Config.RERANKER_URL, json=payload)
            print(f"状态码: {response.status_code}")
            print()
            
            if response.status_code == 200:
                result = response.json()
                print("完整响应内容:")
                print(result)
                print()
                
                results = result.get("results", [])
                print(f"results 字段内容:")
                for i, item in enumerate(results):
                    print(f"  [{i}] {item}")
            else:
                print(f"响应内容: {response.text}")
                
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    asyncio.run(debug_rerank())
