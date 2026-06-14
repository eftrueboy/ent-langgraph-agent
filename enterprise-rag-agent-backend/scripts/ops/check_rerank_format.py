
import asyncio
import httpx
from config import Config
import json

async def check_rerank_format():
    print("=" * 70)
    print("检查 Rerank 服务返回格式")
    print("=" * 70)
    
    query = "结婚如何处理"
    sample_docs = [
        "公司考勤管理制度规定，员工婚假为3天，晚婚可增加7天。",
        "员工手册中关于婚姻假期的说明：员工结婚需提前一周申请婚假。",
        "劳动合同法规定，用人单位应当给予员工法定婚假。"
    ]
    
    print(f"查询: {query}")
    print(f"文档数: {len(sample_docs)}")
    print(f"服务地址: {Config.RERANKER_URL}")
    print()
    
    try:
        payload = {
            "query": query,
            "documents": sample_docs
        }
        
        print("正在调用 Rerank 服务...")
        print()
        
        async with httpx.AsyncClient(trust_env=False, timeout=60.0) as client:
            response = await client.post(Config.RERANKER_URL, json=payload)
            
            print(f"状态码: {response.status_code}")
            print()
            
            if response.status_code == 200:
                result = response.json()
                print("完整响应 (JSON):")
                print("-" * 70)
                print(json.dumps(result, indent=2, ensure_ascii=False))
                print("-" * 70)
                print()
                
                print("结果结构分析:")
                print(f"  根级别键: {list(result.keys())}")
                
                if "results" in result:
                    results_list = result["results"]
                    print(f"  'results' 类型: {type(results_list)}")
                    print(f"  'results' 长度: {len(results_list)}")
                    
                    if len(results_list) > 0:
                        first_item = results_list[0]
                        print(f"  第一个结果的键: {list(first_item.keys())}")
                        print()
                        print("第一个结果详情:")
                        print(f"  {json.dumps(first_item, indent=4, ensure_ascii=False)}")
            else:
                print(f"错误响应内容:")
                print(response.text)
                
    except Exception as e:
        print(f"发生错误: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
    
    print()
    print("=" * 70)

if __name__ == "__main__":
    asyncio.run(check_rerank_format())
