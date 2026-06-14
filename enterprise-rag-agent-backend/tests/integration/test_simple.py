import requests
import json

API_URL = "http://127.0.0.1:9000/ask_simple"
proxies = {"http": None, "https": None}

payload = {
    "query": "结婚如何处理",
    "session_id": "test_001"
}

print("="*60)
print("正在调用 /ask_simple 简单接口...")
print("="*60)

try:
    response = requests.post(
        API_URL,
        json=payload,
        proxies=proxies,
        timeout=180
    )
    
    print(f"状态码: {response.status_code}")
    print("="*60)
    
    result = response.json()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()
