import requests
import json

API_URL = "http://127.0.0.1:9000/ask"
proxies = {"http": None, "https": None}

payload = {
    "query": "结婚如何处理",
    "session_id": "test_001"
}

print("正在发送请求...")
print(f"URL:", API_URL)
print("Payload:", payload)
print("-" * 50)

try:
    response = requests.post(
        API_URL,
        json=payload,
        proxies=proxies,
        stream=True,
        timeout=120
    )
    
    print(f"状态码: {response.status_code}")
    print("-" * 50)
    
    for line in response.iter_lines():
        if line:
            line_str = line.decode('utf-8')
            print(line_str)
            
except Exception as e:
    print(f"错误: {e}")
