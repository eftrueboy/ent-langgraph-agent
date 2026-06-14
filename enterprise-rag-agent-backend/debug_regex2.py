# -*- coding: utf-8 -*-
"""调试正则提取"""
import re
import sys
sys.path.insert(0, '.')

# 模拟 entities.py 中的逻辑
NAME_STOPWORDS = frozenset({
    "我的", "你的", "他的", "她的", "它的", "我们", "你们", "他们",
    "查询", "查查", "看看", "查找", "哪个", "哪些", "怎么", "如何",
    "最近", "本周", "本月", "今年", "上周", "昨天", "今天", "明天",
    "请问", "我想", "我要", "请帮", "帮我", "帮我查",
})

text = "帮我查张三"
print(f"Text: '{text}', len={len(text)}")

# 策略2: 从句尾提取姓名
suffix_match = re.search(r"查([\u4e00-\u9fa5]{2,4})$", text)
print(f"Pattern r'查([\\u4e00-\\u9fa5]{{2,4}})$' match: {suffix_match}")
if suffix_match:
    name = suffix_match.group(1)
    print(f"Extracted name: '{name}'")
    print(f"Is in STOPWORDS: {name in NAME_STOPWORDS}")
    if name not in NAME_STOPWORDS:
        print(f"VALID: {name}")
