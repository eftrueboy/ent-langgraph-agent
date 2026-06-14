import sys
sys.path.insert(0, '.')

from services.intent.nlu.ner_config import NAME_STOPWORDS
from services.intent.nlu.ner_mesh import _regex_extract_name

# 测试 "请假"
text = "请假"
print("Testing:", text)
print("In stopwords:", text in NAME_STOPWORDS)

result = _regex_extract_name(text)
print("Result:", result)

# 测试 "天气不错"
text2 = "天气不错"
print("\nTesting:", text2)
print("In stopwords:", text2 in NAME_STOPWORDS)

result2 = _regex_extract_name(text2)
print("Result:", result2)
