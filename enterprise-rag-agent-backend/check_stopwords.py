import sys
sys.path.insert(0, '.')
from services.intent.nlu.ner_config import NAME_STOPWORDS

print("请假 in stopwords:", "请假" in NAME_STOPWORDS)
print("Stopwords sample:", list(NAME_STOPWORDS)[:10])
print("Total stopwords:", len(NAME_STOPWORDS))
