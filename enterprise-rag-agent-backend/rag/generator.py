from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

def get_answer_prompt():
    prompt = ChatPromptTemplate.from_template("""
你是一个专业的企业知识助手。请严格根据下面的参考资料回答用户问题。

参考资料：
{context}

用户问题：{question}

要求：
1. 只基于参考资料回答，不要编造内容。
2. 如果参考资料中没有相关信息，请明确告知用户“未找到相关信息”。
3. 回答时请在最后注明答案来源（文档名称）。
4. 回答风格专业、清晰、简洁。

答案：
""")
    return prompt


def format_docs(docs):
    """格式化检索到的文档（片段标题使用文件名，避免模型输出「文档1」）"""
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source", "未知文档")
        formatted.append(f"【{source}】\n{doc.page_content}")
    return "\n\n".join(formatted)
