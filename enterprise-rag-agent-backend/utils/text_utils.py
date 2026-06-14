import re
from constants import THOUGHT_MARKERS


def clean_llm_output(text: str) -> str:
    """
    清理 LLM 输出，移除各种思考过程标记
    """
    if not text:
        return text

    # 1. 处理 <think> 标签（包括不完整的情况）
    # 情况1：完整的 <think>...</think>
    text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    # 情况2：只有 <think> 开头（没有 </think>）
    text = re.sub(r'<think>.*$', '', text, flags=re.DOTALL)
    # 情况3：只有 </think> 结尾（没有 <think>）
    text = re.sub(r'^.*?</think>', '', text, flags=re.DOTALL)

    # 2. 移除 💭 思考过程 及其后的所有内容
    for marker in THOUGHT_MARKERS:
        text = re.sub(marker + r'.*$', '', text, flags=re.DOTALL)

    # 3. 清理多余的空行
    text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
    text = re.sub(r'\n\s*$', '', text)

    return text.strip()
