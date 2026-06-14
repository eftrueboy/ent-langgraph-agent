# -*- coding: utf-8 -*-
"""
NER Mesh 配置模块

将所有可配置参数抽取到此处，便于：
1. 动态调整阈值
2. 管理正则策略
3. 配置缓存策略
4. 控制各层级开关
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# ==================== 正则策略配置 ====================

@dataclass
class RegexStrategy:
    """正则提取策略"""
    name: str                          # 策略名称
    priority: int                      # 优先级（数字越小越高）
    patterns: List[str]               # 正则模式列表
    postfixes: List[str] = field(default_factory=list)  # 后缀词列表
    score: float = 0.9                # 默认置信度
    enabled: bool = True               # 是否启用


# "帮<姓名><动作词>" 策略所需的字符集常量（模块级，避免在 list 内部赋值）
_HELP_VERB_EXCLUDE = frozenset("请提交领取报销审批核准申报查取办事办理咨询查询批销领操作核申询")
_HELP_VERB_TWO_CHAR = (
    "请假|提交|领取|报销|审批|核准|申报|查考勤|取材料|取发票|办事|办理"
    "|咨询|查询|批假|销假|领假|办手续|办签证"
)
_HELP_VERB_SINGLE = "请查报询取领销批核申办操"
_HELP_VERB_NAME_CHARS = "".join(
    chr(c) for c in range(0x4E00, 0x9FFF + 1) if chr(c) not in _HELP_VERB_EXCLUDE
)

# 企业场景正则策略（按优先级排序）
REGEX_STRATEGIES: List[RegexStrategy] = [
    # 优先级 1: 句首姓名 + 企业关键词（无"的"）
    RegexStrategy(
        name="name_at_start_with_suffix",
        priority=1,
        patterns=[],
        postfixes=["请假", "请", "工资", "考勤", "年假", "审批", "旷工", "加班", "报销", "绩效"],
        score=0.95,
    ),
    
    # 优先级 2: 句首姓名 + "的" + 企业关键词
    RegexStrategy(
        name="name_at_start_with_de",
        priority=2,
        patterns=[],
        postfixes=["的请假", "的工资", "的考勤", "的年假", "的审批", "的旷工", "的加班", "的报销", "的绩效"],
        score=0.95,
    ),
    
    # 优先级 3: 时间词 + 姓名
    RegexStrategy(
        name="time_then_name",
        priority=3,
        patterns=[
            r"(?:今天|昨天|明天|本周|本月|今年|上周|前天)([\u4e00-\u9fa5]{2,4})",
        ],
        score=0.95,
    ),
    
    # 优先级 4: 查询动词 + 姓名
    RegexStrategy(
        name="verb_then_name",
        priority=4,
        patterns=[
            r"^查询([\u4e00-\u9fa5]{2,4})",          # 查询张三
            r"(?<![\u4e00-\u9fa5])查([\u4e00-\u9fa5]{2,4})$",  # 查张三
        ],
        score=0.95,
    ),
    
    # 优先级 5: "帮我查" + 姓名
    RegexStrategy(
        name="help_verb_then_name",
        priority=5,
        patterns=[
            r"帮我查([\u4e00-\u9fa5]{2,4})",           # 帮我查张三
        ],
        score=0.95,
    ),

    # 优先级 5b: "帮" + 姓名 + 动作词（帮孙攻请假、帮张三提交审批）
    # 策略：姓名字符集排除动词首字（防止吞掉两字动词），两字动宾短语作为原子单位匹配
    # (?<!的) 负向后顾：姓名的最后一个字不能是"的"，防止"帮张三的请假"提取出"张三的"
    # 最终 pattern 约 21k 字符（覆盖约 20940 个合法姓名字符）
    RegexStrategy(
        name="help_then_name_then_verb",
        priority=5,
        patterns=[
            rf"帮([{_HELP_VERB_NAME_CHARS}]{{2,4}})(?<!的)(?:(?:{_HELP_VERB_TWO_CHAR})|[{_HELP_VERB_SINGLE}](?![a-zA-Z\u4e00-\u9fa5]))",
        ],
        score=0.95,
    ),
    RegexStrategy(
        name="de_at_start",
        priority=6,
        patterns=[
            r"^的([\u4e00-\u9fa5]{2,4})",            #的张三
        ],
        score=0.92,
    ),
    
    # 优先级 7: 纯姓名
    RegexStrategy(
        name="pure_name",
        priority=7,
        patterns=[
            r"^([\u4e00-\u9fa5]{2,4})$",               # 张三
        ],
        score=0.95,
    ),
]


# 停用词
NAME_STOPWORDS: frozenset = frozenset({
    "的", "我", "你", "他", "她", "它", "们", "帮", "忙",
    "个", "下", "的", "地", "得",
    "提交", "核准", "申报", "领取", "报销", "办理", "审批", "领取",
    "查", "询", "取", "领", "报", "销", "批", "核", "申", "办", "操",
    "我的", "你的", "他的", "她的", "它的", "我们", "你们", "他们",
    "查询", "查查", "看看", "查找", "哪个", "哪些", "怎么", "如何",
    "最近", "本周", "本月", "今年", "上周", "昨天", "今天", "明天",
    "请问", "我想", "我要", "请帮", "帮我", "请假", "工资", "考勤",
    "年假", "年假多", "年假申请", "病假", "事假", "婚假", "产假", "调休",
    "审批", "旷工", "加班", "报销", "报销单", "报销申请", "绩效",
    "提交", "核准", "申报", "领取", "办理", "领取",
    "申请", "流程", "制度", "说明", "规则",
    "一下", "一下的", "帮忙", "请问",
    "我的", "你的", "他的", "她的", "它的", "我们", "你们", "他们",
    "查询", "查查", "看看", "查找", "哪个", "哪些", "怎么", "如何",
    "最近", "本周", "本月", "今年", "上周", "昨天", "今天", "明天",
    "请问", "我想", "我要", "请帮", "帮我", "请假", "工资", "考勤",
    "待审批",
})


# 姓名长度范围
NAME_MIN_LEN: int = 2
NAME_MAX_LEN: int = 4


# ==================== 层级配置 ====================

@dataclass
class LayerConfig:
    """NER 层级配置"""
    name: str
    enabled: bool = True
    timeout_ms: float = 5000.0
    max_retries: int = 1


# 层级开关配置
LAYER_CONFIGS: Dict[str, LayerConfig] = {
    "L1_REGEX": LayerConfig(
        name="regex",
        enabled=True,
        timeout_ms=0,  # 正则无延迟
    ),
    "L2_GLINER": LayerConfig(
        name="gliner",
        enabled=True,
        timeout_ms=5000,
    ),
    "L3_LLM_4B": LayerConfig(
        name="llm_4b",
        enabled=True,
        timeout_ms=30000,
    ),
    "L4_LLM_14B": LayerConfig(
        name="llm_14b",
        enabled=True,
        timeout_ms=60000,
    ),
}


# ==================== 缓存配置 ====================

@dataclass
class CacheConfig:
    """缓存配置"""
    enabled: bool = True
    max_size: int = 1000          # 最大缓存条目数
    ttl_seconds: float = 3600.0   # 缓存过期时间（秒）
    cache_regex_hits: bool = True  # 是否缓存正则命中


CACHE_CONFIG = CacheConfig(
    enabled=os.environ.get("NER_CACHE_ENABLED", "true").lower() == "true",
    max_size=int(os.environ.get("NER_CACHE_MAX_SIZE", "1000")),
    ttl_seconds=float(os.environ.get("NER_CACHE_TTL", "3600")),
)


# ==================== NER Prompt 配置 ====================

NER_SYSTEM_PROMPT = """你是企业办公助手的命名实体识别器。
从用户查询中提取人名。
只输出 JSON 数组，不输出其他内容。

示例：
输入：查张三的请假记录
输出：["张三"]

输入：今天张三请假了
输出：["张三"]

输入：张三和李四谁的年假多
输出：["张三", "李四"]

规则：
- 只提取人名
- 人名通常是2-4个汉字
- 如果没有人名，输出空数组 []
- 优先提取明确的人名，忽略疑问词
"""


# ==================== 阈值配置 ====================

@dataclass
class ThresholdConfig:
    """阈值配置"""
    # GLiNER 置信度阈值
    gliner_threshold: float = 0.3
    
    # 正则验证：姓名字符集
    name_charset: str = r"^[\u4e00-\u9fa5]+$"
    
    # 最终结果置信度阈值（低于此值不返回）
    min_confidence: float = 0.5


THRESHOLD_CONFIG = ThresholdConfig()


# ==================== 环境变量配置 ====================

def get_env_bool(key: str, default: bool) -> bool:
    """获取布尔环境变量"""
    val = os.environ.get(key, "").lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    return default


def get_env_int(key: str, default: int) -> int:
    """获取整数环境变量"""
    try:
        return int(os.environ.get(key, str(default)))
    except (ValueError, TypeError):
        return default


def get_env_float(key: str, default: float) -> float:
    """获取浮点环境变量"""
    try:
        return float(os.environ.get(key, str(default)))
    except (ValueError, TypeError):
        return default


# 从环境变量覆盖配置
def apply_env_overrides():
    """应用环境变量覆盖"""
    global CACHE_CONFIG
    
    CACHE_CONFIG = CacheConfig(
        enabled=get_env_bool("NER_CACHE_ENABLED", CACHE_CONFIG.enabled),
        max_size=get_env_int("NER_CACHE_MAX_SIZE", CACHE_CONFIG.max_size),
        ttl_seconds=get_env_float("NER_CACHE_TTL", CACHE_CONFIG.ttl_seconds),
        cache_regex_hits=get_env_bool("NER_CACHE_REGEX_HITS", CACHE_CONFIG.cache_regex_hits),
    )
    
    # 层级开关
    for layer_key in LAYER_CONFIGS:
        env_key = f"NER_{layer_key}_ENABLED"
        if env_key in os.environ:
            LAYER_CONFIGS[layer_key].enabled = get_env_bool(env_key, True)


# 初始化时应用环境变量覆盖
apply_env_overrides()


# ---------------------------------------------------------------------------
# 启动时校验（不影响正常情况，元字符误入字符集时打印警告）
# ---------------------------------------------------------------------------

def _validate_char_class() -> None:
    """验证 _HELP_VERB_NAME_CHARS 不含正则元字符，防止服务启动失败。"""
    import re, warnings
    meta_chars = r'\ ^ $ * + ? { } [ ] ( ) | . #'.split()
    for ch in meta_chars:
        if ch in _HELP_VERB_NAME_CHARS:
            warnings.warn(
                f"[NER_CONFIG] char class contains meta-char '{ch}' (U+{ord(ch):04X}). "
                f"This will cause 're.error' on first use. Remove it from _HELP_VERB_EXCLUDE.",
                RuntimeWarning,
            )
            return
    try:
        re.compile(rf"帮([{_HELP_VERB_NAME_CHARS}]{{2,4}})请假")
    except re.error as e:
        warnings.warn(f"[NER_CONFIG] char class produces invalid regex: {e}", RuntimeWarning)


_validate_char_class()
