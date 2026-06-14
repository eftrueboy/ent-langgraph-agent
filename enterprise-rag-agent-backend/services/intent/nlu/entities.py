# -*- coding: utf-8 -*-
"""
统一实体提取器（L1 语义解析层）。

通过 GLiNER NER 服务统一提取实体，替换分散在多个模块中的
独立姓名/日期/金额提取逻辑。

【三层 NER Mesh 架构】
- L1: 正则兜底 (毫秒级, 0 成本) - 处理 80% 简单查询
- L2: GLiNER NER (快速) - 处理中等复杂度
- L3: qwen3-4B (低成本) - 处理困难查询
- L4: qwen3-14B-AWQ (精准) - 处理复杂边界情况

优先使用 ner_mesh 模块进行人名提取，其他实体类型仍使用原有逻辑。
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Tuple

from services.intent.nlu.gliner_client import gliner_client

# 导入 NER Mesh 模块
try:
    from services.intent.nlu.ner_mesh import extract_person_mesh, NERMeshResult
    HAS_NER_MESH = True
except ImportError:
    HAS_NER_MESH = False
    NERMeshResult = None

logger = logging.getLogger(__name__)

# ============================================================
# 【方案2: 语义化 Label】- 使用英文提示词增强 GLiNER 识别
# ============================================================
SEMANTIC_LABELS = {
    "person": "a person's full name or given name",
    "organization": "company, team, department, or organization name",
    "location": "city, address, place, or location",
    "time": "date, time, year, month, or duration",
    "product": "product, tool, software, or application name",
    "leave_type": "type of leave such as annual leave, sick leave, marriage leave",
    "amount": "money amount or currency value",
    "days": "number of days or duration in days",
}

# 回退到简单 label（某些模型不支持长描述）
SIMPLE_LABELS = list(SEMANTIC_LABELS.keys())

# 默认提取所有标签类型
ALL_LABELS = SIMPLE_LABELS

# ============================================================
# 【方案1: Query 增强】- 短文本使用 prompt 引导
# ============================================================
QUERY_ENHANCE_PREFIX = "请从以下文本中抽取人名和实体："

def _should_enhance_query(text: str) -> bool:
    """判断是否需要增强查询（短文本+无明显实体语境）"""
    # 短文本直接用正则兜底
    if len(text) < 10:
        return False
    # 中等长度文本增强 prompt
    if len(text) < 30:
        return True
    return False

def _enhance_query(text: str) -> str:
    """增强短文本 query，引导 GLiNER 识别"""
    return f"{QUERY_ENHANCE_PREFIX}{text}"

# ============================================================
# 【方案3: 正则兜底】- 姓名提取正则模式
# ============================================================

# 停用词（业务词/常见词不当作姓名）
# 与 ner_config.py NAME_STOPWORDS 保持同步
NAME_STOPWORDS = frozenset({
    # 代词/所有格
    "我的", "你的", "他的", "她的", "它的", "我们", "你们", "他们",
    # 动词/动宾
    "查询", "查查", "看看", "查找", "请问", "我想", "我要", "请帮", "帮我",
    "帮我查", "我想查", "我要查", "请帮我", "查查", "看看", "找找",
    # 时间词
    "最近", "本周", "本月", "今年", "上周", "昨天", "今天", "明天",
    # 考勤/年假相关业务词
    "请假", "请个假", "年假", "年假申请", "年假多",
    "病假", "事假", "婚假", "产假", "调休",
    # 工资/绩效
    "工资", "考勤", "绩效", "旷工", "加班",
    # 报销/审批
    "报销", "报销单", "报销申请", "审批", "待审批",
    # 提交/领取
    "提交", "领取", "核准", "申报", "办理", "审批",
    # 流程/制度
    "流程", "制度", "说明", "规则",
    # 量词/助词
    "个", "下", "的", "地", "得",
    # 单字动词（防止"查张三"中"查"后紧跟的非姓名）
    "查", "询", "取", "领", "报", "销", "批", "核", "申", "办", "操",
    # 其他
    "哪个", "哪些", "怎么", "如何",
})

# 姓名长度范围（2-4个汉字）
MIN_NAME_LEN = 2
MAX_NAME_LEN = 4

# 常见动词前缀（不应该出现在纯姓名中）
NAME_VERB_PREFIXES = frozenset({
    "查", "查询", "看看", "找", "找找", "请查", "帮我",
    "请问", "我想", "我要", "请帮", "帮我", "帮你",
})

def _regex_extract_name(text: str) -> Optional[str]:
    """【方案3: 正则兜底】从文本中提取姓名"""
    import re
    
    # 策略1: 纯姓名 "张三" - 必须整个字符串都是2-4个汉字，且不含动词前缀
    if re.match(r"^[\u4e00-\u9fa5]{2,4}$", text):
        # 排除以常见动词前缀开头的文本
        if not any(text.startswith(prefix) for prefix in NAME_VERB_PREFIXES):
            logger.info(f"[NER] regex pure name={text}")
            return text
    
    # 策略2: "查询张三" - 双字动词后面跟姓名
    if text.startswith("查询") and len(text) >= 4:
        rest = text[2:]  # 去掉"查询"
        if re.match(r"^[\u4e00-\u9fa5]{2,4}$", rest):
            if rest not in NAME_STOPWORDS:
                logger.info(f"[NER] regex after 查询: {rest}")
                return rest
    
    # 策略3: 从句尾提取姓名（单字动词 + 姓名）
    # "查张三"、"帮我查张三"、"看看张三"、"找张三"
    suffix_match = re.search(r"查([\u4e00-\u9fa5]{2,4})$", text)
    if suffix_match:
        name = suffix_match.group(1)
        if name not in NAME_STOPWORDS:
            logger.info(f"[NER] regex suffix after 查: {name}")
            return name
    
    # 策略4: "张三的工资" / "张三请假" - 句首姓名后面跟"的"或动词
    if re.match(r"^[\u4e00-\u9fa5]{2,4}(?:的|请假|请|看|查|工资|考勤|年假|审批)", text):
        name = text[:2] if len(text) >= 2 else text[:1]
        if name not in NAME_STOPWORDS and len(name) >= 2:
            logger.info(f"[NER] regex at start: {name}")
            return name
    
    # 策略5: "的张三" - "的"后面是姓名且在句末或后面是空白
    # 保护：姓名的最后一个字不能是单字动词的首字（防止"年假申请"被提取）
    _BUSINESS_SUFFIX_CHARS = frozenset("查询取领报销批核申办操")
    de_match = re.search(r"的([\u4e00-\u9fa5]{2,4})(?:\s|$)", text)
    if de_match:
        name = de_match.group(1)
        # 姓名的最后一个字不能是业务词尾字（如"申"来自"申请"）
        if name not in NAME_STOPWORDS and name[-1] not in _BUSINESS_SUFFIX_CHARS:
            logger.info(f"[NER] regex after de: {name}")
            return name
        logger.info(f"[NER] regex after de REJECTED (business suffix): {name}")
    
    # 策略6: "今天张三" - 时间词+姓名
    time_match = re.search(r"(?:今天|昨天|明天)([\u4e00-\u9fa5]{2,4})", text)
    if time_match:
        name = time_match.group(1)
        if name not in NAME_STOPWORDS:
            logger.info(f"[NER] regex after time: {name}")
            return name
    
    return None

def _is_likely_name(text: str) -> bool:
    """简单判断文本是否可能是姓名"""
    if not text or len(text) < 2 or len(text) > 4:
        return False
    if text in NAME_STOPWORDS:
        return False
    # 检查是否全是汉字
    return bool(re.match(r"^[\u4e00-\u9fa5]+$", text))


def _is_real_employee(name: str) -> bool:
    """校验姓名是否为真实员工（Redis 优先，SQLite 兜底）。"""
    try:
        from services.intent.nlu.entity_store import entity_store
        if entity_store:
            return entity_store.is_employee(name)
    except Exception:
        pass
    try:
        from services.intent.nlu.entities import _load_known_names as load_known
        known = load_known()
        return name in known
    except Exception:
        pass
    return False


def _check_nlu_available() -> bool:
    """检查 GLiNER 服务是否可用（不可用则抛错，不降级）。"""
    available = gliner_client.health_check()
    if available:
        logger.info("[NLU] GLiNER 服务可用，使用 NER 提取实体")
    else:
        raise RuntimeError(
            "GLiNER 服务不可用，无法进行 NER 实体提取。"
            "请检查 GLiNER 服务是否已启动并监听 8005 端口。"
        )
    return available


def _get_labels_for_extraction(entity_type: str) -> Tuple[List[str], List[str]]:
    """获取提取指定类型实体使用的 labels（语义化版本）"""
    if entity_type == "person":
        return [SEMANTIC_LABELS["person"]], ["person"]
    elif entity_type == "time":
        return [SEMANTIC_LABELS["time"]], ["time"]
    elif entity_type == "leave_type":
        return [SEMANTIC_LABELS["leave_type"]], ["leave_type"]
    elif entity_type == "days":
        return [SEMANTIC_LABELS["days"]], ["days"]
    elif entity_type == "amount":
        return [SEMANTIC_LABELS["amount"]], ["amount"]
    return [], []


def _gliner_extract(query: str, labels: List[str]) -> List[Dict[str, Any]]:
    """单次调用 GLiNER，返回原始 entity 列表。"""
    _check_nlu_available()
    
    # 【方案1: Query 增强】- 短文本使用增强 prompt
    enhanced_query = query
    if _should_enhance_query(query):
        enhanced_query = _enhance_query(query)
        logger.info(f"[NER] query enhanced: '{query}' -> '{enhanced_query}'")
    
    result = gliner_client.extract(enhanced_query, labels=labels, threshold=0.3)
    
    # 如果 GLiNER 返回空，且原文本较短，尝试正则兜底
    if not result.get("entities") and len(query) < 10:
        logger.info(f"[NER] GLiNER empty for short query, skipping fallback")
    
    return result.get("entities", [])


def extract_person(query: str, known_names: Optional[List[str]] = None) -> Optional[str]:
    """
    提取人名 - 优先使用 NER Mesh

    【策略优先级】
    1. NER Mesh (L1-L4 四层级联)
       - L1: 正则兜底 (毫秒级)
       - L2: GLiNER NER
       - L3: qwen3-4B
       - L4: qwen3-14B-AWQ
    2. 已知员工库匹配
    """
    logger.info(f"[extract_person] input query='{query}'")

    # 优先使用 NER Mesh
    if HAS_NER_MESH:
        mesh_result = extract_person_mesh(query, known_names, max_layers=4)
        if mesh_result.final_name:
            logger.info(
                f"[extract_person] NER Mesh succeeded: name='{mesh_result.final_name}' "
                f"layer={mesh_result.used_layers[-1].value} "
                f"latency={mesh_result.total_latency_ms:.0f}ms"
            )
            return mesh_result.final_name

    # Fallback: 原有逻辑
    # 【正则兜底】- 短文本直接正则（必须经员工库二次校验）
    if len(query) <= 10:
        regex_name = _regex_extract_name(query)
        if regex_name and _is_likely_name(regex_name):
            if _is_real_employee(regex_name):
                logger.info(f"[extract_person] resolved_by=regex name='{regex_name}'")
                return regex_name
            logger.info(f"[extract_person] regex '%s' not in employee DB, skipping", regex_name)

    # 【语义化 Label + Query 增强】- GLiNER
    semantic_label, simple_label = _get_labels_for_extraction("person")
    entities = _gliner_extract(query, semantic_label or [simple_label[0]])
    persons = [e for e in entities if e.get("label") == "person"]

    if persons:
        valid = [p for p in persons if 2 <= len(p.get("text", "")) <= 4]
        if valid:
            best = max(valid, key=lambda x: x.get("score", 0))
            name = best.get("text")
            if _is_likely_name(name):
                logger.info(f"[extract_person] resolved_by=gliner name='{name}' score={best.get('score')}")
                return name

    # 【正则兜底】- GLiNER 失败后正则兜底（必须经员工库二次校验）
    regex_name = _regex_extract_name(query)
    if regex_name and _is_likely_name(regex_name):
        if _is_real_employee(regex_name):
            logger.info(f"[extract_person] resolved_by=regex_fallback name='{regex_name}'")
            return regex_name
        logger.info(f"[extract_person] regex '%s' not in employee DB, skipping", regex_name)

    # 【已知员工库】- 最后兜底
    if known_names:
        for name in sorted(known_names, key=len, reverse=True):
            if name in query:
                logger.info(f"[extract_person] resolved_by=known name='{name}'")
                return name

    logger.warning(f"[extract_person] not_found query='{query}'")
    return None


def extract_date(query: str) -> Optional[str]:
    """提取日期 YYYY-MM-DD。"""
    entities = _gliner_extract(query, ["person", "time"])
    times = [e for e in entities if e.get("label") == "time"]
    if not times:
        return None

    best = max(times, key=lambda x: x.get("score", 0))
    text = best.get("text", "")

    if re.match(r"^\d{4}-\d{2}-\d{2}$", text):
        return text

    from services.intent.handlers.leave_handler import _parse_start_date
    return _parse_start_date(text)


def extract_days(query: str) -> Optional[int]:
    """提取天数。"""
    entities = _gliner_extract(query, ["leave_type", "days"])
    days_list = [e for e in entities if e.get("label") == "days"]
    if not days_list:
        return None
    best = max(days_list, key=lambda x: x.get("score", 0))
    try:
        return int(best.get("text", "0"))
    except (ValueError, TypeError):
        logger.debug("days 提取失败: best=%r", best)


def extract_leave_type(query: str) -> Optional[str]:
    """提取请假类型。"""
    entities = _gliner_extract(query, ["leave_type", "days"])
    types = [e for e in entities if e.get("label") == "leave_type"]
    if not types:
        return None
    return max(types, key=lambda x: x.get("score", 0)).get("text")


def extract_amount(query: str) -> Optional[float]:
    """提取金额（报销专用）。"""
    entities = _gliner_extract(query, ["amount"])
    amounts = [e for e in entities if e.get("label") == "amount"]
    if not amounts:
        return None
    best = max(amounts, key=lambda x: x.get("score", 0))
    try:
        return float(best.get("text", "0"))
    except (ValueError, TypeError):
        logger.debug("amount 提取失败: best=%r", best)


def extract_entities(
    query: str,
    labels: Optional[List[str]] = None,
    threshold: float = 0.3,
) -> Dict[str, List[Dict[str, Any]]]:
    """统一实体提取（L1 语义解析）。"""
    labels = labels or ALL_LABELS
    _check_nlu_available()
    nlu = gliner_client.extract(query, labels=labels, threshold=threshold)
    result: Dict[str, List[Dict[str, Any]]] = {}
    for ent in nlu.get("entities", []):
        label = ent.get("label", "")
        if label:
            ent["source"] = "gliner"
            result.setdefault(label, []).append(ent)
    return result
