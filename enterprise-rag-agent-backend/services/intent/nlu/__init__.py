# -*- coding: utf-8 -*-
"""
NLU 语义解析子包（L1 语义解析层）。

统一接入外部 GLiNER 服务，提供：
- 命名实体识别（NER）：person, date, days, leave_type, money, ...
- 实体后处理：去重、过滤、映射为业务标签
- 替换 6 个独立的姓名/日期提取函数
"""
from __future__ import annotations
