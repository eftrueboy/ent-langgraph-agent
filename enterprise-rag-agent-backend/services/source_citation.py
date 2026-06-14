# -*- coding: utf-8 -*-
"""答案来源展示：用文件名替代内部「文档N」编号"""
from __future__ import annotations

import re
from typing import Dict, List, Optional


def unique_filenames(sources: List[str]) -> List[str]:
    return list(dict.fromkeys(s for s in sources if s))


def suggested_rag_source_line(sources: List[str]) -> str:
    files = unique_filenames(sources)
    if not files:
        return "知识库检索结果"
    return f"知识库检索结果（{'、'.join(files)}）"


def normalize_answer_sources(
    text: str,
    source_mapping: Optional[Dict[str, str]] = None,
    sources: Optional[List[str]] = None,
) -> str:
    """将答案中的「文档1」等内部编号替换为真实文件名。"""
    if not text:
        return text
    out = text
    mapping = dict(source_mapping or {})

    if mapping:
        for key in sorted(mapping.keys(), key=lambda k: len(k), reverse=True):
            out = out.replace(key, mapping[key])
        for i in range(1, 21):
            for fmt in (f"文档{i}", f"文档 {i}"):
                if fmt in mapping:
                    out = out.replace(fmt, mapping[fmt])

    def _repl_doc_num(m: re.Match) -> str:
        num = m.group(1)
        return mapping.get(f"文档{num}") or mapping.get(f"文档 {num}") or m.group(0)

    out = re.sub(r"文档\s*(\d+)", _repl_doc_num, out)

    def _dedupe_paren(m: re.Match) -> str:
        inner = m.group(1)
        parts = re.split(r"[、,，\s]+", inner)
        names: List[str] = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            names.append(mapping.get(p, p))
        unique = unique_filenames(names)
        if not unique:
            return m.group(0)
        return f"知识库检索结果（{'、'.join(unique)}）"

    out = re.sub(
        r"知识库检索结果[（(]([^）)]+)[）)]",
        _dedupe_paren,
        out,
    )

    return out
