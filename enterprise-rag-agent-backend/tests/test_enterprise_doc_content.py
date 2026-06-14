# -*- coding: utf-8 -*-
"""enterprise/ 语料关键内容（不依赖向量库）。"""
from __future__ import annotations

from pathlib import Path

import pytest

from rag.document_loader import list_ingest_files

ROOT = Path(__file__).resolve().parents[1]
LEAVE_DOC = ROOT / "data" / "documents" / "enterprise" / "人事" / "员工休假管理制度.txt"


@pytest.mark.gate
def test_enterprise_ingest_file_count():
    files = list_ingest_files()
    names = {f.name for f in files}
    assert len(files) >= 4
    assert "报销制度与流程.txt" in names
    assert "员工休假管理制度.txt" in names
    assert "考勤管理制度.txt" in names
    assert "员工手册.txt" in names


@pytest.mark.gate
@pytest.mark.parametrize(
    "phrase",
    [
        "10 个工作日",
        "婚假",
        "病假",
        "3 天带薪病假",
        "请假流程",
    ],
)
def test_leave_policy_doc_covers_rag_topics(phrase: str):
    text = LEAVE_DOC.read_text(encoding="utf-8")
    assert phrase in text


@pytest.mark.gate
def test_leave_policy_aligns_with_tool_defaults():
    """与 approval_tool 默认年假/病假天数一致。"""
    text = LEAVE_DOC.read_text(encoding="utf-8")
    assert "10 个工作日" in text
    assert "3 天带薪病假" in text
