# -*- coding: utf-8 -*-
"""P4-17：文档入库范围仅 enterprise/。"""
import pytest

from config import Config
from rag.document_loader import get_ingest_root, list_ingest_files


@pytest.mark.gate
def test_ingest_root_is_enterprise():
    assert get_ingest_root() == Config.INGEST_DOCUMENT_DIR
    assert get_ingest_root().name == "enterprise"


@pytest.mark.gate
def test_list_ingest_files_excludes_dev_folder():
    files = list_ingest_files()
    names = {f.name for f in files}
    assert "报销制度与流程.txt" in names
    assert "OpenClaw-Windows11安装.txt" not in names
    for f in files:
        assert "_dev" not in f.parts
