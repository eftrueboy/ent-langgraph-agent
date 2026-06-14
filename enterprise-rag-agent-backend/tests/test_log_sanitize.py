# -*- coding: utf-8 -*-
from utils.log_sanitize import sanitize_query_for_log, sanitize_text


def test_mask_phone():
    s = sanitize_text("请联系13812345678办理")
    assert "13812345678" not in s
    assert "****" in s


def test_truncate_long_query():
    q = "a" * 300
    s = sanitize_query_for_log(q, max_len=50)
    assert len(s) <= 51
    assert s.endswith("…")
