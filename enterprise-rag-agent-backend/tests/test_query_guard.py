# -*- coding: utf-8 -*-
import pytest

from services.query_guard import validate_query, QueryValidationError


def test_validate_ok():
    assert validate_query("  张三工资  ") == "张三工资"


def test_empty_raises():
    with pytest.raises(QueryValidationError) as exc:
        validate_query("   ")
    assert exc.value.code == "query_empty"


def test_too_long_raises():
    with pytest.raises(QueryValidationError) as exc:
        validate_query("x" * 2001)
    assert exc.value.code == "query_too_long"
