# -*- coding: utf-8 -*-
import pytest

from config import Config, validate_runtime_config


@pytest.mark.gate
def test_memory_backend_defaults_to_memory():
    assert Config.MEMORY_BACKEND == "memory"


@pytest.mark.gate
def test_validate_runtime_config_dev_defaults_ok():
    validate_runtime_config(strict=False)
