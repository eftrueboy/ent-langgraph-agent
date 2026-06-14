#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""恢复 HR 示例基线数据（手工 /ask 测试后执行）。

用法:
  python scripts/ops/reset_hr_sample.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.db_init import init_database, reset_sample_data


def main() -> int:
    init_database()
    reset_sample_data()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
