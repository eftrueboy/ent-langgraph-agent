#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""兼容入口 → scripts/cli/calibrate_embedding.py"""
import scripts.cli.calibrate_embedding as _impl

for _name in dir(_impl):
    if not _name.startswith("__"):
        globals()[_name] = getattr(_impl, _name)

if __name__ == "__main__":
    raise SystemExit(_impl.main())
