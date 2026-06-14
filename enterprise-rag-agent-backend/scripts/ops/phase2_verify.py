#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
第二阶段验证：防回归（闸门集成 + G1 + 黄金集 + 多轮 E2E）。

用法:
  python scripts/ops/phase2_verify.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def run(cmd: list[str], *, cwd: Path | None = None) -> int:
    print(f"\n>>> {' '.join(cmd)}")
    return subprocess.call(cmd, cwd=cwd or ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 verification")
    parser.parse_args()

    failed = 0

    if run([sys.executable, "-m", "pytest", "-m", "gate", "-q"]) != 0:
        failed += 1

    if (
        run(
            [
                sys.executable,
                "evaluate_intent.py",
                "--tiers",
                "smoke,core",
                "--offline",
            ]
        )
        != 0
    ):
        failed += 1

    for path in (
        "tests/test_call_tool_gate_integration.py",
        "tests/test_dialogue_manager_g1.py",
        "tests/test_leave_multiturn_e2e.py",
        "tests/test_reimburse_multiturn_e2e.py",
    ):
        if run([sys.executable, "-m", "pytest", path, "-q"]) != 0:
            failed += 1

    if failed:
        print(f"\n[FAIL] phase2_verify: {failed} step(s) failed")
        return 1
    print("\n[OK] phase2_verify: all steps passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
