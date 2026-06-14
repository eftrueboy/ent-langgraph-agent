#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
第三阶段验证：enterprise 语料 + ingest + 澄清文案 + gate + RAG/多轮。

用法:
  python scripts/ops/phase3_verify.py
  python scripts/ops/phase3_verify.py --skip-ingest   # BGE 不可用时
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
    parser = argparse.ArgumentParser(description="Phase 3 verification")
    parser.add_argument("--skip-ingest", action="store_true")
    args = parser.parse_args()

    failed = 0

    if not args.skip_ingest:
        code = run([sys.executable, "ingest.py"])
        if code != 0:
            print("[WARN] ingest failed (BGE 8002 不可用时可 --skip-ingest 继续其余项)")
            failed += 1
    else:
        print("[SKIP] ingest.py")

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
        "tests/test_enterprise_doc_content.py",
        "tests/test_clarifications.py",
        "tests/test_rag_keyword_fallback.py",
        "tests/test_leave_multiturn_e2e.py",
        "tests/test_reimburse_multiturn_e2e.py",
    ):
        if run([sys.executable, "-m", "pytest", path, "-q"]) != 0:
            failed += 1

    if failed:
        print(f"\n[FAIL] phase3_verify: {failed} step(s) failed")
        return 1
    print("\n[OK] phase3_verify: all steps passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
