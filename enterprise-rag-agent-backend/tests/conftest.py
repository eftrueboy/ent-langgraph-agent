# -*- coding: utf-8 -*-
"""pytest 公共配置：内存会话、后端根目录在 sys.path。"""
import os
import re
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]

if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

os.environ.setdefault("MEMORY_BACKEND", "memory")

_RUNTIME_ALIAS_GUARD_PATHS = [
    BACKEND_ROOT / "services",
    BACKEND_ROOT / "tests",
]
_RUNTIME_ALIAS_GUARD_EXCLUDES = {
    BACKEND_ROOT / "services" / "intent" / "models_contract.py",
}
_RUNTIME_ALIAS_GUARD_PATTERNS = (
    re.compile(r"\b(result|restored|r2|intent_result|updated|input_ir|ir|low|medium)\s*\.\s*params\b"),
    re.compile(r"\b(result|restored|r2|intent_result|updated|input_ir|ir|low|medium)\s*\.\s*missing_fields\b"),
)


def _iter_runtime_alias_violations() -> list[str]:
    violations: list[str] = []
    for root in _RUNTIME_ALIAS_GUARD_PATHS:
        for path in root.rglob("*.py"):
            if any(part in {".venv", "__pycache__", "manual", "integration"} for part in path.parts):
                continue
            if path in _RUNTIME_ALIAS_GUARD_EXCLUDES:
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if any(pattern.search(line) for pattern in _RUNTIME_ALIAS_GUARD_PATTERNS):
                    rel = path.relative_to(BACKEND_ROOT)
                    violations.append(f"{rel}:{lineno}: {line.strip()}")
    return violations


def pytest_sessionstart(session):
    violations = _iter_runtime_alias_violations()
    if violations:
        joined = "\n".join(violations)
        raise pytest.UsageError(
            "IntentResult runtime alias usage is forbidden outside services/intent/models_contract.py:\n"
            f"{joined}"
        )


@pytest.fixture(scope="session", autouse=True)
def intent_reference_date():
    """相对日期（下周一等）以固定日期为锚，避免 CI 跨日导致 flaky。"""
    from services.intent.reference_date import set_reference_date

    set_reference_date("2026-05-25")
    yield
    set_reference_date(None)
