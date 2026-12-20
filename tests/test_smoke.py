"""Phase 0 smoke tests verifying Python version, layout, and package imports."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REQUIRED_PACKAGES = [
    "src",
    "src.audio",
    "src.stt",
    "src.llm",
    "src.win32",
    "src.ui",
    "src.storage",
]

REQUIRED_FILES = [
    "AGENTS.md",
    "requirements.txt",
    "pyproject.toml",
    ".gitignore",
    "docs/plans/2026-12-20-localflow-implementation-plan.md",
]


def test_python_version_supported() -> None:
    assert sys.version_info >= (3, 11), (
        f"LocalFlow requires Python 3.11+, got {sys.version}"
    )


def test_package_imports() -> None:
    for pkg in REQUIRED_PACKAGES:
        module = importlib.import_module(pkg)
        assert module is not None


def test_required_project_files_exist() -> None:
    for rel_path in REQUIRED_FILES:
        target = PROJECT_ROOT / rel_path
        assert target.is_file(), f"Missing required project file: {target}"
