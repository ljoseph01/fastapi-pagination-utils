from pathlib import Path

from mypy import api

ROOT = Path(__file__).resolve().parent.parent


def test_paginate_query_typing():
    """Run mypy over typing_checks.py so typing regressions fail the suite"""
    stdout, stderr, exit_status = api.run([
        "--config-file", str(ROOT / "pyproject.toml"),
        "--cache-dir", str(ROOT / ".mypy_cache"),
        str(ROOT / "tests" / "typing_checks.py"),
    ])

    assert exit_status == 0, stdout + stderr
