"""Global pytest fixtures ensuring hermetic SQLite/cache storage per test."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_awo_storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))
