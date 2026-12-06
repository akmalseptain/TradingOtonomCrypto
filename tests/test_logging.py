"""Tests for secret-redacting rotating logger and single-instance process lock."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.core.errors import ProcessLockError
from src.core.lock import ProcessLock
from src.core.logging_setup import setup_logging


def test_logging_redacts_secrets_and_writes_utc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EXCHANGE_API_SECRET", "super_secret_xyz_999")
    logger = setup_logging(logs_dir=tmp_path, level="DEBUG", logger_name="test_redactor")

    logger.info("Connecting with secret value super_secret_xyz_999")
    logger.warning("Header Authorization: Bearer abcdef123456 token=mysecret_tok")
    for handler in list(logger.handlers):
        handler.flush()
        handler.close()
        logger.removeHandler(handler)

    content = (tmp_path / "bot.log").read_text(encoding="utf-8")
    assert "super_secret_xyz_999" not in content
    assert "abcdef123456" not in content
    assert "mysecret_tok" not in content
    assert "***REDACTED***" in content
    assert "Z | INFO |" in content


def test_process_lock_prevents_double_acquire(tmp_path: Path) -> None:
    lock_path = tmp_path / "bot.lock"
    lock1 = ProcessLock(lock_path)
    lock2 = ProcessLock(lock_path)

    with lock1:
        assert str(lock1.lock_path.read_text(encoding="utf-8").strip()).isdigit()
        with pytest.raises(ProcessLockError, match="sudah berjalan"):
            lock2.acquire()

    # After release, second instance can acquire cleanly.
    with lock2:
        assert lock_path.exists()
