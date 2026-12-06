"""Advisory file lock ensuring only a single bot writer process runs at once."""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
from typing import TextIO

from src.core.errors import ProcessLockError


class ProcessLock:
    """Non-blocking exclusive flock wrapper for Linux single-instance enforcement."""

    def __init__(self, lock_path: str | Path) -> None:
        self.lock_path = Path(lock_path)
        self._handle: TextIO | None = None

    def acquire(self) -> None:
        if self._handle is not None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise ProcessLockError(
                f"Proses bot lain sudah berjalan (lock aktif di {self.lock_path})."
            ) from exc
        except OSError as exc:
            handle.close()
            raise ProcessLockError(f"Gagal memperoleh lock file {self.lock_path}: {exc}") from exc

        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        self._handle = handle

    def release(self) -> None:
        if self._handle is None:
            return
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> ProcessLock:
        self.acquire()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.release()
