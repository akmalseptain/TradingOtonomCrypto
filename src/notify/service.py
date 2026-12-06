"""Notification dispatcher storing every event to SQLite before delivery."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from src.core.clock import Clock, SystemClock
from src.core.config import BotConfig
from src.core.models import NotificationType, Signal
from src.notify.base import Notifier, format_signal_notification, urgency_for_event
from src.notify.notifiers import DesktopNotifier, LogNotifier, TelegramNotifier
from src.storage.database import Database


class NotificationService:
    """Persists all alerts in SQLite notifications table and fans out to configured backends."""

    def __init__(
        self,
        db: Database,
        config: BotConfig,
        *,
        notifiers: Sequence[Notifier] | None = None,
        clock: Clock | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self.db = db
        self.config = config
        self.clock: Clock = clock if clock is not None else SystemClock()
        self._logger = logger or logging.getLogger("trading_bot.notify")

        if notifiers is not None:
            self.notifiers: list[Notifier] = list(notifiers)
        else:
            self.notifiers = [LogNotifier(self._logger)]
            if config.notify.desktop or config.notify.sound:
                self.notifiers.append(
                    DesktopNotifier(
                        enable_desktop=config.notify.desktop,
                        enable_sound=config.notify.sound,
                        logger=self._logger,
                    )
                )
            if config.notify.telegram_enabled:
                self.notifiers.append(TelegramNotifier(enabled=True, logger=self._logger))

    def notify(
        self,
        event_type: NotificationType,
        title: str,
        body: str,
        *,
        ts: int | None = None,
    ) -> int:
        event_ts = int(self.clock.now_ts()) if ts is None else int(ts)
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO notifications (ts, type, title, body, read)
                VALUES (?, ?, ?, ?, 0);
                """,
                (event_ts, event_type.value, title, body),
            )
            notif_id = int(cursor.lastrowid or 0)

        urgency = urgency_for_event(event_type)
        for backend in self.notifiers:
            try:
                backend.send(event_type, title, body, urgency=urgency)
            except Exception as exc:
                self._logger.warning(
                    "Backend notifikasi gagal (%s): %s", type(backend).__name__, exc
                )

        return notif_id

    def notify_signal(self, signal: Signal, *, extra_note: str | None = None) -> int:
        title, body = format_signal_notification(signal, self.config.timezone)
        if extra_note:
            body = f"{body}\n{extra_note}"
        return self.notify(NotificationType.SIGNAL_ENTRY, title, body, ts=signal.ts)

    def list_notifications(
        self,
        *,
        unread_only: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            if unread_only:
                rows = conn.execute(
                    """
                    SELECT id, ts, type, title, body, read
                    FROM notifications
                    WHERE read = 0
                    ORDER BY ts DESC, id DESC
                    LIMIT ?;
                    """,
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, ts, type, title, body, read
                    FROM notifications
                    ORDER BY ts DESC, id DESC
                    LIMIT ?;
                    """,
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def mark_read(self, notif_id: int) -> None:
        with self.db.transaction() as conn:
            conn.execute("UPDATE notifications SET read = 1 WHERE id = ?;", (notif_id,))

    def mark_all_read(self) -> None:
        with self.db.transaction() as conn:
            conn.execute("UPDATE notifications SET read = 1 WHERE read = 0;")
