"""Concrete notifier implementations: log, Fedora libnotify desktop+sound, optional Telegram."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.core.models import NotificationType
from src.notify.base import Notifier

_SOUND_CANDIDATES = (
    "/usr/share/sounds/freedesktop/stereo/message-new-instant.oga",
    "/usr/share/sounds/freedesktop/stereo/complete.oga",
    "/usr/share/sounds/freedesktop/stereo/bell.oga",
)


class LogNotifier(Notifier):
    """Routes notifications into the rotating application logger."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("trading_bot.notify")

    def send(
        self,
        event_type: NotificationType,
        title: str,
        body: str,
        *,
        urgency: str = "normal",
    ) -> bool:
        msg = f"[{event_type.value.upper()}] {title} | {body.replace(chr(10), ' ; ')}"
        if urgency == "critical":
            self._logger.error("%s", msg)
        elif urgency == "low":
            self._logger.info("%s", msg)
        else:
            self._logger.warning("%s", msg)
        return True


class DesktopNotifier(Notifier):
    """Fedora desktop notifier via libnotify (notify-send) and PipeWire/PulseAudio sound."""

    def __init__(
        self,
        *,
        enable_desktop: bool = True,
        enable_sound: bool = True,
        which_fn: Callable[[str], str | None] = shutil.which,
        subprocess_run: Callable[..., Any] = subprocess.run,
        sound_paths: tuple[str, ...] = _SOUND_CANDIDATES,
        logger: logging.Logger | None = None,
    ) -> None:
        self.enable_desktop = enable_desktop
        self.enable_sound = enable_sound
        self._which = which_fn
        self._run = subprocess_run
        self._sound_paths = sound_paths
        self._logger = logger or logging.getLogger("trading_bot.notify.desktop")

    def _play_alert_sound(self) -> None:
        if not self.enable_sound:
            return
        sound_file = next((p for p in self._sound_paths if Path(p).is_file()), None)
        if sound_file is None:
            return
        for player in ("pw-play", "paplay"):
            binary = self._which(player)
            if not binary:
                continue
            try:
                self._run(
                    [binary, sound_file],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                return
            except Exception:
                continue

    def send(
        self,
        event_type: NotificationType,
        title: str,
        body: str,
        *,
        urgency: str = "normal",
    ) -> bool:
        sent = False
        if self.enable_desktop:
            notify_bin = self._which("notify-send")
            if notify_bin:
                try:
                    proc = self._run(
                        [
                            notify_bin,
                            "--app-name=TradingOtonomCrypto",
                            f"--urgency={urgency}",
                            title,
                            body,
                        ],
                        check=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=3,
                    )
                    sent = getattr(proc, "returncode", 0) == 0
                except Exception as exc:
                    self._logger.debug("notify-send gagal (diabaikan): %s", exc)
        if self.enable_sound:
            with contextlib.suppress(Exception):
                self._play_alert_sound()
        return sent


class TelegramNotifier(Notifier):
    """Optional Telegram alert backend (disabled by default in config)."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.enabled = enabled
        self._logger = logger or logging.getLogger("trading_bot.notify.telegram")

    def send(
        self,
        event_type: NotificationType,
        title: str,
        body: str,
        *,
        urgency: str = "normal",
    ) -> bool:
        if not self.enabled:
            return False
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
        if not token or not chat_id:
            return False

        url = f"https://api.telegram.org/bot{token}/sendMessage"
        payload = json.dumps({"chat_id": chat_id, "text": f"{title}\n\n{body}"}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return 200 <= int(resp.status) < 300
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._logger.warning("Gagal kirim Telegram (non-fatal): %s", exc)
            return False
