"""Cross-platform non-blocking alert sound controller."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional


class AlarmController:
    """Plays non-blocking audio alerts with cooldown to prevent thread flooding."""

    def __init__(
        self,
        alarm_path: Optional[str | Path] = None,
        cooldown_seconds: float = 2.5,
        enabled: bool = True,
    ) -> None:
        self.alarm_path = Path(alarm_path) if alarm_path else None
        self.cooldown_seconds = cooldown_seconds
        self.enabled = enabled
        self._lock = threading.Lock()
        self._last_triggered: Optional[float] = None
        self._is_playing = False

    def trigger(self, message: str = "Drowsiness alert") -> bool:
        """Play an alert sound asynchronously if enabled and past cooldown."""
        if not self.enabled:
            return False

        now = time.monotonic()
        with self._lock:
            if self._is_playing or (
                self._last_triggered is not None
                and (now - self._last_triggered) < self.cooldown_seconds
            ):
                return False
            self._is_playing = True
            self._last_triggered = now

        thread = threading.Thread(target=self._play_safe, args=(message,), daemon=True)
        thread.start()
        return True

    def _play_safe(self, message: str) -> None:
        try:
            self._play_platform_sound(message)
        finally:
            with self._lock:
                self._is_playing = False

    def _play_platform_sound(self, message: str) -> None:
        has_file = self.alarm_path is not None and self.alarm_path.is_file()

        if sys.platform == "darwin":
            if has_file and shutil.which("afplay"):
                subprocess.run(["afplay", str(self.alarm_path)], check=False)
                return
            system_ping = Path("/System/Library/Sounds/Ping.aiff")
            if system_ping.is_file() and shutil.which("afplay"):
                subprocess.run(["afplay", str(system_ping)], check=False)
                return
        elif sys.platform.startswith("linux"):
            if has_file:
                for player in ("aplay", "paplay", "ffplay"):
                    if shutil.which(player):
                        cmd = [player, str(self.alarm_path)]
                        if player == "ffplay":
                            cmd = [player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(self.alarm_path)]
                        subprocess.run(cmd, check=False)
                        return
        elif sys.platform == "win32":
            try:
                import winsound

                if has_file:
                    winsound.PlaySound(str(self.alarm_path), winsound.SND_FILENAME)
                else:
                    winsound.Beep(1000, 400)
                return
            except Exception:
                pass

        # Universal non-crashing terminal bell fallback
        print(f"\a[ALERT] {message}")
