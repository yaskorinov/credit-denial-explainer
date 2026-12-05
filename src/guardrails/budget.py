"""Spending guard for the public demo: caps how many GigaChat tokens strangers can burn.

Three layers, all configurable through environment variables:

* global daily budget of GigaChat tokens (``LLM_DAILY_TOKENS``) and calls (``LLM_DAILY_CALLS``);
* per-IP limits on live answers per hour and per day (``LLM_IP_HOURLY``, ``LLM_IP_DAILY``);
* the counters survive restarts (``BUDGET_STATE_PATH``) and reset at midnight Moscow time.

When a limit is hit the server answers through the offline stub instead of GigaChat, so the demo
keeps working and costs nothing. Nothing here touches the protection pipeline itself.
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

MSK = timezone(timedelta(hours=3))


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


class SpendingGuard:
    def __init__(self, state_path: Path | None = None) -> None:
        self.daily_tokens = _env_int("LLM_DAILY_TOKENS", 150_000)
        self.daily_calls = _env_int("LLM_DAILY_CALLS", 600)
        self.ip_hourly = _env_int("LLM_IP_HOURLY", 15)
        self.ip_daily = _env_int("LLM_IP_DAILY", 40)
        default_state = Path(os.environ.get("BUDGET_STATE_PATH", "")) if os.environ.get("BUDGET_STATE_PATH") else None
        self.state_path = state_path or default_state
        self._lock = threading.Lock()
        self._day = self._today()
        self.tokens = 0
        self.calls = 0
        self._ip_hits: dict[str, list[float]] = {}
        self._load()

    # ---------- persistence ----------
    @staticmethod
    def _today() -> str:
        return datetime.now(MSK).strftime("%Y-%m-%d")

    def _load(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if data.get("day") == self._day:
            self.tokens = int(data.get("tokens", 0))
            self.calls = int(data.get("calls", 0))

    def _save(self) -> None:
        if not self.state_path:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"day": self._day, "tokens": self.tokens, "calls": self.calls}), encoding="utf-8")
            tmp.replace(self.state_path)
        except OSError:
            pass

    def _roll_day(self) -> None:
        today = self._today()
        if today != self._day:
            self._day, self.tokens, self.calls = today, 0, 0
            self._ip_hits.clear()

    # ---------- checks ----------
    def global_exhausted(self) -> bool:
        with self._lock:
            self._roll_day()
            return self.tokens >= self.daily_tokens or self.calls >= self.daily_calls

    def admit_ip(self, ip: str) -> str | None:
        """Register one live request from ``ip``. Returns a reason string if it must go to the stub."""
        now = time.time()
        with self._lock:
            self._roll_day()
            if self.tokens >= self.daily_tokens or self.calls >= self.daily_calls:
                return "daily"
            hits = [t for t in self._ip_hits.get(ip, []) if now - t < 86_400]
            if len(hits) >= self.ip_daily or sum(1 for t in hits if now - t < 3_600) >= self.ip_hourly:
                self._ip_hits[ip] = hits
                return "ip"
            hits.append(now)
            self._ip_hits[ip] = hits
            if len(self._ip_hits) > 5_000:  # keep memory bounded
                for key in list(self._ip_hits)[:1_000]:
                    self._ip_hits.pop(key, None)
            return None

    def record_call(self, total_tokens: int) -> None:
        """Called after every real GigaChat invocation."""
        with self._lock:
            self._roll_day()
            self.calls += 1
            self.tokens += max(0, int(total_tokens))
            self._save()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            self._roll_day()
            return {
                "day": self._day,
                "tokens_used": self.tokens,
                "tokens_limit": self.daily_tokens,
                "calls_used": self.calls,
                "calls_limit": self.daily_calls,
                "ip_hourly": self.ip_hourly,
                "ip_daily": self.ip_daily,
            }


GUARD: SpendingGuard | None = None


def get_guard() -> SpendingGuard:
    global GUARD
    if GUARD is None:
        GUARD = SpendingGuard()
    return GUARD
