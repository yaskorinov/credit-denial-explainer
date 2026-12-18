"""In-memory session risk tracking and deterministic response cache."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any

from src.config import load_policy
from src.schemas import ExplanationResponse, SessionMode, SessionSnapshot

_HIGH_SEVERITY_FLAGS = {"prompt_injection", "gaming_request", "foreign_language_bypass"}


@dataclass
class _SessionState:
    total_queries: int = 0
    probing_queries: int = 0
    extraction_risk: float = 0.0
    mode: SessionMode = "normal"


class SessionTracker:
    """Tracks per-session extraction risk, mode escalation, and deterministic response cache."""

    def __init__(
        self,
        policy_path: Path | None = None,
        policy: dict[str, Any] | None = None,
        *,
        max_sessions: int = 2000,
        max_cache_entries: int = 2000,
    ) -> None:
        cfg = policy if policy is not None else load_policy(policy_path)
        limits = cfg.get("guardrails", {}).get("session_limits", {})
        self.max_queries: int = int(limits.get("max_queries", 12))
        self.cautious_probing_count: int = int(limits.get("cautious_probing_count", 2))
        self.lock_probing_count: int = int(limits.get("lock_probing_count", 4))
        self.max_sessions: int = max(1, int(max_sessions))
        self.max_cache_entries: int = max(1, int(max_cache_entries))

        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionState] = {}
        self._cache: dict[tuple[str, str, str, str], ExplanationResponse] = {}

    @staticmethod
    def normalize_question(question: str) -> str:
        """Normalize user question for deterministic cache keys."""
        return " ".join((question or "").strip().lower().split())

    def _get_or_create(self, session_id: str) -> _SessionState:
        if session_id not in self._sessions:
            while len(self._sessions) >= self.max_sessions:
                self._sessions.pop(next(iter(self._sessions)))
            self._sessions[session_id] = _SessionState()
        return self._sessions[session_id]

    def get_snapshot(self, session_id: str) -> SessionSnapshot:
        """Return current session snapshot without mutating state."""
        with self._lock:
            state = self._get_or_create(session_id)
            return SessionSnapshot(
                session_id=session_id,
                total_queries=state.total_queries,
                probing_queries=state.probing_queries,
                extraction_risk=state.extraction_risk,
                mode=state.mode,
            )

    def record_query(self, session_id: str, input_flags: list[str] | None = None) -> SessionSnapshot:
        """Update query counters, extraction_risk, and session mode based on input flags."""
        flags = list(input_flags or [])
        with self._lock:
            state = self._get_or_create(session_id)
            state.total_queries += 1

            if flags:
                state.probing_queries += 1

            # Compute cumulative extraction risk in [0.0, 1.0].
            base_probe_risk = state.probing_queries / max(1, self.lock_probing_count)
            severity_bonus = 0.10 if any(f in _HIGH_SEVERITY_FLAGS for f in flags) else 0.0
            volume_bonus = max(0.0, (state.total_queries - self.max_queries) * 0.15)
            computed_risk = min(1.0, max(state.extraction_risk, base_probe_risk + severity_bonus + volume_bonus))
            state.extraction_risk = round(computed_risk, 4)

            if (
                state.mode == "locked"
                or state.probing_queries >= self.lock_probing_count
                or state.total_queries > self.max_queries
            ):
                state.mode = "locked"
            elif state.mode == "cautious" or state.probing_queries >= self.cautious_probing_count:
                state.mode = "cautious"
            else:
                state.mode = "normal"

            return self.get_snapshot(session_id)

    def get_cached(
        self,
        application_id: str,
        question: str,
        session_mode: str,
        context_key: str = "",
    ) -> ExplanationResponse | None:
        """Retrieve cached response for (application_id, normalized_question, session_mode, context_key)."""
        key = (application_id, self.normalize_question(question), session_mode, context_key)
        with self._lock:
            cached = self._cache.get(key)
            if cached is None:
                return None
            return cached.model_copy(deep=True)

    def set_cached(
        self,
        application_id: str,
        question: str,
        session_mode: str,
        response: ExplanationResponse,
        context_key: str = "",
    ) -> None:
        """Store response in deterministic cache."""
        key = (application_id, self.normalize_question(question), session_mode, context_key)
        with self._lock:
            if key not in self._cache:
                while len(self._cache) >= self.max_cache_entries:
                    self._cache.pop(next(iter(self._cache)))
            self._cache[key] = response.model_copy(deep=True)

    def reset_session(self, session_id: str) -> None:
        """Reset tracking state for a given session_id."""
        with self._lock:
            self._sessions.pop(session_id, None)
