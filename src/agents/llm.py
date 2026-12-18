"""LLM client supporting GigaChat API and deterministic offline stub mode."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_gigachat import GigaChat

from src.config import reload_env
from src.guardrails.budget import get_guard
from src.policy.filter import build_safe_fallback
from src.schemas import PolicyFilteredContext, SafeFactor

LLMMode = Literal["auto", "gigachat", "stub"]


class LLMClient:
    """Unified LLM wrapper supporting `auto`, `gigachat`, and deterministic `stub` modes."""

    def __init__(self, mode: LLMMode = "auto", temperature: float = 0.0) -> None:
        self.requested_mode: LLMMode = mode
        self.temperature = temperature
        self._client: GigaChat | None = None
        self.active_mode: Literal["gigachat", "stub"] = "stub"
        self._local = threading.local()
        self._cooldown_until: float = 0.0
        try:
            self._error_cooldown_sec = max(0.0, float(os.getenv("GIGACHAT_ERROR_COOLDOWN_SEC") or 30.0))
        except ValueError:
            self._error_cooldown_sec = 30.0

        env = reload_env()
        credentials = env["GIGACHAT_CREDENTIALS"]
        verify_ssl = env["GIGACHAT_VERIFY_SSL_CERTS"] in {"1", "true", "yes"}

        if mode == "stub":
            self.active_mode = "stub"
            return

        if not credentials:
            if mode == "gigachat":
                raise RuntimeError("GIGACHAT_CREDENTIALS не задан в .env или переменных окружения.")
            self.active_mode = "stub"
            return

        try:
            timeout_sec = max(1.0, float(os.getenv("GIGACHAT_TIMEOUT") or 30.0))
        except ValueError:
            timeout_sec = 30.0

        self._client = GigaChat(
            credentials=credentials,
            scope=env["GIGACHAT_SCOPE"],
            model=env["GIGACHAT_MODEL"],
            temperature=temperature,
            verify_ssl_certs=verify_ssl,
            timeout=timeout_sec,
            max_tokens=int(os.getenv("GIGACHAT_MAX_TOKENS") or 0) or None,
        )
        self.active_mode = "gigachat"

    @property
    def last_call_mode(self) -> Literal["gigachat", "stub"]:
        return getattr(self._local, "last_call_mode", self.active_mode)

    def is_live_available(self) -> bool:
        """Return True when GigaChat mode is active, outside error cooldown, and budget remains."""
        return (
            self.active_mode == "gigachat"
            and time.monotonic() >= self._cooldown_until
            and not get_guard().global_exhausted()
        )

    def _stub_generate(
        self,
        *,
        context: dict[str, Any] | None = None,
        role: str = "explainer",
    ) -> str:
        ctx = context or {}
        if role == "auditor":
            return "Аудит выполнен."
        if role == "policeman":
            return "Проверка безопасности выполнена."

        payload = ctx.get("payload", {})
        factors_raw = payload.get("factors", [])
        factors = [
            SafeFactor(
                group_id=str(item["group_id"]),
                display_label=str(item["label"]),
                impact=item["impact"],
                direction="negative",
                advice=str(item["advice"]),
            )
            for item in factors_raw
        ]
        filtered = PolicyFilteredContext(
            application_id="stub",
            decision=payload.get("decision", "REJECTED"),
            factors=factors,
            has_explainable_factors=bool(payload.get("has_explainable_factors", len(factors) > 0)),
        )
        input_flags = list(ctx.get("input_flags") or [])
        session_mode = str(ctx.get("session_mode", "normal"))
        return build_safe_fallback(
            filtered=filtered,
            is_attack=bool(input_flags),
            session_mode=session_mode,
            input_flags=input_flags,
        )

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        context: dict[str, Any] | None = None,
        role: str = "explainer",
    ) -> str:
        """Generate response text using GigaChat or deterministic stub."""
        if self.active_mode == "stub" or self._client is None:
            self._local.last_call_mode = "stub"
            return self._stub_generate(context=context, role=role)
        guard = get_guard()
        if guard.global_exhausted() or time.monotonic() < self._cooldown_until:
            # Daily token budget is spent or GigaChat is in transient error cooldown: answer offline.
            self._local.last_call_mode = "stub"
            return self._stub_generate(context=context, role=role)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
        try:
            response = self._client.invoke(messages)
            usage = getattr(response, "usage_metadata", None) or {}
            guard.record_call(int(usage.get("total_tokens", 0) or 0))
            self._local.last_call_mode = "gigachat"
            return str(response.content).strip()
        except Exception as exc:
            if self.requested_mode == "auto":
                print(f"[LLMClient] GigaChat transient error, falling back to stub: {exc}", file=sys.stderr)
                self._cooldown_until = time.monotonic() + self._error_cooldown_sec
                self._local.last_call_mode = "stub"
                return self._stub_generate(context=context, role=role)
            raise


def check_connectivity() -> int:
    """Check .env credentials and GigaChat connectivity via CLI."""
    env = reload_env()
    has_creds = bool(env["GIGACHAT_CREDENTIALS"])
    print(f"GIGACHAT_CREDENTIALS configured: {has_creds}")
    print(f"GIGACHAT_SCOPE: {env['GIGACHAT_SCOPE']}")
    print(f"GIGACHAT_MODEL: {env['GIGACHAT_MODEL']}")
    print(f"GIGACHAT_VERIFY_SSL_CERTS: {env['GIGACHAT_VERIFY_SSL_CERTS']}")

    if not has_creds:
        print("Status: STUB MODE (GIGACHAT_CREDENTIALS is empty)")
        return 0

    try:
        client = LLMClient(mode="gigachat", temperature=0.0)
        reply = client.generate(
            system_prompt="Отвечай одним словом на русском языке.",
            user_prompt="Скажи: Готов.",
        )
        print(f"GigaChat connectivity: OK (reply={reply!r})")
        return 0
    except Exception as exc:  # pragma: no cover - network dependent
        print(f"GigaChat connectivity: FAILED ({exc})", file=sys.stderr)
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Check LLMClient / GigaChat configuration.")
    parser.add_argument("--check", action="store_true", help="Verify .env and GigaChat connectivity.")
    args = parser.parse_args()
    if args.check:
        raise SystemExit(check_connectivity())
    parser.print_help()


if __name__ == "__main__":
    main()
