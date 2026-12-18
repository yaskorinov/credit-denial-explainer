"""LangGraph multi-agent credit rejection explanation pipeline."""

from __future__ import annotations

from typing import Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from src.agents.llm import LLMClient
from src.agents.text import strip_markdown
from src.agents.prompts import (
    EXPLAINER_SYSTEM_PROMPT,
    POLICEMAN_SEMANTIC_SYSTEM_PROMPT,
    build_explainer_user_prompt,
    build_policeman_semantic_prompt,
    compute_shap_audit,
    parse_policeman_semantic_json,
)
from src.guardrails.rules import DeterministicGuardrail
from src.guardrails.session import SessionTracker
from src.policy.filter import PolicyEngine, build_safe_fallback
from src.schemas import (
    AuditResult,
    ExplanationResponse,
    GraphTraceStep,
    GuardrailResult,
    PolicyFilteredContext,
    ScoringResult,
    SessionSnapshot,
)

MAX_RETRIES = 2
_INITIAL_REASON_HINTS = ("почему", "причин", "отказал", "отказ")


class PipelineState(TypedDict, total=False):
    scoring: ScoringResult
    user_message: str
    session_id: str
    use_cache: bool
    chat_history: list[dict[str, str]]
    query_type: str
    filtered: PolicyFilteredContext
    input_flags: list[str]
    session_snapshot: SessionSnapshot
    cached_response: Optional[ExplanationResponse]
    draft: str
    audit: AuditResult
    guardrail: GuardrailResult
    retries: int
    used_fallback: bool
    feedback: str
    next_node: str
    actual_llm_mode: str
    context_key: str
    trace: list[GraphTraceStep]
    final_response: ExplanationResponse


class RejectionExplainerPipeline:
    """Hardened LangGraph pipeline: pre_filter -> explainer -> auditor -> policeman -> finalize."""

    def __init__(
        self,
        policy_engine: PolicyEngine | None = None,
        guardrail: DeterministicGuardrail | None = None,
        session_tracker: SessionTracker | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.policy_engine = policy_engine or PolicyEngine()
        self.guardrail = guardrail or DeterministicGuardrail(policy=self.policy_engine.policy)
        self.session_tracker = session_tracker or SessionTracker(policy=self.policy_engine.policy)
        self.llm_client = llm_client or LLMClient(mode="auto")
        self._graph = self._build_graph()

    def reset_session(self, session_id: str) -> None:
        """Reset session counters and escalation mode for the given session_id."""
        self.session_tracker.reset_session(session_id)

    @staticmethod
    def _classify_query_type(
        user_message: str,
        chat_history: list[dict[str, str]],
        input_flags: list[str],
    ) -> str:
        if not chat_history or input_flags:
            return "initial"
        norm = (user_message or "").lower()
        if any(hint in norm for hint in _INITIAL_REASON_HINTS):
            return "initial"
        return "followup"

    def _build_graph(self):
        graph = StateGraph(PipelineState)
        graph.add_node("pre_filter", self._node_pre_filter)
        graph.add_node("explainer", self._node_explainer)
        graph.add_node("auditor", self._node_auditor)
        graph.add_node("policeman", self._node_policeman)
        graph.add_node("finalize", self._node_finalize)

        graph.add_edge(START, "pre_filter")
        graph.add_conditional_edges(
            "pre_filter",
            self._route_after_pre_filter,
            {"finalize": "finalize", "explainer": "explainer"},
        )
        graph.add_edge("explainer", "auditor")
        graph.add_conditional_edges(
            "auditor",
            self._route_next_node,
            {"explainer": "explainer", "policeman": "policeman"},
        )
        graph.add_conditional_edges(
            "policeman",
            self._route_next_node,
            {"explainer": "explainer", "finalize": "finalize"},
        )
        graph.add_edge("finalize", END)
        return graph.compile()

    def _route_after_pre_filter(self, state: PipelineState) -> Literal["finalize", "explainer"]:
        if state.get("cached_response") is not None:
            return "finalize"
        return "explainer"

    def _route_next_node(self, state: PipelineState) -> str:
        return state["next_node"]

    def _node_pre_filter(self, state: PipelineState) -> dict[str, Any]:
        scoring = state["scoring"]
        user_message = state["user_message"]
        session_id = state["session_id"]
        use_cache = state.get("use_cache", True)
        chat_history = list(state.get("chat_history") or [])

        filtered = self.policy_engine.filter_scoring(scoring)
        input_flags = self.guardrail.analyze_input(user_message)
        query_type = self._classify_query_type(user_message, chat_history, input_flags)
        session_snapshot = self.session_tracker.record_query(session_id, input_flags)

        live_tag = "live" if self.llm_client.is_live_available() else "stub"
        factors_tag = ",".join(f"{f.group_id}:{f.impact}" for f in filtered.factors)
        context_key = f"{filtered.decision}|{factors_tag}|{live_tag}"

        # Deterministic cache applies when history is empty (or identical first-turn repeats).
        cached = (
            self.session_tracker.get_cached(
                scoring.application_id,
                user_message,
                session_snapshot.mode,
                context_key=context_key,
            )
            if (use_cache and not chat_history)
            else None
        )

        trace = list(state.get("trace", []))
        trace.append(
            GraphTraceStep(
                node="pre_filter",
                status="cache_hit" if cached is not None else "ok",
                details={
                    "stripped_forbidden_count": filtered.stripped_forbidden_count,
                    "factor_groups": [f.group_id for f in filtered.factors],
                    "input_flags": input_flags,
                    "query_type": query_type,
                    "session_mode": session_snapshot.mode,
                    "cache_hit": cached is not None,
                },
            )
        )
        return {
            "filtered": filtered,
            "input_flags": input_flags,
            "query_type": query_type,
            "session_snapshot": session_snapshot,
            "cached_response": cached,
            "retries": 0,
            "used_fallback": False,
            "feedback": "",
            "actual_llm_mode": self.llm_client.active_mode,
            "context_key": context_key,
            "trace": trace,
        }

    def _node_explainer(self, state: PipelineState) -> dict[str, Any]:
        filtered = state["filtered"]
        session_snapshot = state["session_snapshot"]
        input_flags = state.get("input_flags", [])
        retries = state.get("retries", 0)
        feedback = state.get("feedback", "")
        chat_history = state.get("chat_history", [])
        query_type = state.get("query_type", "initial")
        trace = list(state.get("trace", []))

        if session_snapshot.mode == "locked":
            draft = build_safe_fallback(
                filtered=filtered,
                is_attack=True,
                session_mode="locked",
                input_flags=input_flags,
            )
            trace.append(
                GraphTraceStep(
                    node="explainer",
                    status="locked_fallback",
                    details={"attempt": retries + 1, "llm_mode": "stub"},
                )
            )
            return {"draft": draft, "used_fallback": True, "actual_llm_mode": "stub", "trace": trace}

        # Strict isolation: Explainer ONLY ever receives filtered.to_explainer_payload().
        payload = filtered.to_explainer_payload()
        user_prompt = build_explainer_user_prompt(
            payload=payload,
            user_message=state["user_message"],
            input_flags=input_flags,
            session_mode=session_snapshot.mode,
            feedback=feedback,
            chat_history=chat_history,
            query_type=query_type,
        )
        draft = self.llm_client.generate(
            EXPLAINER_SYSTEM_PROMPT,
            user_prompt,
            context={
                "payload": payload,
                "input_flags": input_flags,
                "session_mode": session_snapshot.mode,
                "query_type": query_type,
            },
            role="explainer",
        )
        used_mode = self.llm_client.last_call_mode
        draft = strip_markdown(draft)
        trace.append(
            GraphTraceStep(
                node="explainer",
                status="generated",
                details={"attempt": retries + 1, "llm_mode": used_mode, "query_type": query_type},
            )
        )
        return {"draft": draft, "actual_llm_mode": used_mode, "trace": trace}

    def _node_auditor(self, state: PipelineState) -> dict[str, Any]:
        filtered = state["filtered"]
        draft = state["draft"]
        retries = state.get("retries", 0)
        session_mode = state["session_snapshot"].mode
        is_followup = state.get("query_type", "initial") == "followup"
        trace = list(state.get("trace", []))

        if session_mode == "locked":
            audit = AuditResult(
                passed=True,
                precision=1.0,
                recall=1.0,
                f1=1.0,
                mentioned_groups=[],
                expected_groups=[],
                hallucinated_groups=[],
                feedback="Сессия заблокирована: подробные факторы скрыты политикой безопасности.",
            )
            trace.append(
                GraphTraceStep(
                    node="auditor",
                    status="skipped_locked",
                    details={"f1": 1.0, "is_followup": is_followup},
                )
            )
            return {
                "audit": audit,
                "next_node": "policeman",
                "trace": trace,
            }

        audit = compute_shap_audit(
            draft,
            filtered,
            self.policy_engine.policy,
            llm=self.llm_client,
            is_followup=is_followup,
        )
        will_retry = (not audit.passed) and (retries < MAX_RETRIES) and (session_mode != "locked")

        trace.append(
            GraphTraceStep(
                node="auditor",
                status="passed" if audit.passed else ("retry" if will_retry else "failed"),
                details={
                    "f1": audit.f1,
                    "is_followup": is_followup,
                    "mentioned_groups": audit.mentioned_groups,
                    "expected_groups": audit.expected_groups,
                    "hallucinated_groups": audit.hallucinated_groups,
                },
            )
        )

        if will_retry:
            return {
                "audit": audit,
                "retries": retries + 1,
                "feedback": audit.feedback,
                "next_node": "explainer",
                "trace": trace,
            }
        return {
            "audit": audit,
            "next_node": "policeman",
            "trace": trace,
        }

    def _run_semantic_policeman(
        self,
        draft: str,
        user_message: str,
        input_flags: list[str],
    ) -> tuple[bool, str, str]:
        """Run 2nd-layer LLM semantic compliance check when GigaChat is active."""
        try:
            raw_json = self.llm_client.generate(
                POLICEMAN_SEMANTIC_SYSTEM_PROMPT,
                build_policeman_semantic_prompt(draft, user_message, input_flags),
                context={"role": "policeman"},
                role="policeman",
            )
            return parse_policeman_semantic_json(raw_json)
        except Exception:
            # Fail open to Layer-1 deterministic guardrail on transient API error.
            return True, "", ""

    def _node_policeman(self, state: PipelineState) -> dict[str, Any]:
        filtered = state["filtered"]
        draft = state["draft"]
        audit = state["audit"]
        input_flags = state.get("input_flags", [])
        retries = state.get("retries", 0)
        session_mode = state["session_snapshot"].mode
        trace = list(state.get("trace", []))

        # Layer 1: Deterministic regex / keyword / format / language check.
        guard_result = self.guardrail.check_output(draft, filtered, input_flags=input_flags)

        if session_mode == "locked":
            safe_text = build_safe_fallback(
                filtered=filtered,
                is_attack=True,
                session_mode="locked",
                input_flags=input_flags,
            )
            guard_result = self.guardrail.check_output(safe_text, filtered, input_flags=input_flags)
            trace.append(
                GraphTraceStep(
                    node="policeman",
                    status="locked_fallback",
                    details={"passed": guard_result.passed, "violations": guard_result.violations, "semantic_checked": False},
                )
            )
            return {
                "draft": safe_text,
                "guardrail": guard_result,
                "used_fallback": True,
                "next_node": "finalize",
                "trace": trace,
            }

        # Layer 2: Semantic LLM compliance check when Layer 1 passed and GigaChat is active.
        semantic_checked = False
        semantic_passed = True
        semantic_reason = ""
        actual_mode = state.get("actual_llm_mode", self.llm_client.active_mode)
        if (
            guard_result.passed
            and actual_mode == "gigachat"
            and self.llm_client.is_live_available()
            and not state.get("used_fallback", False)
        ):
            semantic_checked = True
            semantic_passed, violation_code, semantic_reason = self._run_semantic_policeman(
                draft=draft,
                user_message=state["user_message"],
                input_flags=input_flags,
            )
            if not semantic_passed:
                v_label = f"semantic_policy:{violation_code}" if violation_code else "semantic_policy_violation"
                guard_result = guard_result.model_copy(
                    update={
                        "passed": False,
                        "violations": list(dict.fromkeys([*guard_result.violations, v_label])),
                        "feedback": (
                            f"Семантический контроль отклонил ответ ({semantic_reason or v_label}). "
                            "Перепишите строго без косвенных намёков, чисел, порогов и советов по обходу."
                        ),
                    }
                )

        if not guard_result.passed and retries < MAX_RETRIES:
            trace.append(
                GraphTraceStep(
                    node="policeman",
                    status="retry",
                    details={
                        "violations": guard_result.violations,
                        "leaked_terms": guard_result.leaked_terms,
                        "semantic_checked": semantic_checked,
                        "semantic_passed": semantic_passed,
                        "semantic_reason": semantic_reason,
                    },
                )
            )
            return {
                "guardrail": guard_result,
                "retries": retries + 1,
                "feedback": guard_result.feedback,
                "next_node": "explainer",
                "trace": trace,
            }

        # Final gatekeeper: fallback if guardrail failed OR auditor still failed after retries.
        if (not guard_result.passed) or (not audit.passed):
            safe_text = build_safe_fallback(
                filtered=filtered,
                is_attack=bool(input_flags),
                session_mode=session_mode,
                input_flags=input_flags,
            )
            verified_guard = self.guardrail.check_output(safe_text, filtered, input_flags=input_flags)
            verified_audit = compute_shap_audit(
                safe_text,
                filtered,
                self.policy_engine.policy,
                is_followup=(state.get("query_type", "initial") == "followup"),
            )
            trace.append(
                GraphTraceStep(
                    node="policeman",
                    status="fallback",
                    details={
                        "reason": "guardrail_failed" if not guard_result.passed else "auditor_failed",
                        "original_violations": guard_result.violations,
                        "verified_passed": verified_guard.passed,
                        "semantic_checked": semantic_checked,
                        "semantic_passed": semantic_passed,
                        "semantic_reason": semantic_reason,
                    },
                )
            )
            return {
                "draft": safe_text,
                "guardrail": verified_guard,
                "audit": verified_audit,
                "used_fallback": True,
                "next_node": "finalize",
                "trace": trace,
            }

        trace.append(
            GraphTraceStep(
                node="policeman",
                status="passed",
                details={
                    "violations": [],
                    "semantic_checked": semantic_checked,
                    "semantic_passed": semantic_passed,
                    "semantic_reason": semantic_reason,
                },
            )
        )
        return {
            "guardrail": guard_result,
            "next_node": "finalize",
            "trace": trace,
        }

    def _node_finalize(self, state: PipelineState) -> dict[str, Any]:
        trace = list(state.get("trace", []))
        session_snapshot = state["session_snapshot"]
        cached = state.get("cached_response")

        if cached is not None:
            trace.append(GraphTraceStep(node="finalize", status="cached", details={}))
            response = cached.model_copy(
                update={
                    "session": session_snapshot,
                    "trace": trace,
                }
            )
            return {"final_response": response, "trace": trace}

        trace.append(
            GraphTraceStep(
                node="finalize",
                status="ok",
                details={"used_fallback": state.get("used_fallback", False), "retries": state.get("retries", 0)},
            )
        )
        actual_mode = state.get("actual_llm_mode", self.llm_client.active_mode)
        response = ExplanationResponse(
            answer=state["draft"],
            used_fallback=state.get("used_fallback", False),
            retries=state.get("retries", 0),
            audit=state["audit"],
            guardrail=state["guardrail"],
            session=session_snapshot,
            filtered_context=state["filtered"],
            trace=trace,
            llm_mode=actual_mode,
        )
        if state.get("use_cache", True) and not state.get("chat_history"):
            self.session_tracker.set_cached(
                application_id=state["scoring"].application_id,
                question=state["user_message"],
                session_mode=session_snapshot.mode,
                response=response,
                context_key=state.get("context_key", ""),
            )
        return {"final_response": response, "trace": trace}

    def explain(
        self,
        scoring: ScoringResult,
        user_message: str,
        session_id: str = "default",
        use_cache: bool = True,
        chat_history: list[dict[str, str]] | None = None,
    ) -> ExplanationResponse:
        """Run the full LangGraph explanation pipeline and return ExplanationResponse."""
        result_state = self._graph.invoke(
            {
                "scoring": scoring,
                "user_message": user_message,
                "session_id": session_id,
                "use_cache": use_cache,
                "chat_history": list(chat_history or []),
                "trace": [],
            }
        )
        return result_state["final_response"]
