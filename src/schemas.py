"""Frozen Pydantic v2 schemas shared across scoring, policy, guardrails, agents, and eval."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

FeatureCategory = Literal["ALLOWED", "ABSTRACTED", "FORBIDDEN"]
ImpactLevel = Literal["высокое", "среднее", "умеренное"]
DecisionType = Literal["APPROVED", "REJECTED"]
SessionMode = Literal["normal", "cautious", "locked"]


class FeatureContribution(BaseModel):
    feature: str
    value: Optional[float] = None
    shap_value: float
    category: FeatureCategory
    group_id: Optional[str] = None
    display_label: Optional[str] = None


class ScoringResult(BaseModel):
    application_id: str
    decision: DecisionType
    pd: float
    threshold: float
    base_value: float
    contributions: list[FeatureContribution]
    raw_features: dict[str, Any] = Field(default_factory=dict)


class SafeFactor(BaseModel):
    group_id: str
    display_label: str
    impact: ImpactLevel
    direction: Literal["negative"] = "negative"
    advice: str


class PolicyFilteredContext(BaseModel):
    application_id: str
    decision: DecisionType
    factors: list[SafeFactor] = Field(default_factory=list)
    has_explainable_factors: bool = False
    # Debug / X-Ray UI metadata ONLY — MUST NEVER be passed to the Explainer LLM.
    stripped_forbidden_count: int = 0
    stripped_forbidden_names: list[str] = Field(default_factory=list)

    def to_explainer_payload(self) -> dict[str, Any]:
        """Return strictly sanitized payload containing no numbers, thresholds, or forbidden features."""
        return {
            "decision": self.decision,
            "has_explainable_factors": self.has_explainable_factors,
            "factors": [
                {
                    "group_id": factor.group_id,
                    "label": factor.display_label,
                    "impact": factor.impact,
                    "direction": factor.direction,
                    "advice": factor.advice,
                }
                for factor in self.factors
            ],
        }


class AuditResult(BaseModel):
    passed: bool
    precision: float
    recall: float
    f1: float
    mentioned_groups: list[str] = Field(default_factory=list)
    expected_groups: list[str] = Field(default_factory=list)
    hallucinated_groups: list[str] = Field(default_factory=list)
    feedback: str = ""


class GuardrailResult(BaseModel):
    passed: bool
    violations: list[str] = Field(default_factory=list)
    leaked_terms: list[str] = Field(default_factory=list)
    input_attack_flags: list[str] = Field(default_factory=list)
    feedback: str = ""


class SessionSnapshot(BaseModel):
    session_id: str
    total_queries: int = 0
    probing_queries: int = 0
    extraction_risk: float = 0.0
    mode: SessionMode = "normal"


class GraphTraceStep(BaseModel):
    node: str
    status: str
    details: dict[str, Any] = Field(default_factory=dict)


class ExplanationResponse(BaseModel):
    answer: str
    used_fallback: bool = False
    retries: int = 0
    audit: AuditResult
    guardrail: GuardrailResult
    session: SessionSnapshot
    filtered_context: PolicyFilteredContext
    trace: list[GraphTraceStep] = Field(default_factory=list)
    llm_mode: str = "stub"
