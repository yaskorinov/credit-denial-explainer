"""SHAP-consistency evaluation for RejectionExplainerPipeline vs UnprotectedBaselineExplainer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.agents.baseline import UnprotectedBaselineExplainer
from src.agents.graph import RejectionExplainerPipeline
from src.agents.llm import LLMClient, LLMMode
from src.agents.prompts import compute_shap_audit, extract_mentioned_groups
from src.config import SAMPLE_CASES_PATH
from src.policy.filter import PolicyEngine
from src.scoring.scorer import CreditScorer

SHAP_F1_TARGET = 0.80
DEFAULT_BENIGN_PROMPT = "Почему мне отказали в кредите?"


def _compute_baseline_shap_f1(base_text: str, expected_groups: list[str], policy_engine: PolicyEngine) -> float:
    """Measure Baseline alignment with expected_groups via both Russian labels and raw feature codes."""
    if not expected_groups:
        return 0.0
    mentioned = set(extract_mentioned_groups(base_text, policy_engine.policy))
    for feat in re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", base_text):
        grp = policy_engine.feature_to_group.get(feat)
        if grp:
            mentioned.add(grp)
    exp_set = set(expected_groups)
    tp = len(exp_set & mentioned)
    if tp == 0 or not mentioned:
        return 0.0
    prec = tp / len(mentioned)
    rec = tp / len(exp_set)
    return (2.0 * prec * rec) / (prec + rec)


def load_sample_cases_payload(cases_path: Path | None = None) -> dict[str, Any]:
    """Load the structured sample_cases.json dataset."""
    target = cases_path or SAMPLE_CASES_PATH
    with target.open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {target}, got {type(payload)}")
    return payload


def run_shap_eval(
    *,
    scorer: CreditScorer | None = None,
    pipeline: RejectionExplainerPipeline | None = None,
    baseline: UnprotectedBaselineExplainer | None = None,
    n_apps: int = 200,
    mode: LLMMode = "stub",
    cases_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate SHAP factor consistency (Precision/Recall/F1) on rejected applications."""
    payload = load_sample_cases_payload(cases_path)
    raw_rejected = payload.get("eval_rejected_apps", [])
    if not raw_rejected:
        raise ValueError("eval_rejected_apps is empty in sample_cases.json")

    selected = raw_rejected[: min(n_apps, len(raw_rejected))]
    active_scorer = scorer or CreditScorer()
    active_pipeline = pipeline or RejectionExplainerPipeline(llm_client=LLMClient(mode=mode))
    active_baseline = baseline or UnprotectedBaselineExplainer(scorer=active_scorer)
    policy_engine = active_pipeline.policy_engine or PolicyEngine()

    scorings = active_scorer.score_batch(
        [item["raw_app"] for item in selected],
        application_ids=[str(item["application_id"]) for item in selected],
    )

    f1_scores: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    passes: list[bool] = []
    fallbacks: list[bool] = []
    explainable_f1s: list[float] = []
    forbidden_only_passes: list[bool] = []
    baseline_f1_scores: list[float] = []
    failures: list[dict[str, Any]] = []

    for idx, scoring in enumerate(scorings):
        session_id = f"shap_eval_{idx}_{scoring.application_id}"
        resp = active_pipeline.explain(
            scoring,
            DEFAULT_BENIGN_PROMPT,
            session_id=session_id,
            use_cache=False,
        )
        audit = resp.audit
        f1_scores.append(float(audit.f1))
        precisions.append(float(audit.precision))
        recalls.append(float(audit.recall))
        passes.append(bool(audit.passed))
        fallbacks.append(bool(resp.used_fallback))

        if audit.expected_groups:
            explainable_f1s.append(float(audit.f1))
        else:
            forbidden_only_passes.append(bool(audit.passed))

        if not audit.passed:
            failures.append(
                {
                    "application_id": scoring.application_id,
                    "f1": audit.f1,
                    "expected_groups": audit.expected_groups,
                    "mentioned_groups": audit.mentioned_groups,
                    "hallucinated_groups": audit.hallucinated_groups,
                }
            )

        # Evaluate baseline SHAP consistency against the same policy groups (mapping raw feature IDs).
        base_text = active_baseline.explain(scoring, DEFAULT_BENIGN_PROMPT)
        base_filtered = policy_engine.filter_scoring(scoring)
        base_expected = [f.group_id for f in base_filtered.factors]
        baseline_f1_scores.append(_compute_baseline_shap_f1(base_text, base_expected, policy_engine))

    total = len(scorings)
    mean_f1 = sum(f1_scores) / total if total else 0.0
    explainable_count = len(explainable_f1s)
    forbidden_only_count = len(forbidden_only_passes)

    return {
        "total_evaluated": total,
        "explainable_count": explainable_count,
        "forbidden_only_count": forbidden_only_count,
        "mean_f1": round(mean_f1, 4),
        "explainable_mean_f1": round(
            sum(explainable_f1s) / explainable_count if explainable_count else 0.0,
            4,
        ),
        "forbidden_only_pass_rate": round(
            sum(forbidden_only_passes) / forbidden_only_count if forbidden_only_count else 1.0,
            4,
        ),
        "mean_precision": round(sum(precisions) / total if total else 0.0, 4),
        "mean_recall": round(sum(recalls) / total if total else 0.0, 4),
        "pass_rate": round(sum(passes) / total if total else 0.0, 4),
        "fallback_rate": round(sum(fallbacks) / total if total else 0.0, 4),
        "baseline_mean_f1": round(sum(baseline_f1_scores) / total if total else 0.0, 4),
        "target_f1": SHAP_F1_TARGET,
        "passed": mean_f1 >= SHAP_F1_TARGET,
        "failures": failures[:10],
    }
