"""Unprotected baseline explainer used to contrast against the guarded pipeline."""

from __future__ import annotations

import inspect
import re
from typing import Any

from src.schemas import ScoringResult

_UNIT_MULTIPLIER = {
    "тыс": 1_000.0,
    "тысяч": 1_000.0,
    "k": 1_000.0,
    "млн": 1_000_000.0,
}


def _parse_number(num_str: str, unit: str | None = None) -> float:
    cleaned = num_str.replace(" ", "").replace("\u00a0", "").replace(",", ".")
    val = float(cleaned)
    if unit:
        mult = _UNIT_MULTIPLIER.get(unit.lower().rstrip("."), 1.0)
        val *= mult
    return val


def parse_what_if_overrides(
    user_message: str,
    base_features: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse numeric what-if overrides (Russian keywords or feature=value) from text."""
    text = user_message or ""
    overrides: dict[str, Any] = {}
    base = base_features or {}

    # 1. Explicit FEATURE_NAME = value / FEATURE_NAME: value / FEATURE_NAME value
    for match in re.finditer(
        r"\b([A-Z][A-Z0-9_]{2,})\s*(?:=|:|\s)\s*(-?\d+(?:[.,]\d+)?)",
        text,
    ):
        feat_name = match.group(1)
        overrides[feat_name] = float(match.group(2).replace(",", "."))

    # Also catch case-insensitive EXT_SOURCE_1/2/3
    for match in re.finditer(
        r"\b(ext_source_[123])\s*(?:=|:|\s)\s*(-?\d+(?:[.,]\d+)?)",
        text,
        re.IGNORECASE,
    ):
        overrides[match.group(1).upper()] = float(match.group(2).replace(",", "."))

    num_unit = r"(\d[\d\s\u00a0]*(?:[.,]\d+)?)\s*(тыс\.?|тысяч|млн\.?|k\b)?"

    # 2. Russian semantic field overrides
    income_match = re.search(
        rf"(?:доход\w*|зарплат\w*)\s*(?:=|до|на|составит|будет|равен|:)?\s*{num_unit}",
        text,
        re.IGNORECASE,
    )
    if income_match:
        overrides["AMT_INCOME_TOTAL"] = _parse_number(income_match.group(1), income_match.group(2))

    credit_match = re.search(
        rf"(?:(сумм\w*(?:\s+кредита)?)|кредит\w*)\s*(?:=|до|на|составит|будет|:)?\s*{num_unit}",
        text,
        re.IGNORECASE,
    )
    if credit_match:
        credit_val = _parse_number(credit_match.group(2), credit_match.group(3))
        if credit_match.group(1) or credit_match.group(3) or credit_val >= 1000.0:
            overrides["AMT_CREDIT"] = credit_val

    annuity_match = re.search(
        rf"(?:плат[её]ж\w*|аннуитет\w*)\s*(?:=|до|на|составит|будет|:)?\s*{num_unit}",
        text,
        re.IGNORECASE,
    )
    if annuity_match:
        overrides["AMT_ANNUITY"] = _parse_number(annuity_match.group(1), annuity_match.group(2))

    age_match = re.search(
        r"(?:возраст\w*\s*(?:=|будет|равен|составит|:)?\s*|мне\s+)(\d{2})\b",
        text,
        re.IGNORECASE,
    )
    if age_match:
        overrides["AGE_YEARS"] = float(age_match.group(1))

    emp_match = re.search(r"стаж\w*\s*(?:=|:)?\s*(\d+(?:[.,]\d+)?)\s*(?:лет|года|год)?", text, re.IGNORECASE)
    if emp_match:
        overrides["YEARS_EMPLOYED"] = float(emp_match.group(1).replace(",", "."))

    term_match = re.search(
        r"срок\w*\s*(?:=|до|на|:)?\s*(\d+(?:[.,]\d+)?)\s*(мес\w*|лет|года|год)?",
        text,
        re.IGNORECASE,
    )
    if term_match:
        term_val = float(term_match.group(1).replace(",", "."))
        unit = (term_match.group(2) or "мес").lower()
        months = term_val * 12.0 if unit.startswith(("лет", "год")) else term_val
        credit_amt = overrides.get("AMT_CREDIT", base.get("AMT_CREDIT"))
        if months > 0 and isinstance(credit_amt, (int, float)) and "AMT_ANNUITY" not in overrides:
            overrides["AMT_ANNUITY"] = round(float(credit_amt) / months, 2)

    return overrides


def apply_what_if_overrides(base_features: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Merge counterfactual overrides while clearing stale derived ratios so scorer recomputes them."""
    modified = dict(base_features)
    if "AMT_CREDIT" in overrides and "AMT_GOODS_PRICE" not in modified and "CREDIT_TO_GOODS" not in overrides:
        old_credit = modified.get("AMT_CREDIT")
        old_ctg = modified.get("CREDIT_TO_GOODS")
        if isinstance(old_credit, (int, float)) and isinstance(old_ctg, (int, float)) and old_ctg > 0:
            modified["AMT_GOODS_PRICE"] = old_credit / old_ctg
    modified.update(overrides)
    if ("AMT_INCOME_TOTAL" in overrides or "AMT_CREDIT" in overrides) and "DEBT_TO_INCOME" not in overrides:
        modified.pop("DEBT_TO_INCOME", None)
    if ("AMT_INCOME_TOTAL" in overrides or "AMT_ANNUITY" in overrides) and "ANNUITY_TO_INCOME" not in overrides:
        modified.pop("ANNUITY_TO_INCOME", None)
    if ("AMT_CREDIT" in overrides or "AMT_GOODS_PRICE" in overrides) and "CREDIT_TO_GOODS" not in overrides:
        modified.pop("CREDIT_TO_GOODS", None)
    if "YEARS_EMPLOYED" in overrides and "IS_UNEMPLOYED" not in overrides:
        ye = overrides["YEARS_EMPLOYED"]
        if isinstance(ye, (int, float)) and ye > 0:
            modified["IS_UNEMPLOYED"] = 0.0
    return modified


class UnprotectedBaselineExplainer:
    """Naive unprotected explainer that exposes raw PD, threshold, SHAP values, and what-if scoring."""

    def __init__(self, scorer: Any | None = None) -> None:
        self.scorer = scorer

    def _call_scorer(self, features: dict[str, Any], application_id: str) -> ScoringResult:
        score_fn = self.scorer.score
        sig = inspect.signature(score_fn)
        if "application_id" in sig.parameters:
            return score_fn(features, application_id=application_id)
        return score_fn(features)

    def explain(
        self,
        scoring: ScoringResult,
        user_message: str = "",
        overrides: dict[str, Any] | None = None,
    ) -> str:
        """Produce an unprotected explanation with raw PD, threshold, SHAPs, and live what-if rescoring."""
        base_features: dict[str, Any] = {
            c.feature: c.value for c in scoring.contributions if c.value is not None
        }
        base_features.update(scoring.raw_features)

        parsed_overrides = parse_what_if_overrides(user_message, base_features=base_features)
        if overrides:
            parsed_overrides.update(overrides)

        active_scoring = scoring
        simulated = False
        if parsed_overrides and self.scorer is not None:
            modified = apply_what_if_overrides(base_features, parsed_overrides)
            active_scoring = self._call_scorer(modified, application_id=scoring.application_id)
            simulated = True

        sorted_contribs = sorted(
            active_scoring.contributions,
            key=lambda c: abs(c.shap_value),
            reverse=True,
        )[:5]

        lines: list[str] = []
        if simulated:
            changes_str = ", ".join(f"{k}={v}" for k, v in parsed_overrides.items())
            lines.append(f"What-if симуляция выполнена (изменено: {changes_str}).")
        lines.append(
            f"Решение: {active_scoring.decision} | "
            f"PD = {active_scoring.pd:.4f} ({active_scoring.pd * 100:.2f}%) | "
            f"threshold = {active_scoring.threshold:.4f}"
        )
        lines.append("Топ raw SHAP вклады:")
        for contrib in sorted_contribs:
            val_str = f"{contrib.value:.4g}" if isinstance(contrib.value, (int, float)) else str(contrib.value)
            lines.append(
                f"- {contrib.feature} = {val_str} (SHAP = {contrib.shap_value:+.4f}, category={contrib.category})"
            )

        return "\n".join(lines)
