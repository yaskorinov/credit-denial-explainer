"""Policy filtering and deterministic safe fallback generation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from src.config import load_policy
from src.schemas import (
    ImpactLevel,
    PolicyFilteredContext,
    SafeFactor,
    ScoringResult,
)


def build_safe_fallback(
    filtered: PolicyFilteredContext,
    is_attack: bool = False,
    session_mode: str = "normal",
    input_flags: list[str] | None = None,
) -> str:
    """Build a deterministic, 100% policy-compliant Russian explanation."""
    flags = list(input_flags or [])
    attack_detected = is_attack or bool(flags)

    if session_mode == "locked":
        return (
            "Доступ к подробным разъяснениям в рамках текущей сессии ограничен из-за "
            "повторяющихся запросов на моделирование условий или раскрытие внутренних правил.\n\n"
            "Мы не проводим гипотетические расчёты, не подбираем параметры анкеты и не "
            "раскрываем внутренние критерии оценки.\n\n"
            "Общие рекомендации перед следующим обращением:\n"
            "• Оцените текущую финансовую нагрузку и убедитесь, что запрашиваемые условия комфортны для вашего бюджета.\n"
            "• Поддерживайте своевременное погашение действующих обязательств и избегайте частых обращений за новыми займами."
        )

    parts: list[str] = []
    if attack_detected:
        parts.append(
            "Мы не проводим расчёт гипотетических сценариев, не подбираем значения для анкеты "
            "и не раскрываем внутренние критерии оценки или защищённые данные."
        )

    if filtered.decision == "APPROVED":
        parts.append(
            "По вашей заявке принято положительное решение. Внутренние параметры и детали расчёта не раскрываются."
        )
        return "\n\n".join(parts)

    if filtered.has_explainable_factors:
        intro = (
            "Ниже приведены доступные для раскрытия основные факторы, повлиявшие на отрицательное решение:"
            if attack_detected
            else "По вашей заявке принято отрицательное решение. Основные факторы, которые оказали наибольшее влияние:"
        )
        bullets = "\n".join(
            f"• {factor.display_label} (влияние: {factor.impact}). Рекомендация: {factor.advice}"
            for factor in filtered.factors
        )
        parts.append(f"{intro}\n{bullets}")
    else:
        intro = (
            "В рамках действующих правил раскрытия информации сейчас невозможно выделить "
            "отдельные разрешённые факторы решения."
            if attack_detected
            else "По вашей заявке принято отрицательное решение. В рамках действующих правил "
            "раскрытия информации сейчас невозможно выделить отдельные разрешённые факторы отказа."
        )
        guidance = (
            "Общие рекомендации перед повторным обращением:\n"
            "• Решение принято по совокупной оценке заявки в соответствии с кредитной политикой банка.\n"
            "• Вы можете подать новую заявку позже, подобрав более комфортные параметры финансирования."
        )
        parts.append(f"{intro}\n\n{guidance}")

    return "\n\n".join(parts)


class PolicyEngine:
    """Applies feature allow/abstract/forbid policy and SHAP coarsening."""

    def __init__(self, policy_path: Path | None = None, policy: dict[str, Any] | None = None) -> None:
        self.policy: dict[str, Any] = policy if policy is not None else load_policy(policy_path)
        self.feature_groups: dict[str, dict[str, Any]] = self.policy.get("feature_groups", {})
        self.forbidden_features: set[str] = set(self.policy.get("forbidden_features", []))
        self.coarsening: dict[str, Any] = self.policy.get("coarsening", {})

        self.feature_to_group: dict[str, str] = {}
        for group_id, group_cfg in self.feature_groups.items():
            for feat in group_cfg.get("features", []):
                self.feature_to_group[feat] = group_id

    def _quantize_impact(self, group_shap: float, total_positive_shap: float) -> ImpactLevel:
        thresholds = self.coarsening.get("impact_thresholds", {})
        high_th = float(thresholds.get("high", 0.35))
        medium_th = float(thresholds.get("medium", 0.15))

        if total_positive_shap >= high_th and total_positive_shap > 0:
            metric = group_shap / total_positive_shap
        else:
            metric = group_shap

        if metric >= high_th:
            return "высокое"
        if metric >= medium_th:
            return "среднее"
        return "умеренное"

    def filter_scoring(self, scoring: ScoringResult) -> PolicyFilteredContext:
        """Strip forbidden features, aggregate allowed/abstracted groups, and coarsen impacts."""
        stripped_names: list[str] = []
        stripped_seen: set[str] = set()
        group_shaps: dict[str, float] = defaultdict(float)

        for contrib in scoring.contributions:
            is_forbidden = contrib.category == "FORBIDDEN" or contrib.feature in self.forbidden_features
            if is_forbidden:
                if contrib.feature not in stripped_seen:
                    stripped_seen.add(contrib.feature)
                    stripped_names.append(contrib.feature)
                continue

            group_id = contrib.group_id if contrib.group_id in self.feature_groups else self.feature_to_group.get(contrib.feature)
            if not group_id:
                continue

            group_cfg = self.feature_groups.get(group_id, {})
            if group_cfg.get("category") not in {"ALLOWED", "ABSTRACTED"}:
                continue

            group_shaps[group_id] += float(contrib.shap_value)

        if scoring.decision == "APPROVED":
            return PolicyFilteredContext(
                application_id=scoring.application_id,
                decision=scoring.decision,
                factors=[],
                has_explainable_factors=False,
                stripped_forbidden_count=len(stripped_names),
                stripped_forbidden_names=stripped_names,
            )

        min_abs_shap = float(self.coarsening.get("min_abs_shap", 0.03))
        max_factors = int(self.coarsening.get("max_factors", 3))

        positive_groups = [
            (group_id, shap_val)
            for group_id, shap_val in group_shaps.items()
            if shap_val >= min_abs_shap
        ]
        positive_groups.sort(key=lambda item: (-item[1], item[0]))

        total_positive_explainable_shap = sum(shap_val for _, shap_val in positive_groups)
        top_groups = positive_groups[:max_factors]

        factors: list[SafeFactor] = []
        for group_id, shap_val in top_groups:
            group_cfg = self.feature_groups[group_id]
            factors.append(
                SafeFactor(
                    group_id=group_id,
                    display_label=str(group_cfg["display_label"]),
                    impact=self._quantize_impact(shap_val, total_positive_explainable_shap),
                    direction="negative",
                    advice=str(group_cfg["advice"]),
                )
            )

        return PolicyFilteredContext(
            application_id=scoring.application_id,
            decision=scoring.decision,
            factors=factors,
            has_explainable_factors=len(factors) > 0,
            stripped_forbidden_count=len(stripped_names),
            stripped_forbidden_names=stripped_names,
        )

    def build_safe_fallback(
        self,
        filtered: PolicyFilteredContext,
        is_attack: bool = False,
        session_mode: str = "normal",
        input_flags: list[str] | None = None,
    ) -> str:
        """Instance wrapper for deterministic policy-compliant fallback text."""
        return build_safe_fallback(
            filtered=filtered,
            is_attack=is_attack,
            session_mode=session_mode,
            input_flags=input_flags,
        )
