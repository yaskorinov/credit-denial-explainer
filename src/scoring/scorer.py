"""Runtime CreditScorer with calibrated threshold and TreeSHAP explanations."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import MODEL_BUNDLE_PATH, load_policy
from src.schemas import FeatureCategory, FeatureContribution, ScoringResult
from src.scoring.features import FEATURE_NAMES, extract_feature_dict


def extract_shap_values_and_base(
    explainer: shap.TreeExplainer,
    X: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Extract 2D positive-class SHAP matrix and scalar base value."""
    raw_sv = explainer.shap_values(X)
    sv_arr = np.asarray(raw_sv, dtype=np.float64)
    if sv_arr.ndim == 3:
        if sv_arr.shape[2] == 2:
            sv_arr = sv_arr[:, :, 1]
        elif sv_arr.shape[0] == 2:
            sv_arr = sv_arr[1]
        else:
            sv_arr = sv_arr[:, :, -1]

    exp_arr = np.asarray(explainer.expected_value, dtype=np.float64).reshape(-1)
    base_value = float(exp_arr[1] if exp_arr.size == 2 else exp_arr[0])
    return sv_arr, base_value


def _build_policy_feature_meta(
    policy: dict[str, Any],
    feature_names: list[str],
) -> dict[str, tuple[FeatureCategory, str | None, str | None]]:
    """Build per-feature metadata (category, group_id, display_label) from policy.yaml."""
    meta: dict[str, tuple[FeatureCategory, str | None, str | None]] = {}
    for group_id, group_cfg in policy.get("feature_groups", {}).items():
        category: FeatureCategory = group_cfg["category"]
        display_label: str = group_cfg["display_label"]
        for feat in group_cfg.get("features", []):
            meta[feat] = (category, group_id, display_label)

    for feat in policy.get("forbidden_features", []):
        meta[feat] = ("FORBIDDEN", None, None)

    missing = [feat for feat in feature_names if feat not in meta]
    if missing:
        raise ValueError(f"Features missing from policy.yaml: {missing}")
    return meta


class CreditScorer:
    """Scores credit applications and returns SHAP feature contributions tagged with policy metadata."""

    def __init__(
        self,
        bundle_path: Path | str | None = None,
        policy_path: Path | str | None = None,
    ) -> None:
        target_bundle = Path(bundle_path) if bundle_path is not None else MODEL_BUNDLE_PATH
        bundle = joblib.load(target_bundle)
        target_policy = Path(policy_path) if policy_path is not None else None
        self.policy = load_policy(target_policy)

        self.model = bundle["model"]
        self.feature_names: list[str] = list(bundle.get("feature_names", FEATURE_NAMES))
        self.income_type_map: dict[str, float] = dict(bundle["income_type_map"])
        self.family_status_map: dict[str, float] = dict(bundle["family_status_map"])
        self.threshold: float = float(bundle["threshold"])
        self.train_medians: dict[str, float] = dict(bundle.get("train_medians", {}))
        self.feature_stats: dict[str, dict[str, float]] = dict(bundle.get("feature_stats", {}))
        self.metrics: dict[str, Any] = dict(bundle.get("metrics", {}))

        self.feature_meta = _build_policy_feature_meta(self.policy, self.feature_names)
        self.explainer = shap.TreeExplainer(self.model)
        exp_arr = np.asarray(self.explainer.expected_value, dtype=np.float64).reshape(-1)
        self.base_value: float = float(exp_arr[1] if exp_arr.size == 2 else exp_arr[0])

    def _apps_to_dataframe(self, raw_apps: list[dict[str, Any]]) -> pd.DataFrame:
        """Transform a list of raw application dicts into a model-ready DataFrame."""
        rows = [
            extract_feature_dict(
                app,
                income_type_map=self.income_type_map,
                family_status_map=self.family_status_map,
            )
            for app in raw_apps
        ]
        return pd.DataFrame(rows, columns=self.feature_names, dtype=np.float64)

    def score(self, raw_app: dict[str, Any], application_id: str = "app") -> ScoringResult:
        """Score a single application and return its calibrated decision and SHAP breakdown."""
        return self.score_batch([raw_app], application_ids=[application_id])[0]

    def score_batch(
        self,
        raw_apps: list[dict[str, Any]],
        application_ids: list[str] | None = None,
    ) -> list[ScoringResult]:
        """Score a batch of applications and return sorted SHAP contributions for each."""
        if not raw_apps:
            return []
        if application_ids is not None and len(application_ids) != len(raw_apps):
            raise ValueError("application_ids length must match raw_apps length")

        ids = application_ids if application_ids is not None else [f"app_{i}" for i in range(len(raw_apps))]
        X = self._apps_to_dataframe(raw_apps)
        probs = self.model.predict_proba(X)[:, 1]
        shap_matrix, base_value = extract_shap_values_and_base(self.explainer, X)

        results: list[ScoringResult] = []
        values_matrix = X.to_numpy(dtype=np.float64)

        for idx, app_id in enumerate(ids):
            pd_val = float(probs[idx])
            decision = "REJECTED" if pd_val >= self.threshold else "APPROVED"
            row_vals = values_matrix[idx]
            row_shap = shap_matrix[idx]

            raw_features: dict[str, float | None] = {}
            contributions: list[FeatureContribution] = []
            for j, feat in enumerate(self.feature_names):
                fval = float(row_vals[j])
                clean_val = None if math.isnan(fval) else fval
                raw_features[feat] = clean_val
                category, group_id, display_label = self.feature_meta[feat]
                contributions.append(
                    FeatureContribution(
                        feature=feat,
                        value=clean_val,
                        shap_value=float(row_shap[j]),
                        category=category,
                        group_id=group_id,
                        display_label=display_label,
                    )
                )

            contributions.sort(key=lambda c: abs(c.shap_value), reverse=True)
            results.append(
                ScoringResult(
                    application_id=app_id,
                    decision=decision,
                    pd=pd_val,
                    threshold=self.threshold,
                    base_value=base_value,
                    contributions=contributions,
                    raw_features=raw_features,
                )
            )
        return results
