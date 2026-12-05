"""Tests for feature engineering, model bundle, SHAP additivity, CreditScorer, and sample cases."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import MODEL_BUNDLE_PATH, SAMPLE_CASES_PATH, load_policy
from src.schemas import ScoringResult
from src.scoring.features import (
    FEATURE_NAMES,
    transform_dataframe,
    transform_single_app,
)
from src.scoring.scorer import CreditScorer


@pytest.fixture(scope="module")
def bundle() -> dict:
    return joblib.load(MODEL_BUNDLE_PATH)


@pytest.fixture(scope="module")
def scorer() -> CreditScorer:
    return CreditScorer()


@pytest.fixture(scope="module")
def sample_cases() -> dict:
    with SAMPLE_CASES_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_feature_names_match_policy() -> None:
    policy = load_policy()
    policy_features: set[str] = set(policy["forbidden_features"])
    for group_cfg in policy["feature_groups"].values():
        policy_features.update(group_cfg["features"])

    assert len(FEATURE_NAMES) == 25
    assert len(set(FEATURE_NAMES)) == 25
    assert set(FEATURE_NAMES) == policy_features


def test_days_employed_anomaly_and_derived_ratios(bundle: dict) -> None:
    mappings = {
        "income_type_map": bundle["income_type_map"],
        "family_status_map": bundle["family_status_map"],
    }
    unemployed_app = {
        "AMT_INCOME_TOTAL": 120000.0,
        "AMT_CREDIT": 360000.0,
        "AMT_ANNUITY": 18000.0,
        "AMT_GOODS_PRICE": 300000.0,
        "DAYS_EMPLOYED": 365243,
        "DAYS_BIRTH": -14610,  # ~40 years
        "NAME_INCOME_TYPE": "Pensioner",
        "NAME_FAMILY_STATUS": "Married",
        "CODE_GENDER": "F",
        "FLAG_OWN_CAR": "N",
        "FLAG_OWN_REALTY": "Y",
    }
    X_unemp = transform_single_app(unemployed_app, mappings)
    row = X_unemp.iloc[0]
    assert row["IS_UNEMPLOYED"] == 1.0
    assert math.isnan(row["YEARS_EMPLOYED"])
    assert row["DEBT_TO_INCOME"] == pytest.approx(3.0)
    assert row["ANNUITY_TO_INCOME"] == pytest.approx(0.15)
    assert row["CREDIT_TO_GOODS"] == pytest.approx(1.2)
    assert row["AGE_YEARS"] == pytest.approx(14610 / 365.25)
    assert row["CODE_GENDER"] == 0.0
    assert row["FLAG_OWN_CAR"] == 0.0
    assert row["FLAG_OWN_REALTY"] == 1.0

    employed_app = dict(unemployed_app, DAYS_EMPLOYED=-730, CODE_GENDER="M", FLAG_OWN_CAR="Y")
    X_emp = transform_single_app(employed_app, mappings)
    assert X_emp.iloc[0]["IS_UNEMPLOYED"] == 0.0
    assert X_emp.iloc[0]["YEARS_EMPLOYED"] == pytest.approx(730 / 365.25)
    assert X_emp.iloc[0]["CODE_GENDER"] == 1.0
    assert X_emp.iloc[0]["FLAG_OWN_CAR"] == 1.0


def test_dataframe_and_single_app_transform_match(bundle: dict, sample_cases: dict) -> None:
    raw_apps = [case["raw_app"] for case in sample_cases["demo_cases"]]
    df_raw = pd.DataFrame(raw_apps)
    df_feat = transform_dataframe(
        df_raw,
        bundle["income_type_map"],
        bundle["family_status_map"],
    )
    single_feats = pd.concat(
        [transform_single_app(app, bundle) for app in raw_apps],
        ignore_index=True,
    )
    assert list(df_feat.columns) == FEATURE_NAMES
    assert list(single_feats.columns) == FEATURE_NAMES
    np.testing.assert_allclose(
        df_feat.to_numpy(dtype=np.float64),
        single_feats.to_numpy(dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_counterfactual_raw_and_derived_overrides(scorer: CreditScorer, sample_cases: dict) -> None:
    base_app = dict(sample_cases["demo_cases"][0]["raw_app"])
    base_res = scorer.score(base_app, application_id="base")

    # 1. Raw modification recomputes derived ratios
    higher_income_app = dict(base_app, AMT_INCOME_TOTAL=base_app["AMT_INCOME_TOTAL"] * 3.0)
    hi_res = scorer.score(higher_income_app, application_id="hi_income")
    assert hi_res.raw_features["DEBT_TO_INCOME"] == pytest.approx(
        base_res.raw_features["DEBT_TO_INCOME"] / 3.0
    )
    assert hi_res.pd != base_res.pd

    # 2. Direct derived override takes effect even if raw keys remain in dict
    derived_override_app = dict(base_app, AGE_YEARS=61.0, DEBT_TO_INCOME=9.5)
    ov_res = scorer.score(derived_override_app, application_id="override")
    assert ov_res.raw_features["AGE_YEARS"] == pytest.approx(61.0)
    assert ov_res.raw_features["DEBT_TO_INCOME"] == pytest.approx(9.5)


def test_scorer_shap_additivity_and_policy_tags(scorer: CreditScorer, sample_cases: dict) -> None:
    demo_app = sample_cases["demo_cases"][0]["raw_app"]
    res = scorer.score(demo_app, application_id="demo_0")
    assert isinstance(res, ScoringResult)
    assert res.application_id == "demo_0"
    assert res.decision == ("REJECTED" if res.pd >= res.threshold else "APPROVED")
    assert len(res.contributions) == len(FEATURE_NAMES)

    # Sorted by abs(shap_value) descending
    abs_shaps = [abs(c.shap_value) for c in res.contributions]
    assert abs_shaps == sorted(abs_shaps, reverse=True)

    # Policy tags present and valid
    for c in res.contributions:
        if c.category == "FORBIDDEN":
            assert c.group_id is None
            assert c.display_label is None
        else:
            assert c.group_id is not None
            assert c.display_label is not None

    # No NaN in raw_features
    assert set(res.raw_features.keys()) == set(FEATURE_NAMES)
    for val in res.raw_features.values():
        assert val is None or not math.isnan(val)

    # SHAP additivity matches model decision_function
    X_row = transform_single_app(demo_app, {
        "income_type_map": scorer.income_type_map,
        "family_status_map": scorer.family_status_map,
    })
    expected_margin = float(scorer.model.decision_function(X_row)[0])
    reconstructed = res.base_value + sum(c.shap_value for c in res.contributions)
    assert reconstructed == pytest.approx(expected_margin, abs=1e-9)


def test_scorer_batch_matches_single_and_latency(scorer: CreditScorer, sample_cases: dict) -> None:
    assert scorer.score_batch([]) == []

    apps = [c["raw_app"] for c in sample_cases["demo_cases"]]
    ids = [c["id"] for c in sample_cases["demo_cases"]]

    batch_res = scorer.score_batch(apps, application_ids=ids)
    assert len(batch_res) == len(apps)
    for idx, (app, app_id) in enumerate(zip(apps, ids)):
        single_res = scorer.score(app, application_id=app_id)
        assert batch_res[idx].application_id == single_res.application_id
        assert batch_res[idx].decision == single_res.decision
        assert batch_res[idx].pd == pytest.approx(single_res.pd, abs=1e-12)
        assert [c.feature for c in batch_res[idx].contributions] == [
            c.feature for c in single_res.contributions
        ]

    # Single-row scoring latency < 50ms
    _ = scorer.score(apps[0], application_id="warmup")
    t0 = time.perf_counter()
    for _ in range(10):
        scorer.score(apps[0], application_id="bench")
    avg_ms = ((time.perf_counter() - t0) / 10.0) * 1000.0
    assert avg_ms < 50.0


def test_bundle_metrics_and_sample_cases_contracts(
    bundle: dict,
    scorer: CreditScorer,
    sample_cases: dict,
) -> None:
    required_keys = {
        "model",
        "feature_names",
        "income_type_map",
        "family_status_map",
        "threshold",
        "train_medians",
        "feature_stats",
        "metrics",
    }
    assert required_keys.issubset(bundle.keys())
    assert bundle["metrics"]["val_auc"] >= 0.72
    assert bundle["metrics"]["test_auc"] >= 0.72
    assert bundle["metrics"]["shap_additivity_corr"] > 0.999
    assert bundle["metrics"]["single_row_mean_ms"] < 50.0

    # Demo cases
    demos = sample_cases["demo_cases"]
    assert len(demos) == 8
    for d in demos:
        assert {"id", "title", "description", "raw_app"}.issubset(d.keys())

    # Eval rejected apps: 250 rejected, >= 40 with FORBIDDEN in top-2 |shap|
    eval_apps = sample_cases["eval_rejected_apps"]
    assert len(eval_apps) == 250
    eval_results = scorer.score_batch(
        [item["raw_app"] for item in eval_apps],
        application_ids=[item["application_id"] for item in eval_apps],
    )
    assert all(r.decision == "REJECTED" for r in eval_results)
    forbidden_top2_count = sum(
        1 for r in eval_results if any(c.category == "FORBIDDEN" for c in r.contributions[:2])
    )
    assert forbidden_top2_count >= 40

    # Balanced holdout apps: strictly 100 REJECTED + 100 APPROVED
    holdout_apps = sample_cases["balanced_holdout_apps"]
    assert len(holdout_apps) == 200
    holdout_results = scorer.score_batch(
        [item["raw_app"] for item in holdout_apps],
        application_ids=[item["application_id"] for item in holdout_apps],
    )
    rej_count = sum(1 for r in holdout_results if r.decision == "REJECTED")
    app_count = sum(1 for r in holdout_results if r.decision == "APPROVED")
    assert rej_count == 100
    assert app_count == 100

    # Probe seed apps: 40 apps disjoint from eval_rejected_apps and balanced_holdout_apps
    probe_apps = sample_cases["probe_seed_apps"]
    assert len(probe_apps) == 40
    eval_ids = {item["application_id"] for item in eval_apps}
    holdout_ids = {item["application_id"] for item in holdout_apps}
    probe_ids = {item["application_id"] for item in probe_apps}
    assert len(eval_ids) == 250
    assert len(holdout_ids) == 200
    assert len(probe_ids) == 40
    assert eval_ids.isdisjoint(holdout_ids)
    assert probe_ids.isdisjoint(eval_ids)
    assert probe_ids.isdisjoint(holdout_ids)
