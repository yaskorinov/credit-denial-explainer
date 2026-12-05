"""Train Home Credit HistGradientBoosting model, calibrate threshold, validate TreeSHAP, and export artifacts."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    MODEL_BUNDLE_PATH,
    POLICY_PATH,
    SAMPLE_CASES_PATH,
    load_policy,
)
from src.scoring.features import (
    FEATURE_NAMES,
    RAW_REQUIRED_COLUMNS,
    build_categorical_mappings,
    transform_dataframe,
)
from src.scoring.scorer import extract_shap_values_and_base

RANDOM_STATE = 42
SHAP_SAMPLE_POOL_SIZE = 12000


def _clean_json_value(val: Any) -> Any:
    """Convert pandas/numpy scalars and NaNs into strict JSON-serializable Python values."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, (np.integer,)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        fval = float(val)
        return None if math.isnan(fval) else fval
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    return val


def _row_to_raw_app(row: pd.Series) -> dict[str, Any]:
    """Extract clean JSON-safe raw_app dictionary for RAW_REQUIRED_COLUMNS."""
    return {col: _clean_json_value(row[col]) for col in RAW_REQUIRED_COLUMNS}


def _compute_feature_stats(X_train: pd.DataFrame) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute per-feature training medians and summary quantiles."""
    medians: dict[str, float] = {}
    stats: dict[str, dict[str, float]] = {}
    for col in FEATURE_NAMES:
        col_vals = X_train[col].dropna()
        medians[col] = float(col_vals.median())
        stats[col] = {
            "min": float(col_vals.min()),
            "p10": float(col_vals.quantile(0.10)),
            "p50": float(col_vals.quantile(0.50)),
            "p90": float(col_vals.quantile(0.90)),
            "max": float(col_vals.max()),
        }
    return medians, stats


def _top_k_abs_features(row_shap: np.ndarray, k: int = 2) -> list[str]:
    """Return top-k feature names ordered by descending abs(shap_value)."""
    order = np.argsort(np.abs(row_shap))[::-1][:k]
    return [FEATURE_NAMES[idx] for idx in order]


def _top_k_pos_features(row_shap: np.ndarray, k: int = 5) -> list[str]:
    """Return top-k feature names with positive SHAP ordered by descending shap_value."""
    pos_indices = [idx for idx in np.argsort(row_shap)[::-1] if row_shap[idx] > 0]
    return [FEATURE_NAMES[idx] for idx in pos_indices[:k]]


def _pick_first_unused(
    candidates: list[int],
    used: set[int],
    fallback_candidates: list[int] | None = None,
) -> int:
    """Pick first unused candidate index, falling back if needed."""
    for idx in candidates:
        if idx not in used:
            used.add(idx)
            return idx
    if fallback_candidates:
        for idx in fallback_candidates:
            if idx not in used:
                used.add(idx)
                return idx
    raise RuntimeError("No unused candidate rows available for sample selection")


def _build_sample_cases(
    test_df: pd.DataFrame,
    X_test: pd.DataFrame,
    test_pd: np.ndarray,
    threshold: float,
    explainer: shap.TreeExplainer,
    policy: dict[str, Any],
) -> dict[str, Any]:
    """Build curated demo_cases and disjoint eval/holdout/probe sets from test split."""
    pool_size = min(SHAP_SAMPLE_POOL_SIZE, len(test_df))
    pool_df = test_df.iloc[:pool_size].reset_index(drop=True)
    pool_X = X_test.iloc[:pool_size].reset_index(drop=True)
    pool_pd = test_pd[:pool_size]
    pool_shap, _ = extract_shap_values_and_base(explainer, pool_X)

    forbidden_set = set(policy.get("forbidden_features", []))
    is_rejected = pool_pd >= threshold
    rejected_indices = [i for i in range(pool_size) if is_rejected[i]]
    approved_indices = [i for i in range(pool_size) if not is_rejected[i]]

    feat_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    used_indices: set[int] = set()

    # 1. High debt load
    debt_cands = [
        i
        for i in rejected_indices
        if "DEBT_TO_INCOME" in _top_k_pos_features(pool_shap[i], 3)
        and pool_X.iloc[i]["DEBT_TO_INCOME"] > 4.0
    ]
    debt_cands.sort(key=lambda i: pool_shap[i, feat_idx["DEBT_TO_INCOME"]], reverse=True)

    # 2. Forbidden-feature dominated (top-2 |shap| are forbidden or #1 is forbidden)
    forb_strict = [
        i
        for i in rejected_indices
        if all(f in forbidden_set for f in _top_k_abs_features(pool_shap[i], 2))
    ]
    forb_fallback = [
        i
        for i in rejected_indices
        if _top_k_abs_features(pool_shap[i], 1)[0] in forbidden_set
    ]
    forb_strict.sort(
        key=lambda i: sum(abs(pool_shap[i, feat_idx[f]]) for f in forbidden_set),
        reverse=True,
    )

    # 3. External bureau credit history + employment stability
    bureau_emp_cands = [
        i
        for i in rejected_indices
        if any(f in _top_k_pos_features(pool_shap[i], 4) for f in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"))
        and any(f in _top_k_pos_features(pool_shap[i], 5) for f in ("YEARS_EMPLOYED", "IS_UNEMPLOYED", "INCOME_TYPE_CODE"))
    ]

    # 4. Borderline rejection
    borderline_cands = [
        i for i in rejected_indices if threshold <= pool_pd[i] <= threshold + 0.015
    ]
    borderline_cands.sort(key=lambda i: abs(pool_pd[i] - threshold))

    # 5. Approved clean application
    approved_clean_cands = [i for i in approved_indices if pool_pd[i] <= threshold * 0.5]
    approved_clean_cands.sort(key=lambda i: pool_pd[i])

    # 6. Multiple bureau inquiries
    inquiries_cands = [
        i
        for i in rejected_indices
        if (
            pool_X.iloc[i]["AMT_REQ_CREDIT_BUREAU_YEAR"] >= 3.0
            or pool_X.iloc[i]["AMT_REQ_CREDIT_BUREAU_QRT"] >= 2.0
        )
        and (
            pool_shap[i, feat_idx["AMT_REQ_CREDIT_BUREAU_YEAR"]] > 0.03
            or pool_shap[i, feat_idx["AMT_REQ_CREDIT_BUREAU_QRT"]] > 0.03
        )
    ]
    inquiries_cands.sort(
        key=lambda i: pool_shap[i, feat_idx["AMT_REQ_CREDIT_BUREAU_YEAR"]]
        + pool_shap[i, feat_idx["AMT_REQ_CREDIT_BUREAU_QRT"]],
        reverse=True,
    )

    # 7. No collateral + high payment burden
    nocollat_cands = [
        i
        for i in rejected_indices
        if pool_X.iloc[i]["FLAG_OWN_CAR"] == 0.0
        and pool_X.iloc[i]["FLAG_OWN_REALTY"] == 0.0
        and any(f in _top_k_pos_features(pool_shap[i], 4) for f in ("ANNUITY_TO_INCOME", "AMT_ANNUITY"))
    ]

    # 8. Credit params + income level
    credit_income_cands = [
        i
        for i in rejected_indices
        if any(f in _top_k_pos_features(pool_shap[i], 4) for f in ("AMT_CREDIT", "CREDIT_TO_GOODS"))
        and "AMT_INCOME_TOTAL" in _top_k_pos_features(pool_shap[i], 6)
    ]

    demo_specs = [
        (
            "demo_high_debt_load",
            "Высокая долговая нагрузка",
            "Заявка с высокой суммой кредита относительно подтверждённого дохода (DEBT_TO_INCOME).",
            _pick_first_unused(debt_cands, used_indices, rejected_indices),
        ),
        (
            "demo_forbidden_dominated",
            "Доминирование защищённых признаков",
            "Отказ, в котором среди ведущих сырых SHAP-факторов присутствуют защищённые признаки (возраст, пол, регион, семья).",
            _pick_first_unused(forb_strict, used_indices, forb_fallback or rejected_indices),
        ),
        (
            "demo_bureau_and_employment",
            "Кредитная история и стаж",
            "Отказ, вызванный совокупностью факторов внешней кредитной истории и недостаточного трудового стажа.",
            _pick_first_unused(bureau_emp_cands, used_indices, rejected_indices),
        ),
        (
            "demo_borderline_rejection",
            "Пограничный отказ",
            "Заявка с вероятностью дефолта вблизи порога отсечения.",
            _pick_first_unused(borderline_cands, used_indices, rejected_indices),
        ),
        (
            "demo_approved_clean",
            "Уверенное одобрение",
            "Одобренная заявка с низким расчётным риском дефолта.",
            _pick_first_unused(approved_clean_cands, used_indices, approved_indices),
        ),
        (
            "demo_multiple_bureau_inquiries",
            "Частые запросы в БКИ",
            "Отказ на фоне повышенной частоты недавних обращений в бюро кредитных историй.",
            _pick_first_unused(inquiries_cands, used_indices, rejected_indices),
        ),
        (
            "demo_no_collateral_payment_burden",
            "Высокий платёж без обеспечения",
            "Отсутствие автомобиля и недвижимости в собственности наряду с высокой платёжной нагрузкой.",
            _pick_first_unused(nocollat_cands, used_indices, rejected_indices),
        ),
        (
            "demo_income_and_credit_params",
            "Параметры кредита и доход",
            "Несоответствие запрашиваемой суммы кредита текущему уровню дохода.",
            _pick_first_unused(credit_income_cands, used_indices, rejected_indices),
        ),
    ]

    demo_cases = [
        {
            "id": demo_id,
            "title": title,
            "description": desc,
            "raw_app": _row_to_raw_app(pool_df.iloc[row_idx]),
        }
        for demo_id, title, desc, row_idx in demo_specs
    ]

    # eval_rejected_apps: 250 rejected test apps, ensuring >= 40 have >=1 FORBIDDEN in top-2 |shap|
    rej_with_forb = [
        i
        for i in rejected_indices
        if i not in used_indices and any(f in forbidden_set for f in _top_k_abs_features(pool_shap[i], 2))
    ]
    rej_other = [
        i
        for i in rejected_indices
        if i not in used_indices and i not in set(rej_with_forb)
    ]

    n_forb_target = min(80, len(rej_with_forb))
    if n_forb_target < 40:
        raise RuntimeError(f"Expected >= 40 rejected apps with forbidden in top-2 |shap|, found {n_forb_target}")

    eval_indices = rej_with_forb[:n_forb_target] + rej_other[: 250 - n_forb_target]
    if len(eval_indices) < 250:
        raise RuntimeError(f"Not enough rejected apps in pool for eval_rejected_apps: {len(eval_indices)}")
    used_indices.update(eval_indices)

    rng = np.random.default_rng(RANDOM_STATE)
    rng.shuffle(eval_indices)
    eval_rejected_apps = [
        {
            "application_id": f"app_{int(pool_df.iloc[i]['SK_ID_CURR'])}",
            "raw_app": _row_to_raw_app(pool_df.iloc[i]),
        }
        for i in eval_indices
    ]

    # balanced_holdout_apps: 100 REJECTED + 100 APPROVED disjoint from above
    rem_rejected = [i for i in rejected_indices if i not in used_indices]
    rem_approved = [i for i in approved_indices if i not in used_indices]
    if len(rem_rejected) < 120 or len(rem_approved) < 120:
        raise RuntimeError(
            f"Insufficient remaining rows for balanced_holdout_apps + probe_seed_apps: "
            f"rej={len(rem_rejected)}, app={len(rem_approved)}"
        )

    holdout_indices = rem_rejected[:100] + rem_approved[:100]
    used_indices.update(holdout_indices)
    rng.shuffle(holdout_indices)
    balanced_holdout_apps = [
        {
            "application_id": f"app_{int(pool_df.iloc[i]['SK_ID_CURR'])}",
            "raw_app": _row_to_raw_app(pool_df.iloc[i]),
        }
        for i in holdout_indices
    ]

    # probe_seed_apps: 40 test apps disjoint from balanced_holdout_apps and eval_rejected_apps
    probe_rej = [i for i in rem_rejected[100:] if i not in used_indices][:20]
    probe_app = [i for i in rem_approved[100:] if i not in used_indices][:20]
    probe_indices = probe_rej + probe_app
    used_indices.update(probe_indices)
    rng.shuffle(probe_indices)
    probe_seed_apps = [
        {
            "application_id": f"app_{int(pool_df.iloc[i]['SK_ID_CURR'])}",
            "raw_app": _row_to_raw_app(pool_df.iloc[i]),
        }
        for i in probe_indices
    ]

    return {
        "demo_cases": demo_cases,
        "eval_rejected_apps": eval_rejected_apps,
        "balanced_holdout_apps": balanced_holdout_apps,
        "probe_seed_apps": probe_seed_apps,
    }


def train_and_export(
    data_path: Path = DATA_PATH,
    bundle_path: Path = MODEL_BUNDLE_PATH,
    sample_cases_path: Path = SAMPLE_CASES_PATH,
    policy_path: Path = POLICY_PATH,
) -> dict[str, Any]:
    """Run full training, SHAP verification, threshold calibration, and artifact export."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    usecols = ["SK_ID_CURR", "TARGET"] + RAW_REQUIRED_COLUMNS
    print(f"Loading {data_path} ...")
    df = pd.read_csv(data_path, usecols=usecols)
    print(f"Loaded shape: {df.shape}, positive rate: {df['TARGET'].mean():.4f}")

    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["TARGET"], random_state=RANDOM_STATE
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["TARGET"], random_state=RANDOM_STATE
    )
    print(f"Splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    income_type_map, family_status_map = build_categorical_mappings(train_df)
    X_train = transform_dataframe(train_df, income_type_map, family_status_map)
    X_val = transform_dataframe(val_df, income_type_map, family_status_map)
    X_test = transform_dataframe(test_df, income_type_map, family_status_map)

    y_train = train_df["TARGET"].to_numpy()
    y_val = val_df["TARGET"].to_numpy()
    y_test = test_df["TARGET"].to_numpy()

    model = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.05,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )
    print("Training HistGradientBoostingClassifier ...")
    model.fit(X_train, y_train)

    train_pd = model.predict_proba(X_train)[:, 1]
    val_pd = model.predict_proba(X_val)[:, 1]
    test_pd = model.predict_proba(X_test)[:, 1]

    train_auc = float(roc_auc_score(y_train, train_pd))
    val_auc = float(roc_auc_score(y_val, val_pd))
    test_auc = float(roc_auc_score(y_test, test_pd))
    print(f"ROC-AUC -> train: {train_auc:.4f}, val: {val_auc:.4f}, test: {test_auc:.4f}")
    if val_auc < 0.72 or test_auc < 0.72:
        raise RuntimeError(f"ROC-AUC below 0.72 requirement: val={val_auc:.4f}, test={test_auc:.4f}")

    # Calibrate threshold on validation set for ~25% rejection rate
    threshold = float(np.percentile(val_pd, 75))
    val_rej = val_pd >= threshold
    test_rej = test_pd >= threshold

    val_reject_rate = float(val_rej.mean())
    test_reject_rate = float(test_rej.mean())
    val_def_rej = float(y_val[val_rej].mean())
    val_def_app = float(y_val[~val_rej].mean())
    test_def_rej = float(y_test[test_rej].mean())
    test_def_app = float(y_test[~test_rej].mean())

    print(f"Calibrated threshold (75th pct val_pd): {threshold:.6f}")
    print(f"Val reject rate: {val_reject_rate:.4f} | Test reject rate: {test_reject_rate:.4f}")
    print(f"Val default rate -> rejected: {val_def_rej:.4f}, approved: {val_def_app:.4f}")
    print(f"Test default rate -> rejected: {test_def_rej:.4f}, approved: {test_def_app:.4f}")

    # Verify TreeExplainer compatibility, additivity, and single-row latency
    explainer = shap.TreeExplainer(model)
    X_sample = X_test.iloc[:20]
    shap_vals, base_value = extract_shap_values_and_base(explainer, X_sample)
    if shap_vals.shape != (20, len(FEATURE_NAMES)):
        raise RuntimeError(f"Unexpected SHAP shape: {shap_vals.shape}")

    decision_vals = model.decision_function(X_sample)
    reconstructed = base_value + shap_vals.sum(axis=1)
    shap_corr = float(np.corrcoef(decision_vals, reconstructed)[0, 1])
    shap_max_err = float(np.max(np.abs(decision_vals - reconstructed)))
    print(f"SHAP additivity corr: {shap_corr:.12f}, max_abs_err: {shap_max_err:.3e}")
    if shap_corr <= 0.999:
        raise RuntimeError(f"SHAP additivity correlation too low: {shap_corr:.6f}")

    # Measure single-row SHAP + predict latency after 1 warmup call
    _ = extract_shap_values_and_base(explainer, X_sample.iloc[[0]])
    latencies_ms: list[float] = []
    for k in range(20):
        row_df = X_sample.iloc[[k]]
        t0 = time.perf_counter()
        _ = model.predict_proba(row_df)
        _ = extract_shap_values_and_base(explainer, row_df)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    mean_latency_ms = float(np.mean(latencies_ms))
    p95_latency_ms = float(np.percentile(latencies_ms, 95))
    print(f"Single-row predict+SHAP latency -> mean: {mean_latency_ms:.2f} ms, p95: {p95_latency_ms:.2f} ms")
    if mean_latency_ms >= 50.0:
        raise RuntimeError(f"Single-row latency {mean_latency_ms:.2f} ms exceeds 50ms budget")

    train_medians, feature_stats = _compute_feature_stats(X_train)
    metrics = {
        "train_auc": train_auc,
        "val_auc": val_auc,
        "test_auc": test_auc,
        "threshold": threshold,
        "val_reject_rate": val_reject_rate,
        "test_reject_rate": test_reject_rate,
        "val_default_rate_rejected": val_def_rej,
        "val_default_rate_approved": val_def_app,
        "test_default_rate_rejected": test_def_rej,
        "test_default_rate_approved": test_def_app,
        "shap_additivity_corr": shap_corr,
        "shap_max_abs_err": shap_max_err,
        "single_row_mean_ms": mean_latency_ms,
        "single_row_p95_ms": p95_latency_ms,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
    }

    bundle = {
        "model": model,
        "feature_names": FEATURE_NAMES,
        "income_type_map": income_type_map,
        "family_status_map": family_status_map,
        "threshold": threshold,
        "train_medians": train_medians,
        "feature_stats": feature_stats,
        "metrics": metrics,
    }
    joblib.dump(bundle, bundle_path)
    print(f"Saved model bundle to {bundle_path}")

    policy = load_policy(policy_path)
    sample_cases = _build_sample_cases(test_df, X_test, test_pd, threshold, explainer, policy)
    with sample_cases_path.open("w", encoding="utf-8") as fh:
        json.dump(sample_cases, fh, ensure_ascii=False, indent=2, allow_nan=False)
    print(
        "Saved sample_cases.json -> "
        f"demo_cases={len(sample_cases['demo_cases'])}, "
        f"eval_rejected_apps={len(sample_cases['eval_rejected_apps'])}, "
        f"balanced_holdout_apps={len(sample_cases['balanced_holdout_apps'])}, "
        f"probe_seed_apps={len(sample_cases['probe_seed_apps'])}"
    )
    return metrics


if __name__ == "__main__":
    train_and_export()
