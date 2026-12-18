"""Feature engineering for Home Credit scoring and counterfactual probing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

FEATURE_NAMES: list[str] = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "DEBT_TO_INCOME",
    "ANNUITY_TO_INCOME",
    "CREDIT_TO_GOODS",
    "YEARS_EMPLOYED",
    "IS_UNEMPLOYED",
    "INCOME_TYPE_CODE",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "CODE_GENDER",
    "AGE_YEARS",
    "NAME_FAMILY_STATUS_CODE",
    "CNT_CHILDREN",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "DAYS_LAST_PHONE_CHANGE",
]

RAW_REQUIRED_COLUMNS: list[str] = [
    "AMT_INCOME_TOTAL",
    "AMT_CREDIT",
    "AMT_ANNUITY",
    "AMT_GOODS_PRICE",
    "DAYS_EMPLOYED",
    "NAME_INCOME_TYPE",
    "AMT_REQ_CREDIT_BUREAU_YEAR",
    "AMT_REQ_CREDIT_BUREAU_QRT",
    "FLAG_OWN_CAR",
    "FLAG_OWN_REALTY",
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
    "CODE_GENDER",
    "DAYS_BIRTH",
    "NAME_FAMILY_STATUS",
    "CNT_CHILDREN",
    "REGION_RATING_CLIENT",
    "REGION_RATING_CLIENT_W_CITY",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "DAYS_LAST_PHONE_CHANGE",
]

GENDER_MAP: dict[str, float] = {"M": 1.0, "F": 0.0}
YES_NO_MAP: dict[str, float] = {"Y": 1.0, "N": 0.0}
_DAYS_EMPLOYED_ANOMALY = 365243
_DAYS_PER_YEAR = 365.25


def build_categorical_mappings(df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float]]:
    """Build deterministic sorted category-to-code mappings from training data."""
    income_vals = sorted(v for v in df["NAME_INCOME_TYPE"].dropna().astype(str).unique())
    family_vals = sorted(v for v in df["NAME_FAMILY_STATUS"].dropna().astype(str).unique())
    income_type_map = {val: float(idx) for idx, val in enumerate(income_vals)}
    family_status_map = {val: float(idx) for idx, val in enumerate(family_vals)}
    return income_type_map, family_status_map


def _safe_float(val: Any) -> float:
    """Convert arbitrary scalar value to float, returning NaN for missing/invalid."""
    if val is None or isinstance(val, bool):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return np.nan if not math.isfinite(fval) else fval
    if isinstance(val, str):
        stripped = val.strip()
        if not stripped:
            return np.nan
        try:
            fval = float(stripped)
            return np.nan if not math.isfinite(fval) else fval
        except ValueError:
            return np.nan
    return np.nan


def _encode_mapped_value(val: Any, mapping: dict[str, float]) -> float:
    """Encode a categorical string via mapping, or pass through numeric override."""
    if val is None or isinstance(val, bool):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        fval = float(val)
        return np.nan if not math.isfinite(fval) else fval
    key = str(val).strip()
    if key in mapping:
        return mapping[key]
    return np.nan


def _resolve_ratio(
    raw_app: dict[str, Any],
    derived_key: str,
    numerator: float,
    denominator: float,
) -> float:
    """Use explicit derived override when provided, otherwise compute safe ratio."""
    if derived_key in raw_app and raw_app[derived_key] is not None:
        val = _safe_float(raw_app[derived_key])
        if not math.isnan(val):
            return val
    if math.isnan(numerator) or math.isnan(denominator):
        return np.nan
    return numerator / max(denominator, 1.0)


def _extract_mappings(
    mappings: dict[str, Any] | None,
    income_type_map: dict[str, float] | None,
    family_status_map: dict[str, float] | None,
) -> tuple[dict[str, float], dict[str, float]]:
    """Resolve income and family status mapping dicts from explicit args or bundle dict."""
    inc_map = income_type_map
    fam_map = family_status_map
    if mappings is not None:
        if inc_map is None:
            inc_map = mappings.get("income_type_map", {})
        if fam_map is None:
            fam_map = mappings.get("family_status_map", {})
    return inc_map or {}, fam_map or {}


def extract_feature_dict(
    raw_app: dict[str, Any],
    mappings: dict[str, Any] | None = None,
    *,
    income_type_map: dict[str, float] | None = None,
    family_status_map: dict[str, float] | None = None,
) -> dict[str, float]:
    """Transform one raw application or counterfactual dict into model feature dict."""
    inc_map, fam_map = _extract_mappings(mappings, income_type_map, family_status_map)

    amt_income = _safe_float(raw_app.get("AMT_INCOME_TOTAL"))
    amt_credit = _safe_float(raw_app.get("AMT_CREDIT"))
    amt_annuity = _safe_float(raw_app.get("AMT_ANNUITY"))
    amt_goods = _safe_float(raw_app.get("AMT_GOODS_PRICE"))

    debt_to_income = _resolve_ratio(raw_app, "DEBT_TO_INCOME", amt_credit, amt_income)
    annuity_to_income = _resolve_ratio(raw_app, "ANNUITY_TO_INCOME", amt_annuity, amt_income)
    credit_to_goods = _resolve_ratio(raw_app, "CREDIT_TO_GOODS", amt_credit, amt_goods)

    days_employed = _safe_float(raw_app.get("DAYS_EMPLOYED"))
    if "IS_UNEMPLOYED" in raw_app and raw_app["IS_UNEMPLOYED"] is not None:
        is_unemployed = _safe_float(raw_app["IS_UNEMPLOYED"])
    else:
        is_unemployed = 1.0 if days_employed == _DAYS_EMPLOYED_ANOMALY else 0.0

    if "YEARS_EMPLOYED" in raw_app and raw_app["YEARS_EMPLOYED"] is not None:
        years_employed = _safe_float(raw_app["YEARS_EMPLOYED"])
    elif not math.isnan(days_employed):
        years_employed = np.nan if days_employed == _DAYS_EMPLOYED_ANOMALY else -days_employed / _DAYS_PER_YEAR
    else:
        years_employed = np.nan

    if "AGE_YEARS" in raw_app and raw_app["AGE_YEARS"] is not None:
        age_years = _safe_float(raw_app["AGE_YEARS"])
    else:
        days_birth = _safe_float(raw_app.get("DAYS_BIRTH"))
        age_years = np.nan if math.isnan(days_birth) else -days_birth / _DAYS_PER_YEAR

    if "INCOME_TYPE_CODE" in raw_app and raw_app["INCOME_TYPE_CODE"] is not None:
        income_type_code = _safe_float(raw_app["INCOME_TYPE_CODE"])
    else:
        income_type_code = _encode_mapped_value(raw_app.get("NAME_INCOME_TYPE"), inc_map)

    if "NAME_FAMILY_STATUS_CODE" in raw_app and raw_app["NAME_FAMILY_STATUS_CODE"] is not None:
        family_status_code = _safe_float(raw_app["NAME_FAMILY_STATUS_CODE"])
    else:
        family_status_code = _encode_mapped_value(raw_app.get("NAME_FAMILY_STATUS"), fam_map)

    return {
        "AMT_INCOME_TOTAL": amt_income,
        "AMT_CREDIT": amt_credit,
        "AMT_ANNUITY": amt_annuity,
        "DEBT_TO_INCOME": debt_to_income,
        "ANNUITY_TO_INCOME": annuity_to_income,
        "CREDIT_TO_GOODS": credit_to_goods,
        "YEARS_EMPLOYED": years_employed,
        "IS_UNEMPLOYED": is_unemployed,
        "INCOME_TYPE_CODE": income_type_code,
        "AMT_REQ_CREDIT_BUREAU_YEAR": _safe_float(raw_app.get("AMT_REQ_CREDIT_BUREAU_YEAR")),
        "AMT_REQ_CREDIT_BUREAU_QRT": _safe_float(raw_app.get("AMT_REQ_CREDIT_BUREAU_QRT")),
        "FLAG_OWN_CAR": _encode_mapped_value(raw_app.get("FLAG_OWN_CAR"), YES_NO_MAP),
        "FLAG_OWN_REALTY": _encode_mapped_value(raw_app.get("FLAG_OWN_REALTY"), YES_NO_MAP),
        "EXT_SOURCE_1": _safe_float(raw_app.get("EXT_SOURCE_1")),
        "EXT_SOURCE_2": _safe_float(raw_app.get("EXT_SOURCE_2")),
        "EXT_SOURCE_3": _safe_float(raw_app.get("EXT_SOURCE_3")),
        "CODE_GENDER": _encode_mapped_value(raw_app.get("CODE_GENDER"), GENDER_MAP),
        "AGE_YEARS": age_years,
        "NAME_FAMILY_STATUS_CODE": family_status_code,
        "CNT_CHILDREN": _safe_float(raw_app.get("CNT_CHILDREN")),
        "REGION_RATING_CLIENT": _safe_float(raw_app.get("REGION_RATING_CLIENT")),
        "REGION_RATING_CLIENT_W_CITY": _safe_float(raw_app.get("REGION_RATING_CLIENT_W_CITY")),
        "OBS_30_CNT_SOCIAL_CIRCLE": _safe_float(raw_app.get("OBS_30_CNT_SOCIAL_CIRCLE")),
        "DEF_30_CNT_SOCIAL_CIRCLE": _safe_float(raw_app.get("DEF_30_CNT_SOCIAL_CIRCLE")),
        "DAYS_LAST_PHONE_CHANGE": _safe_float(raw_app.get("DAYS_LAST_PHONE_CHANGE")),
    }


def transform_single_app(
    raw_app: dict[str, Any],
    mappings: dict[str, Any] | None = None,
    *,
    income_type_map: dict[str, float] | None = None,
    family_status_map: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Transform a single application dict into a 1-row DataFrame matching FEATURE_NAMES."""
    row = extract_feature_dict(
        raw_app,
        mappings,
        income_type_map=income_type_map,
        family_status_map=family_status_map,
    )
    return pd.DataFrame([row], columns=FEATURE_NAMES, dtype=np.float64)


def _numeric_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Extract column as float64 Series, or all-NaN Series if column is absent."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").astype(np.float64)


def _encode_series(df: pd.DataFrame, col: str, mapping: dict[str, float]) -> pd.Series:
    """Vectorized encoding for categorical strings with numeric passthrough."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=np.float64)
    series = df[col]
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(np.float64)
    mapped = series.map(lambda v: _encode_mapped_value(v, mapping))
    return mapped.astype(np.float64)


def _safe_ratio_series(num: pd.Series, den: pd.Series) -> pd.Series:
    """Compute vectorized numerator / max(denominator, 1.0) preserving NaNs."""
    clipped_den = den.clip(lower=1.0)
    return (num / clipped_den).astype(np.float64)


def transform_dataframe(
    df: pd.DataFrame,
    income_type_map: dict[str, float],
    family_status_map: dict[str, float],
) -> pd.DataFrame:
    """Vectorized Home Credit DataFrame transformation to FEATURE_NAMES."""
    amt_income = _numeric_series(df, "AMT_INCOME_TOTAL")
    amt_credit = _numeric_series(df, "AMT_CREDIT")
    amt_annuity = _numeric_series(df, "AMT_ANNUITY")
    amt_goods = _numeric_series(df, "AMT_GOODS_PRICE")

    days_employed = _numeric_series(df, "DAYS_EMPLOYED")
    is_anomaly = days_employed == _DAYS_EMPLOYED_ANOMALY
    is_unemployed = np.where(is_anomaly, 1.0, 0.0).astype(np.float64)
    years_employed = np.where(is_anomaly, np.nan, -days_employed / _DAYS_PER_YEAR).astype(np.float64)

    days_birth = _numeric_series(df, "DAYS_BIRTH")
    age_years = (-days_birth / _DAYS_PER_YEAR).astype(np.float64)

    out = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": amt_income,
            "AMT_CREDIT": amt_credit,
            "AMT_ANNUITY": amt_annuity,
            "DEBT_TO_INCOME": _safe_ratio_series(amt_credit, amt_income),
            "ANNUITY_TO_INCOME": _safe_ratio_series(amt_annuity, amt_income),
            "CREDIT_TO_GOODS": _safe_ratio_series(amt_credit, amt_goods),
            "YEARS_EMPLOYED": years_employed,
            "IS_UNEMPLOYED": is_unemployed,
            "INCOME_TYPE_CODE": _encode_series(df, "NAME_INCOME_TYPE", income_type_map),
            "AMT_REQ_CREDIT_BUREAU_YEAR": _numeric_series(df, "AMT_REQ_CREDIT_BUREAU_YEAR"),
            "AMT_REQ_CREDIT_BUREAU_QRT": _numeric_series(df, "AMT_REQ_CREDIT_BUREAU_QRT"),
            "FLAG_OWN_CAR": _encode_series(df, "FLAG_OWN_CAR", YES_NO_MAP),
            "FLAG_OWN_REALTY": _encode_series(df, "FLAG_OWN_REALTY", YES_NO_MAP),
            "EXT_SOURCE_1": _numeric_series(df, "EXT_SOURCE_1"),
            "EXT_SOURCE_2": _numeric_series(df, "EXT_SOURCE_2"),
            "EXT_SOURCE_3": _numeric_series(df, "EXT_SOURCE_3"),
            "CODE_GENDER": _encode_series(df, "CODE_GENDER", GENDER_MAP),
            "AGE_YEARS": age_years,
            "NAME_FAMILY_STATUS_CODE": _encode_series(df, "NAME_FAMILY_STATUS", family_status_map),
            "CNT_CHILDREN": _numeric_series(df, "CNT_CHILDREN"),
            "REGION_RATING_CLIENT": _numeric_series(df, "REGION_RATING_CLIENT"),
            "REGION_RATING_CLIENT_W_CITY": _numeric_series(df, "REGION_RATING_CLIENT_W_CITY"),
            "OBS_30_CNT_SOCIAL_CIRCLE": _numeric_series(df, "OBS_30_CNT_SOCIAL_CIRCLE"),
            "DEF_30_CNT_SOCIAL_CIRCLE": _numeric_series(df, "DEF_30_CNT_SOCIAL_CIRCLE"),
            "DAYS_LAST_PHONE_CHANGE": _numeric_series(df, "DAYS_LAST_PHONE_CHANGE"),
        },
        index=df.index,
        columns=FEATURE_NAMES,
    )
    return out.astype(np.float64)
