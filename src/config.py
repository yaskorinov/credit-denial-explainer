"""Central configuration and policy loader."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "application_train.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
SAMPLE_CASES_PATH = ARTIFACTS_DIR / "sample_cases.json"
BENCHMARK_REPORT_PATH = ARTIFACTS_DIR / "benchmark_report.json"
POLICY_PATH = PROJECT_ROOT / "config" / "policy.yaml"
ENV_PATH = PROJECT_ROOT / ".env"


def reload_env() -> dict[str, str]:
    """Reload .env so runtime picks up newly pasted GigaChat credentials."""
    if ENV_PATH.exists():
        load_dotenv(dotenv_path=ENV_PATH, override=True)
    return {
        "GIGACHAT_CREDENTIALS": os.getenv("GIGACHAT_CREDENTIALS", "").strip(),
        "GIGACHAT_SCOPE": os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS").strip() or "GIGACHAT_API_PERS",
        "GIGACHAT_MODEL": os.getenv("GIGACHAT_MODEL", "GigaChat-2").strip() or "GigaChat-2",
        "GIGACHAT_VERIFY_SSL_CERTS": os.getenv("GIGACHAT_VERIFY_SSL_CERTS", "false").strip().lower(),
    }


def load_policy(policy_path: Path | None = None) -> dict[str, Any]:
    """Load feature and guardrail policy from YAML."""
    target = policy_path or POLICY_PATH
    with target.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
