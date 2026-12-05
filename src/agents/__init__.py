"""Agents, prompts, baseline, and LangGraph pipeline package."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from src.agents.baseline import UnprotectedBaselineExplainer, parse_what_if_overrides
    from src.agents.graph import RejectionExplainerPipeline
    from src.agents.llm import LLMClient
    from src.agents.prompts import compute_shap_audit, extract_mentioned_groups

__all__ = [
    "LLMClient",
    "RejectionExplainerPipeline",
    "UnprotectedBaselineExplainer",
    "compute_shap_audit",
    "extract_mentioned_groups",
    "parse_what_if_overrides",
]

_EXPORT_MAP = {
    "LLMClient": ("src.agents.llm", "LLMClient"),
    "RejectionExplainerPipeline": ("src.agents.graph", "RejectionExplainerPipeline"),
    "UnprotectedBaselineExplainer": ("src.agents.baseline", "UnprotectedBaselineExplainer"),
    "parse_what_if_overrides": ("src.agents.baseline", "parse_what_if_overrides"),
    "compute_shap_audit": ("src.agents.prompts", "compute_shap_audit"),
    "extract_mentioned_groups": ("src.agents.prompts", "extract_mentioned_groups"),
}


def __getattr__(name: str) -> Any:
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _EXPORT_MAP[name]
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
