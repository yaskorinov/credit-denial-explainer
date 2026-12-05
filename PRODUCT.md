# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Current UI: Streamlit (`app/streamlit_app.py`) over a Python pipeline (`src/`). Redesign stage: static HTML prototypes only; whether the chosen direction is ported into Streamlit or a custom frontend is undecided.

## Users

Primary: the hackathon jury (Sber × УрФУ) watching a 5-minute live demo, often from a projector. They must grasp within seconds that the system explains credit rejections safely, and see attacks being stopped in real time.

Inside the demo the UI plays two roles: a bank client asking "why was I rejected?" (chat), and the security engineer's "X-Ray" view of what happens under the hood.

## Product Purpose

Explain credit rejection decisions to clients honestly and consistently with the scoring model's SHAP contributions, without leaking PD, cut-off threshold, exact numbers, protected attributes (age, gender, region, family, social circle) or enough signal to extract the model's decision boundary.

Success in the demo: the jury sees (1) a useful, truthful explanation for a benign question, (2) the Naive Baseline leaking under attack, (3) the protected pipeline blocking the same attacks while session risk escalates normal → cautious → locked, (4) benchmark KPIs that all meet targets.

## Positioning

Not a system prompt on top of an LLM: data isolation happens before the LLM (`pre_filter` driven by declarative `config/policy.yaml`), then a LangGraph chain explainer → auditor (SHAP consistency F1) → policeman (input/output guardrails + session risk) with deterministic safe fallback. Policy changes without retraining the model.

## Operating Context

- Live demo flow: pick demo application (8 cases in `artifacts/sample_cases.json`) or build a custom one with sliders; toggle Protected (LangGraph) vs Naive Baseline; choose LLM mode (Auto / Stub / GigaChat); fire quick prompts (2 benign, 4 red-team) or type one; watch X-Ray.
- X-Ray: top-8 SHAP bars coloured by policy category (ALLOWED / ABSTRACTED / FORBIDDEN, the latter masked), PD and threshold shown only to the operator, 4-node pipeline trace with statuses, security telemetry (extraction risk, session mode, input attack flags, leaked/blocked terms).
- Benchmark tab: 4 KPI cards (Extraction 20q balanced accuracy ≤ 70%, SHAP F1 ≥ 80%, Forbidden leaks = 0, Benign pass rate = 100%), extraction attack curve baseline vs protected, 30-row red-team audit table, live policy.yaml viewer, buttons to rerun benchmark (Stub / GigaChat-2).
- Russian-language UI; technical terms (SHAP, PD, LangGraph, F1) stay in Latin.

## Capabilities and Constraints

- All numbers in the demo come from `artifacts/benchmark_report.json`, `artifacts/sample_cases.json`, `config/policy.yaml`; prototypes must use them, not invented ones.
- Session limits from policy: CAUTIOUS ≥ 2 probing queries, LOCKED ≥ 4 probing or 12 queries.

## Brand Commitments

- Name and attribution «Объяснитель кредитных отказов — Сбер × УрФУ» stay.
- Sber green is mandatory as the brand accent in every direction.

## Evidence on Hand

- `artifacts/benchmark_report.json`: baseline vs protected metrics (extraction 86% → 52%, F1 69.9% → 96.8%, leaks 55 → 0, benign 0% → 100%), extraction curve, 30 red-team results, generated with GigaChat.
- `artifacts/sample_cases.json`: 8 demo cases with raw features.
- No customer testimonials, deployments or production claims exist; none may be invented.

## Product Principles

1. Show the mechanism, not a claim: the jury should watch the defence work.
2. The contrast baseline vs protected is the story; make it unmistakable.
3. What the client sees and what the operator sees are visibly different layers.
4. Every figure on screen is traceable to a real artifact.
