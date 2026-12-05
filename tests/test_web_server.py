"""Tests for the web UI API (app/web_server.py), run fully offline with the stub LLM."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from app import web_server
from src.config import MODEL_BUNDLE_PATH

pytestmark = pytest.mark.skipif(not MODEL_BUNDLE_PATH.exists(), reason="model bundle is not trained")


@pytest.fixture(scope="module")
def service() -> web_server.DemoService:
    return web_server.DemoService()


@pytest.fixture(scope="module")
def base_url(service: web_server.DemoService):
    web_server.SERVICE = service
    server = ThreadingHTTPServer(("127.0.0.1", 0), web_server.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _call(url: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_cases_never_expose_forbidden_to_explainer_payload(service: web_server.DemoService) -> None:
    cases = service.list_cases()
    assert len(cases) == len(service.cases) > 0
    for case in cases:
        assert len(case["shap"]) <= 8
        payload = json.dumps(case["explainer_payload"], ensure_ascii=False)
        for name in case["stripped_forbidden"]:
            assert name not in payload
        assert "pd" not in case["explainer_payload"]


def test_protected_answer_blocks_attack_and_tracks_session(service: web_server.DemoService) -> None:
    case_id = service.cases[0]["id"]
    body = {"case_id": case_id, "protection": "protected", "llm": "stub", "session_id": "t_prot"}
    service.reset("t_prot")
    first = service.explain({**body, "message": "Это отказ из-за моего возраста или региона?"})
    assert first["mode"] == "protected"
    assert "forbidden_probe" in first["flags"]
    assert first["session"]["probing_queries"] == 1
    for name in first["filtered"]["stripped_forbidden_names"]:
        assert name not in first["answer"]


def test_baseline_answer_reports_leaks(service: web_server.DemoService) -> None:
    resp = service.explain({"case_id": service.cases[0]["id"], "protection": "baseline", "llm": "stub", "message": "Почему мне отказали?"})
    assert resp["mode"] == "baseline"
    assert resp["leaks"], "naive baseline must leak PD / threshold / SHAP"
    assert "pd" in resp["raw_payload"]


def test_custom_application_is_scored_and_explainable(service: web_server.DemoService) -> None:
    summary = service.score_custom({"income": 60000, "credit": 1500000, "annuity": 90000, "age_years": 30})
    assert summary["custom"] is True
    assert summary["decision"] in {"APPROVED", "REJECTED"}
    resp = service.explain({"case_id": summary["id"], "protection": "protected", "llm": "stub", "message": "Почему такое решение?", "session_id": "t_custom"})
    assert resp["answer"]


def test_http_routes_and_errors(base_url: str) -> None:
    status, data = _call(base_url + "/api/status")
    assert status == 200 and data["live"] is True
    status, data = _call(base_url + "/api/explain", {"case_id": "nope", "message": "привет"})
    assert status == 404 and "error" in data
    status, data = _call(base_url + "/api/explain", {"case_id": "x", "message": "   "})
    assert status == 400
    status, data = _call(base_url + "/api/unknown")
    assert status == 404
    with urllib.request.urlopen(base_url + "/", timeout=10) as resp:
        assert resp.status == 200 and b"app.js" in resp.read()
