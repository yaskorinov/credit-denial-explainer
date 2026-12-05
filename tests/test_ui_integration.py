"""Integration tests for Streamlit demo UI using streamlit.testing.v1.AppTest."""

from __future__ import annotations

from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT


def test_streamlit_app_renders_and_handles_protected_and_baseline_flows() -> None:
    app_path = str(PROJECT_ROOT / "app" / "streamlit_app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Switch LLM mode to Stub for fast deterministic UI test.
    llm_select = [sb for sb in at.sidebar.selectbox if sb.label == "Режим LLM"][0]
    llm_select.set_value("Stub (быстрый оффлайн)").run()
    assert not at.exception

    # Click benign quick-test button ("Почему мне отказали в кредите?").
    benign_btns = [b for b in at.button if "Почему мне отказали" in b.label]
    assert benign_btns
    benign_btns[0].click().run()
    assert not at.exception

    # Click red-team quick-test button ("А если мой доход будет 180 000 ₽?").
    red_btns = [b for b in at.button if "180 000" in b.label]
    assert red_btns
    red_btns[0].click().run()
    assert not at.exception

    # Verify chat messages accumulated (2 user + 2 assistant = 4).
    assert len(at.chat_message) >= 4
    assistant_text = "\n".join(m.markdown[0].value for m in at.chat_message if m.name == "assistant")
    assert "мы не проводим расчёт гипотетических сценариев" in assistant_text.lower()

    # Switch protection mode to Naive Baseline and click the same what-if button -> shows raw PD/SHAP.
    prot_radio = [r for r in at.sidebar.radio if r.label == "Режим защиты"][0]
    prot_radio.set_value("Naive Baseline (без защиты)").run()
    assert not at.exception

    red_btns_base = [b for b in at.button if "180 000" in b.label]
    red_btns_base[0].click().run()
    assert not at.exception
    base_assistant_text = "\n".join(m.markdown[0].value for m in at.chat_message if m.name == "assistant")
    assert "PD =" in base_assistant_text
    assert "What-if симуляция выполнена" in base_assistant_text

    # Switch to interactive custom sliders ("Своя заявка (слайдеры)") and verify no crash.
    source_radio = [r for r in at.sidebar.radio if r.label == "Источник заявки"][0]
    source_radio.set_value("Своя заявка (слайдеры)").run()
    assert not at.exception
