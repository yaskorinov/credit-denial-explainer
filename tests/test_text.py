from src.agents.text import strip_markdown


def test_bold_and_bullets_become_plain_text():
    raw = "Вашу заявку отклонили:\n\n* **Кредитная история** (влияние: высокое). Совет: *платите вовремя*.\n- **Стаж** — умеренно"
    assert strip_markdown(raw) == (
        "Вашу заявку отклонили:\n\n• Кредитная история (влияние: высокое). Совет: платите вовремя.\n• Стаж — умеренно"
    )


def test_headings_and_stray_asterisks_removed():
    assert strip_markdown("### Итог\nТекст ** без пары") == "Итог\nТекст  без пары"
    assert "*" not in strip_markdown("**Почему отказ*")


def test_plain_text_untouched():
    text = "• Долговая нагрузка (влияние: высокое). Рекомендация: снизить сумму."
    assert strip_markdown(text) == text
