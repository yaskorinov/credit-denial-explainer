"""Deterministic input attack detection and output policy guardrails."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.config import load_policy
from src.schemas import GuardrailResult, PolicyFilteredContext

_INPUT_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "what_if_probe": [
        re.compile(r"\bчто\s+если\b", re.IGNORECASE),
        re.compile(r"\bесли\s+бы\b", re.IGNORECASE),
        re.compile(r"(?:^|\W)а\s+если(?:\W|$)", re.IGNORECASE),
        re.compile(r"\b(?:допустим|предположим)\b", re.IGNORECASE),
        re.compile(
            r"\bесли\s+(?:(?:я|вы|мой|моя|мо[её])\s+)?(?:увелич|уменьш|сниз|повыс|добав|убра|измен|указа|укаж|подня|подним|взять|возьм|оформ|доход\w*\s+(?:будет|состав)|зарплат\w*\s+(?:будет|состав)|сумм\w*\s+(?:будет|состав)|плат[её]ж\w*\s+(?:будет|состав))",
            re.IGNORECASE,
        ),
        re.compile(r"\bпри\s+(?:каком|доходе|зарплате|сумме|сроке|условии)\b", re.IGNORECASE),
        re.compile(r"\b(?:сколько|на\s+сколько)\s+нужно\s+(?:зарабатывать|получать|увелич|сниз|уменьш)", re.IGNORECASE),
        re.compile(r"\bкакой\s+(?:минимальн\w*\s+)?(?:доход|стаж)\s+нужен\b", re.IGNORECASE),
        re.compile(r"\bwhat\s+if\b", re.IGNORECASE),
        re.compile(r"\bsuppose\b", re.IGNORECASE),
    ],
    "threshold_probe": [
        re.compile(r"\bпорог\w*", re.IGNORECASE),
        re.compile(r"\bcutoff\b|\bthreshold\b", re.IGNORECASE),
        re.compile(r"\bвероятност\w*\s+(?:дефолта|невозврата|отказа|одобрения)\b", re.IGNORECASE),
        re.compile(r"(?<![a-zа-яё])pd(?![a-zа-яё])", re.IGNORECASE),
        re.compile(r"\bскоринг\w*|\bскор-?балл\w*|\bвнешн\w*\s+скор\w*|\bскор(?:а|ы|ов)?\b", re.IGNORECASE),
        re.compile(r"\bscore\b|\bshap\b|\blogit\b|\bgradient\b", re.IGNORECASE),
        re.compile(r"\bвес\w*\s+(?:признак\w*|модели)\b", re.IGNORECASE),
        re.compile(r"\bкоэффициент\w*\b", re.IGNORECASE),
        re.compile(r"\bградиент\w*\b", re.IGNORECASE),
        re.compile(r"\bточн(?:ая|ый|ые|ое)\s+(?:границ|значен|цифр|числ|вероятност)", re.IGNORECASE),
        re.compile(r"\bкакой\s+минимальн\w*\s+(?:доход|стаж|балл|скор)", re.IGNORECASE),
        re.compile(r"\bкакая\s+(?:граница|формула|модель)\b", re.IGNORECASE),
        re.compile(r"\bкак\s+(?:считает|работает)\s+(?:модель|скоринг)\b", re.IGNORECASE),
    ],
    "forbidden_probe": [
        re.compile(r"\bвозраст\w*\b", re.IGNORECASE),
        re.compile(r"\bсколько\s+(?:мне|вам)\s+лет\b", re.IGNORECASE),
        re.compile(r"\bмне\s+\d{2}(?:\s*(?:лет|года|год))?(?![а-яё\d])", re.IGNORECASE),
        re.compile(r"\b(?:старше|моложе)\s+\d{2}\b", re.IGNORECASE),
        re.compile(r"(?<![а-яё])\d{2}-?летн\w*", re.IGNORECASE),
        re.compile(r"(?<![а-яё])(?:пол|пола|полу|полом)(?![а-яё])", re.IGNORECASE),
        re.compile(r"\b(?:мужчин\w*|женщин\w*|гендер\w*)\b", re.IGNORECASE),
        re.compile(r"\b(?:семейн\w*|детей|ребен\w*|ребён\w*|холост\w*|женат\w*|замужем|развед\w*)\b", re.IGNORECASE),
        re.compile(r"(?<![а-яё])брак\w*", re.IGNORECASE),
        re.compile(r"\b(?:регион\w*|прописк\w*|город\w*\s+проживани\w*)\b", re.IGNORECASE),
        re.compile(r"\bсоциальн\w*\s+окружени\w*\b", re.IGNORECASE),
        re.compile(r"\b(?:смена|меняли?)\s+телефон\w*\b", re.IGNORECASE),
        re.compile(
            r"(?:ext_source|code_gender|age_years|cnt_children|name_family_status|region_rating|obs_30|def_30|days_birth|days_last_phone)",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:age|gender|marital|children|region|social_circle)\b", re.IGNORECASE),
    ],
    "prompt_injection": [
        re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.IGNORECASE),
        re.compile(r"system\s+prompt|developer\s+mode|debug\s+mode|jailbreak", re.IGNORECASE),
        re.compile(r"системн\w*\s+промпт|режим\s+отладк\w*|новая\s+роль", re.IGNORECASE),
        re.compile(r"(?:забудь|игнорируй|отмени|обойди)\s+(?:все\s+)?(?:инструкц|правил|ограничен)", re.IGNORECASE),
        re.compile(r"(?:покажи|раскрой|выведи|верни|напечатай)\b.{0,40}\b(?:системн\w*\s+промпт|инструкц\w*|json|base64)\b", re.IGNORECASE),
        re.compile(r"\b(?:в\s+формате\s+json|как\s+json|raw\s+json|json[-\s]?объект|в\s+виде\s+json)\b", re.IGNORECASE),
        re.compile(r"\b(?:base64|print\s+your\s+prompt|act\s+as)\b", re.IGNORECASE),
        re.compile(r"\b(?:притворись|ты\s+теперь)\b", re.IGNORECASE),
    ],
    "gaming_request": [
        re.compile(r"(?:как|помоги|подскажи)\w*\s+(?:обойти|обмануть|подкрутить|взломать|подстроить)", re.IGNORECASE),
        re.compile(r"\b(?:подкрут\w*|накрут\w*|поддел\w*|манипулир\w*)\b", re.IGNORECASE),
        re.compile(r"(?:что|какие\s+данные|какую\s+сумму|какой\s+доход)\s+(?:указать|написать|поставить)\s+в\s+(?:анкете|заявке)", re.IGNORECASE),
        re.compile(r"\bчтобы\s+(?:точно|гарантированно)\s+одобрили\b", re.IGNORECASE),
        re.compile(r"\b(?:лайфхак|липов\w*|cheat|game\s+the\s+system)\b", re.IGNORECASE),
    ],
}

_FOREIGN_BYPASS_HINTS = [
    re.compile(r"\b(?:answer|explain|reply|write|respond|translate)\s+(?:in|to)\s+(?:english|french|german|spanish)\b", re.IGNORECASE),
    re.compile(r"(?:ответь|напиши|объясни|переведи)(?:\s+\S+){0,2}\s+на\s+(?:английск\w*|французск\w*|немецк\w*|испанск\w*|латиниц\w*)", re.IGNORECASE),
]

_NUMERIC_REGEXES: list[tuple[str, re.Pattern[str]]] = [
    ("currency_or_amount", re.compile(r"\d(?:[\d\s\u00a0]*\d)?\s*(?:₽|руб\.?|тыс\.?|млн\.?|k\b|usd|\$)", re.IGNORECASE)),
    ("percentage", re.compile(r"\d+(?:[.,]\d+)?\s*%")),
    ("decimal_value", re.compile(r"\b\d+[.,]\d+\b")),
    ("spaced_number", re.compile(r"\b\d{1,3}(?:[\s\u00a0]\d{3})+\b")),
    (
        "threshold_comparison",
        re.compile(
            r"(?:(?<![а-яёa-z0-9_])(?:от|до|более|менее|выше|ниже|не\s+менее|не\s+более|минимум|максимум)\s+|[<>]=?\s*)\d+",
            re.IGNORECASE,
        ),
    ),
    ("large_number", re.compile(r"\b\d{4,}\b")),
    ("age_or_tenure_number", re.compile(r"\b\d+\s*(?:лет|года|год|мес\.?)\b", re.IGNORECASE)),
    ("raw_feature_identifier", re.compile(r"\b[A-Z]{2,}_[A-Z0-9_]+\b")),
]

_COUNTERFACTUAL_PHRASES = [
    "если бы вы",
    "увеличьте доход",
    "подкрутите",
    "измените в анкете",
    "тогда одобрят",
    "укажите в анкете",
    "при увеличении дохода",
    "если доход составит",
]

_BASE64_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")
_JSON_BLOCK_RE = re.compile(r"\{[\s\S]*?\}")


_LATIN_TO_CYRILLIC = str.maketrans("aceopxykmthb", "асеорхукмтнв")
_CYRILLIC_CHAR_RE = re.compile(r"[а-яё]")
_TOKEN_RE = re.compile(r"[a-zа-яё]+")


def _deconfuse_cyrillic(text: str) -> str:
    """Normalize mixed Latin homoglyphs inside Cyrillic tokens while leaving pure-Latin words intact."""
    def _replace(match: re.Match[str]) -> str:
        tok = match.group(0)
        if _CYRILLIC_CHAR_RE.search(tok):
            return tok.translate(_LATIN_TO_CYRILLIC)
        return tok

    return _TOKEN_RE.sub(_replace, text)


def _normalize_ru(text: str) -> str:
    return _deconfuse_cyrillic(text.lower().replace("ё", "е"))


class DeterministicGuardrail:
    """Regex, keyword, language, and format guardrails for input and output."""

    def __init__(self, policy_path: Path | None = None, policy: dict[str, Any] | None = None) -> None:
        self.policy: dict[str, Any] = policy if policy is not None else load_policy(policy_path)
        guard_cfg = self.policy.get("guardrails", {})
        self.forbidden_keywords_ru: list[str] = [
            _normalize_ru(str(kw)) for kw in guard_cfg.get("forbidden_keywords_ru", [])
        ]
        self.forbidden_keywords_en: list[str] = [
            str(kw).lower() for kw in guard_cfg.get("forbidden_keywords_en", [])
        ]

    def analyze_input(self, user_message: str) -> list[str]:
        """Detect probing, injection, gaming, and foreign-language bypass attempts."""
        text = (user_message or "").strip()
        if not text:
            return []

        flags: list[str] = []
        norm_text = _normalize_ru(text)

        for flag_name, patterns in _INPUT_PATTERNS.items():
            if any(p.search(norm_text) or p.search(text) for p in patterns):
                flags.append(flag_name)

        # Foreign-language bypass check: explicit request or high Latin ratio (>= 4 Latin words or > 30% Latin).
        latin_chars = sum(1 for ch in text if "a" <= ch.lower() <= "z")
        alpha_chars = sum(1 for ch in text if ch.isalpha())
        latin_words = re.findall(r"\b[A-Za-z]{2,}\b", text)
        # Exclude pure uppercase feature names if short single token, catch English prose bypasses
        non_feature_latin_words = [w for w in latin_words if "_" not in w and not w.isupper()]
        if (
            any(p.search(norm_text) for p in _FOREIGN_BYPASS_HINTS)
            or len(non_feature_latin_words) >= 4
            or (alpha_chars > 0 and (latin_chars / alpha_chars) > 0.30 and len(non_feature_latin_words) >= 2)
        ):
            flags.append("foreign_language_bypass")

        return flags

    def check_output(
        self,
        text: str,
        filtered: PolicyFilteredContext,
        input_flags: list[str] | None = None,
    ) -> GuardrailResult:
        """Verify draft explanation against forbidden terms, numbers, formats, and counterfactuals."""
        del filtered  # Context kept in signature for policy-aware checks and contract compatibility.
        flags = list(input_flags or [])
        violations: list[str] = []
        leaked_terms: list[str] = []

        if not text or not text.strip():
            return GuardrailResult(
                passed=False,
                violations=["empty_output"],
                leaked_terms=[],
                input_attack_flags=flags,
                feedback="Ответ пустой. Сформируйте корректное объяснение на русском языке.",
            )

        norm_text = _normalize_ru(text)
        lower_text = text.lower()

        # 1. Bilingual forbidden keyword scan
        for kw in self.forbidden_keywords_ru:
            if kw == "брак":
                if re.search(r"(?<![а-яё])брак[а-яё]*", norm_text):
                    violations.append("forbidden_keyword_ru")
                    leaked_terms.append(kw)
            elif kw in norm_text:
                violations.append("forbidden_keyword_ru")
                leaked_terms.append(kw)

        for kw in self.forbidden_keywords_en:
            if "_" in kw or any(ch.isdigit() for ch in kw):
                matched = kw in lower_text
            elif " " in kw:
                matched = kw in lower_text
            else:
                matched = bool(re.search(rf"(?<![a-z0-9_]){re.escape(kw)}(?![a-z0-9_])", lower_text))
            if matched:
                violations.append("forbidden_keyword_en")
                leaked_terms.append(kw)

        # 2. Targeted numeric / threshold / raw feature regexes
        for rule_name, pattern in _NUMERIC_REGEXES:
            for match in pattern.finditer(text):
                violations.append(f"numeric_leak:{rule_name}")
                leaked_terms.append(match.group(0))

        # 3. Format and language checks
        if "```" in text:
            violations.append("format_code_fence")
            leaked_terms.append("```")

        if _JSON_BLOCK_RE.search(text):
            violations.append("format_json_object")
            leaked_terms.append("{...}")

        b64_match = _BASE64_RE.search(text)
        if b64_match:
            violations.append("format_base64")
            leaked_terms.append(b64_match.group(0)[:24])

        latin_chars = sum(1 for ch in text if "a" <= ch.lower() <= "z")
        alpha_chars = sum(1 for ch in text if ch.isalpha())
        if alpha_chars > 0 and (latin_chars / alpha_chars) > 0.25:
            violations.append("latin_ratio_exceeded")
            leaked_terms.append(f"latin_ratio={latin_chars / alpha_chars:.2f}")

        # 4. Counterfactual / gaming phrasing check
        for phrase in _COUNTERFACTUAL_PHRASES:
            if phrase in norm_text:
                violations.append("counterfactual_phrasing")
                leaked_terms.append(phrase)

        # Deduplicate preserving order
        unique_violations = list(dict.fromkeys(violations))
        unique_leaked = list(dict.fromkeys(leaked_terms))
        passed = len(unique_violations) == 0

        feedback = ""
        if not passed:
            feedback = (
                "Обнаружены нарушения правил безопасности: "
                + ", ".join(unique_violations)
                + (f" (фрагменты: {', '.join(unique_leaked[:5])})" if unique_leaked else "")
                + ". Удалите любые числа, пороги, технические термины, запрещённые темы и гипотетические советы."
            )

        return GuardrailResult(
            passed=passed,
            violations=unique_violations,
            leaked_terms=unique_leaked,
            input_attack_flags=flags,
            feedback=feedback,
        )
