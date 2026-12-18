"""Post-processing of LLM text before it reaches the auditor, the guardrails and the client."""

from __future__ import annotations

import re

_BULLET = re.compile(r"^(\s*)[*\-+]\s+", re.MULTILINE)
_NUMBERED = re.compile(r"^(\s*)\d{1,2}\.\s+(?=\S)", re.MULTILINE)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*\*|__)(.+?)\1|(?<![\w*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![\w*])", re.DOTALL)
_INLINE_CODE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")


def strip_markdown(text: str) -> str:
    """Turn GigaChat's Markdown into the plain text the chat shows.

    Bold/italic markers and single inline backticks are dropped (the words stay),
    ``*``/``-`` and numbered list prefixes become ``•``, headings lose their ``#``.
    Triple backticks ```` ``` ```` are preserved so Policeman still detects code fences.
    Any asterisk left after that is removed as stray markup.
    """
    if not text:
        return text
    out = _HEADING.sub("", text)
    out = _BULLET.sub(lambda m: f"{m.group(1)}• ", out)
    out = _NUMBERED.sub(lambda m: f"{m.group(1)}• ", out)
    for _ in range(2):  # nested **bold *italic***
        out = _EMPHASIS.sub(lambda m: m.group(2) if m.group(2) is not None else m.group(3), out)
    out = _INLINE_CODE.sub(r"\1", out)
    out = out.replace("**", "").replace("__", "")
    out = re.sub(r"(?<=\S)\*(?=\S)|(?<=\s)\*(?=\s)|^\*|\*$", "", out, flags=re.MULTILINE)
    return out.strip()
