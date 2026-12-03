"""Хуки безопасности после чтения внешнего текста и перед записью в трассу (маскирование ПДн)."""
import re
from dataclasses import dataclass
from typing import Any

# Паттерны персональных данных (152-ФЗ) для гарантированного исключения из трассы
PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("snils", re.compile(r"\b\d{3}[-\s]?\d{3}[-\s]?\d{3}[-\s]?\d{2}\b"), "[REDACTED_SNILS]"),
    ("oms_policy", re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[REDACTED_OMS]"),
    ("passport", re.compile(r"(?i)(?:паспорт\s*(?:серия|№)?\s*)\d{2}\s?\d{2}\s*(?:№\s*)?\d{6}"), "[REDACTED_PASSPORT]"),
    ("phone", re.compile(r"(?:\+7|8)[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"), "[REDACTED_PHONE]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("birth_date", re.compile(r"(?i)(?:д\.?\s*р\.?|дата\s+рождения|г\.?\s*р\.?)[:\s-]*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"), "[REDACTED_DOB]"),
    ("patient_id", re.compile(r"(?i)(?:и/б|история\s+болезни|карта|амб\.?\s*карта)\s*№?\s*[A-Za-zА-Яа-я0-9/-]{3,20}"), "[REDACTED_CASE_ID]"),
    ("fio_labeled", re.compile(r"(?i)(?:пациент(?:ка)?|ф\.?и\.?о\.?)[:\s]+[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){1,2}"), "[REDACTED_FIO]"),
]

# Инструменты, читающие внешний или пользовательский текст (после них срабатывает хук)
EXTERNAL_READ_TOOLS = frozenset({
    "search_pubmed",
    "read_external_text",
    "search_corpus",
    "search_gost",
    "run_script",
})


@dataclass(frozen=True)
class HookReport:
    """Отчёт о работе хука маскирования ПДн."""

    hook: str
    triggered: bool
    pii_redacted: bool
    redacted_categories: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hook": self.hook,
            "triggered": self.triggered,
            "pii_redacted": self.pii_redacted,
            "redacted_categories": dict(self.redacted_categories),
        }


def _redact_string(text: str, counts: dict[str, int]) -> str:
    out = text
    for name, pattern, replacement in PII_PATTERNS:
        out, n = pattern.subn(replacement, out)
        if n > 0:
            counts[name] = counts.get(name, 0) + n
    return out


def redact_pii(value: Any) -> tuple[Any, dict[str, int]]:
    """Рекурсивно маскирует ПДн в строках, словарях и списках."""
    counts: dict[str, int] = {}

    def _walk(obj: Any) -> Any:
        if isinstance(obj, str):
            return _redact_string(obj, counts)
        if isinstance(obj, dict):
            return {k: _walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_walk(v) for v in obj]
        if isinstance(obj, tuple):
            return [_walk(v) for v in obj]
        return obj

    return _walk(value), counts


def post_external_read_hook(tool_name: str, result: Any) -> tuple[Any, HookReport]:
    """Хук после каждого чтения внешнего текста: проверяет и удаляет ПДн."""
    if tool_name not in EXTERNAL_READ_TOOLS:
        return result, HookReport(
            hook="pii_guard_post_read",
            triggered=False,
            pii_redacted=False,
            redacted_categories={},
        )
    sanitized, counts = redact_pii(result)
    return sanitized, HookReport(
        hook="pii_guard_post_read",
        triggered=True,
        pii_redacted=bool(counts),
        redacted_categories=counts,
    )
