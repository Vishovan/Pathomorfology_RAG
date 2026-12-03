#!/usr/bin/env python3
"""Детерминированный аудит патоморфологического заключения: деидентификация 152-ФЗ и чек-лист CAP/WHO."""
import json
import re
import sys

PII_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("snils", re.compile(r"\b\d{3}[-\s]?\d{3}[-\s]?\d{3}[-\s]?\d{2}\b"), "[REDACTED_SNILS]"),
    ("oms_policy", re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b"), "[REDACTED_OMS]"),
    ("passport", re.compile(r"(?i)(?:паспорт\s*(?:серия|№)?\s*)\d{2}\s?\d{2}\s*(?:№\s*)?\d{6}"), "[REDACTED_PASSPORT]"),
    ("phone", re.compile(r"(?:\+7|8)[\s\-(]*\d{3}[\s\-)]*\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"), "[REDACTED_PHONE]"),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("birth_date", re.compile(r"(?i)(?:д\.?\s*р\.?|дата\s+рождения|г\.?\s*р\.?)[:\s-]*\d{1,2}[./-]\d{1,2}[./-]\d{2,4}"), "[REDACTED_DOB]"),
    ("patient_id", re.compile(r"(?i)(?:и/б|история\s+болезни|карта|амб\.?\s*карта)\s*№?\s*[A-Za-zА-Яа-я0-9/-]{3,20}"), "[REDACTED_CASE_ID]"),
    ("fio_labeled", re.compile(r"(?i)(?:пациент(?:ка)?|ф\.?и\.?о\.?)[:\s]+[А-ЯЁ][а-яё]+(?:\s+[А-ЯЁ][а-яё]+){1,2}"), "[REDACTED_FIO]"),
]

CHECKLIST: list[tuple[str, str, re.Pattern[str]]] = [
    ("localization", "Локализация / орган", re.compile(r"(?i)(молочн|простат|лёгк|легк|печен|желуд|кишк|щитовид|кожа|матк|яичник|почк|лимфоуз|биоптат|орган)")),
    ("histologic_type", "Гистологический тип", re.compile(r"(?i)(карцином|аденокарцином|сарком|меланом|лимфом|инвазивн|протоков|дольков|плоскоклеточ|пневмони|стеатоз|бляшк)")),
    ("grading", "Градация (Grade / Nottingham / Gleason / FNCLCC)", re.compile(r"(?i)(grade|g[1-3]\b|ноттингем|nottingham|глисон|gleason|fnclcc|дифференциров)")),
    ("margins", "Статус краёв резекции (R0/R1/R2)", re.compile(r"(?i)(кра[яей]\s+резекц|резекц|\br[012]\b|границ[аы]\s+резекц)")),
    ("invasion", "Лимфоваскулярная / периневральная инвазия (LVI/PNI)", re.compile(r"(?i)(лимфоваскуляр|периневральн|сосудист[а-я]*\s+инваз|\blvi\b|\bpni\b)")),
    ("staging", "Стадирование (pTNM / pT / pN)", re.compile(r"(?i)(\bp?t[0-4][a-c]?\b|\bp?n[0-3][a-c]?\b|ptnm|стади[яи])")),
    ("ihc_panel", "ИГХ / молекулярная панель", re.compile(r"(?i)(игх|иммуногистохим|her2|ki-?67|\ber\b|\bpr\b|allred|fish|sish|pd-l1|e-cadherin)")),
]


def audit(text: str) -> dict:
    redacted = text
    pii_counts: dict[str, int] = {}
    for name, pattern, replacement in PII_RULES:
        redacted, n = pattern.subn(replacement, redacted)
        if n > 0:
            pii_counts[name] = n

    present: list[str] = []
    missing: list[str] = []
    for _, label, pattern in CHECKLIST:
        if pattern.search(redacted):
            present.append(label)
        else:
            missing.append(label)

    score = round(len(present) / len(CHECKLIST) * 100, 1)
    return {
        "ok": True,
        "pii_detected": pii_counts,
        "pii_found": bool(pii_counts),
        "completeness_percent": score,
        "present_fields": present,
        "missing_fields": missing,
        "redacted_text": redacted,
    }


def main() -> None:
    raw = sys.argv[1] if len(sys.argv) > 1 else sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
    except json.JSONDecodeError:
        payload = {"text": raw}
    text = payload.get("text", "") if isinstance(payload, dict) else str(payload)
    if not str(text).strip():
        print(json.dumps({"ok": False, "error": "Передайте непустой текст заключения в поле 'text'."}, ensure_ascii=False))
        return
    print(json.dumps(audit(str(text)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
