"""Параметры запроса для прямого PubMed и удалённого MCP."""
import re
from calendar import monthrange
from datetime import date

PUBLICATION_TYPES = ("Review", "Systematic Review", "Meta-Analysis", "Clinical Trial", "Randomized Controlled Trial")
_TYPE_WORDS = (
    (r"систематическ\w*\s+обзор\w*|systematic reviews?", "Systematic Review"),
    (r"рандомизированн\w*\s+клиническ\w*\s+исследован\w*|randomized controlled trials?", "Randomized Controlled Trial"),
    (r"клиническ\w*\s+испытан\w*|clinical trials?", "Clinical Trial"),
    (r"мета[- ]?анализ\w*|meta-analys(?:is|es)", "Meta-Analysis"),
    (r"обзор\w*|reviews?", "Review"),
)
_NUMBERS = {
    "один": 1, "одного": 1, "два": 2, "двух": 2, "три": 3, "четыре": 4, "пять": 5,
    "шесть": 6, "семь": 7, "восемь": 8, "девять": 9, "десять": 10,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "ten": 10,
}
_RELATIVE = re.compile(r"\b(?:за\s+последн\w*|(?:in\s+the\s+)?(?:last|past))\s+(\w+)\s+(?:год\w*|лет|years?)\b", re.I)
_YEARS = re.compile(r"\b(?:за|с|from)\s+(\d{4})(?:\s*(?:[-–—]|по|to)\s*(\d{4}))?(?:\s+год\w*)?\b", re.I)
_PREFIX = re.compile(r"^(?:найди(?:те)?|покажи(?:те)?|find|show)\s+(?:(?:до\s+\w+|up to\s+\w+)\s+)?", re.I)


def parse_pubmed_query(query: str, *, today: date | None = None) -> tuple[str, str | None, str | None, str | None]:
    """Выделяет распространённые формулировки периода и типа из поискового запроса."""
    query = query.strip()
    if re.search(r"\[[^\[\]]+\]", query):
        return query, None, None, None

    start = end = publication_type = None
    relative = _RELATIVE.search(query)
    if relative:
        number = relative[1].lower()
        years = int(number) if number.isdecimal() and len(number) <= 3 else _NUMBERS.get(number, 0)
        today = today or date.today()
        if 0 < years < today.year:
            year = today.year - years
            start = date(year, today.month, min(today.day, monthrange(year, today.month)[1])).isoformat()
            end = today.isoformat()
            query = query[:relative.start()] + query[relative.end():]
    else:
        period = _YEARS.search(query)
        if period:
            start, end = f"{period[1]}-01-01", f"{period[2] or period[1]}-12-31"
            query = query[:period.start()] + query[period.end():]

    subject = _PREFIX.sub("", query)
    for pattern, kind in _TYPE_WORDS:
        match = re.match(rf"^(?:{pattern})(?:\s+(?:по|про|о|on|of|about)\b\s*|\s*$)", subject, re.I)
        if match:
            publication_type = kind
            query = subject[match.end():]
            break
    if start:
        query = re.sub(r"^(?:стать\w*|публикаци\w*|articles?|papers?)\s+(?:по|про|о|on|about)\s+", "", _PREFIX.sub("", query), flags=re.I)
    return query.strip(" ,!?.") if start or publication_type else query, start, end, publication_type


def pubmed_date_range(date_from: str | None, date_to: str | None) -> tuple[str, str]:
    start = date.fromisoformat(date_from) if date_from else date(1000, 1, 1)
    end = date.fromisoformat(date_to) if date_to else date(3000, 12, 31)
    if start > end:
        raise ValueError("Начальная дата PubMed должна предшествовать конечной")
    return start.isoformat().replace("-", "/"), end.isoformat().replace("-", "/")


def pubmed_search_term(
    query: str, *, date_from: str | None = None, date_to: str | None = None, publication_type: str | None = None,
) -> str:
    subject, start, end, kind = parse_pubmed_query(query)
    start, end, kind = date_from or start, date_to or end, publication_type or kind
    parts = [f"({subject})" if (start or end or kind) and re.search(r"\b(?:OR|AND|NOT)\b", subject) else subject or "all[sb]"]
    if start or end:
        minimum, maximum = pubmed_date_range(start, end)
        parts.append(f"({minimum}:{maximum}[dp])")
    if kind:
        normalized = kind.strip().lower()
        if normalized not in {name.lower() for name in PUBLICATION_TYPES}:
            raise ValueError(f"Неподдерживаемый тип публикации PubMed: {kind}")
        tag = f'"{normalized}"' if " " in normalized else normalized
        parts.append(f"{tag}[pt]")
    return " AND ".join(parts)
