"""Метаданные источника для материала, переданного генератору."""
import re

_URL = re.compile(r"https?://[^\s<>]+", re.I)
_DOI = re.compile(r"(?:https?://(?:dx\.)?doi\.org/|doi:\s*)?(10\.\d{4,9}/\S+)", re.I)


def excerpt(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= 280 else text[:277].rsplit(" ", 1)[0] + "…"


def material_citation(material: dict) -> dict[str, str]:
    source = material.get("book_title") or material.get("source") or material.get("journal") or material.get("source_type")
    reference = material.get("page_reference") or material.get("date") or ""
    start, end = material.get("page_start"), material.get("page_end")
    if start not in (None, "", "-", 0, "0"):
        reference = f"стр. {start}"
        if end not in (None, "", "-", 0, "0") and str(end) != str(start):
            reference += f"–{end}"
    elif reference.strip() in {"стр. -", "стр. None", "стр. 0"}:
        reference = ""

    url = material.get("url") or ""
    embedded = _URL.search(reference)
    doi_match = _DOI.fullmatch(str(material.get("doi") or "").strip())
    doi = doi_match[1] if doi_match else ""
    pmid = str(material.get("pmid") or "")
    if not _URL.fullmatch(url):
        if embedded:
            url = embedded[0]
        elif doi:
            url = f"https://doi.org/{doi}"
        elif pmid.isdecimal():
            url = f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
        else:
            url = ""

    return {
        "material_id": str(material.get("id") or pmid or url),
        "source": source or "Веб-источник",
        "title": material.get("section_path") or material.get("title") or "",
        "reference": reference,
        "url": url,
        "doi": doi,
        "pmid": pmid if pmid.isdecimal() else "",
        "snippet": excerpt(material.get("text") or material.get("abstract") or material.get("summary") or material.get("snippet") or ""),
    }
