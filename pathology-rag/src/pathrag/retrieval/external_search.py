"""Инструменты внешнего поиска: PubMed, arXiv, bioRxiv и Веб-поиск."""
import logging
import xml.etree.ElementTree as ET
from typing import Any

import httpx

from .pubmed_query import pubmed_search_term

log = logging.getLogger("pathrag.retrieval.external")


_EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def _pubmed_abstracts(client: httpx.Client, pmids: list[str]) -> dict[str, str]:
    try:
        response = client.get(
            f"{_EUTILS}/efetch.fcgi", params={"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"},
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)
    except (httpx.HTTPError, ET.ParseError) as exc:
        log.warning("PubMed abstracts unavailable: %s", exc)
        return {}

    abstracts = {}
    for record in [*root.findall("./PubmedArticle/MedlineCitation"), *root.findall("./PubmedBookArticle/BookDocument")]:
        pmid = record.findtext("PMID")
        sections = []
        for section in record.findall("./Article/Abstract/AbstractText") + record.findall("./Abstract/AbstractText"):
            text = " ".join("".join(section.itertext()).split())
            if text:
                label = section.get("Label")
                sections.append(f"{label}: {text}" if label else text)
        if pmid and sections:
            abstracts[pmid.strip()] = "\n".join(sections)
    return abstracts


def search_pubmed(
    query: str, max_results: int = 4, *,
    date_from: str | None = None, date_to: str | None = None, publication_type: str | None = None,
) -> list[dict[str, Any]]:
    """Поиск в PubMed с датами YYYY-MM-DD и типом публикации."""
    if max_results <= 0 or not (query.strip() or date_from or date_to or publication_type):
        return []
    term = pubmed_search_term(query, date_from=date_from, date_to=date_to, publication_type=publication_type)
    try:
        with httpx.Client(timeout=3.0) as client:
            response = client.get(f"{_EUTILS}/esearch.fcgi", params={
                "db": "pubmed", "term": term, "retmax": str(max_results), "retmode": "json", "sort": "relevance",
            })
            response.raise_for_status()
            pmids = response.json().get("esearchresult", {}).get("idlist", [])
            if not pmids:
                return []
            summary = client.get(f"{_EUTILS}/esummary.fcgi", params={
                "db": "pubmed", "id": ",".join(pmids), "retmode": "json",
            })
            summary.raise_for_status()
            records = summary.json().get("result", {})
            results = []
            for pmid in pmids:
                doc = records.get(pmid)
                if not doc or "error" in doc:
                    continue
                authors = [author["name"] for author in doc.get("authors", []) if author.get("name")]
                doi = next((item["value"] for item in doc.get("articleids", [])
                            if item.get("idtype") == "doi" and item.get("value")), "")
                results.append({
                    "title": doc.get("title", "Без названия"),
                    "authors": authors[:3],
                    "journal": doc.get("source", "PubMed"),
                    "date": doc.get("pubdate", ""),
                    "publication_types": doc.get("pubtype") or [],
                    "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    "pmid": pmid,
                    "doi": doi,
                    "source_type": "PubMed peer-reviewed",
                })
            if results:
                abstracts = _pubmed_abstracts(client, [article["pmid"] for article in results])
                for article in results:
                    if article["pmid"] in abstracts:
                        article["abstract"] = abstracts[article["pmid"]]
            return results
    except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
        log.warning("PubMed search failed: %s", exc)
        return []


def search_arxiv(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Поиск препринтов в arXiv API."""
    results = []
    try:
        url = "http://export.arxiv.org/api/query"
        params = {
            "search_query": f"all:{query}",
            "start": "0",
            "max_results": str(max_results),
            "sortBy": "relevance",
        }
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(url, params=params)
            if resp.status_code != 200:
                return []

            root = ET.fromstring(resp.text)
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                title_elem = entry.find("atom:title", ns)
                summary_elem = entry.find("atom:summary", ns)
                id_elem = entry.find("atom:id", ns)

                title = title_elem.text.strip().replace("\n", " ") if title_elem is not None else ""
                summary = summary_elem.text.strip().replace("\n", " ") if summary_elem is not None else ""
                paper_url = id_elem.text.strip() if id_elem is not None else ""

                authors = []
                for author in entry.findall("atom:author", ns):
                    name_elem = author.find("atom:name", ns)
                    if name_elem is not None and name_elem.text:
                        authors.append(name_elem.text)

                if title:
                    results.append({
                        "title": title,
                        "authors": authors[:3],
                        "summary": summary[:300] + "..." if len(summary) > 300 else summary,
                        "url": paper_url,
                        "source_type": "arXiv preprint",
                    })
    except Exception as e:
        log.warning("arXiv search failed: %s", e)
    return results


def search_web(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Поиск в интернете через DuckDuckGo Search."""
    results = []
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                from ddgs import DDGS
            except ImportError:
                from duckduckgo_search import DDGS

            with DDGS(timeout=4.0) as ddgs:
                raw_results = list(ddgs.text(query, max_results=max_results))
                for r in raw_results:
                    results.append({
                        "title": r.get("title", ""),
                        "snippet": r.get("body", ""),
                        "url": r.get("href", ""),
                        "source_type": "Web search",
                    })
    except Exception as e:
        log.warning("Web search failed: %s", e)
    return results
