#!/usr/bin/env python3
"""Сравнение атрибуции в Streamlit на одинаковой выдаче для старых и новых карточек."""
import json
import re
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from bs4 import BeautifulSoup
from llama_index.core import QueryBundle, VectorStoreIndex
from llama_index.core.embeddings import MockEmbedding
from search_eval import nodes, rendered_source_panels

from pathrag.config import SETTINGS
from pathrag.index import get_client, get_vector_store
from pathrag.retrieval import hybrid_retriever as retrieval


def old_citations(state):
    """Снимок контракта карточек до изменений в этом блоке."""
    docs = state.get("retrieved_docs", [])[:4]
    external = [*state.get("literature_results", []), *state.get("web_results", [])[:2]]
    if state.get("needs_external_search") and external:
        docs = []
    return [
        {"source": d.get("source"), "title": d["title"], "reference": d.get("page_reference")} for d in docs
    ] + [
        {"source": a.get("journal") or a.get("source_type") or "Веб-источник",
         "title": a["title"], "reference": a.get("date"), "url": a["url"]}
        for a in external if a.get("url")
    ]


def audit(citations, expected):
    markup = "".join(el.value for panel in rendered_source_panels(citations) for el in panel.markdown)
    cards = BeautifulSoup(markup, "html.parser").select(".cite")
    counts = {"used": len(expected), "correct_locator": 0, "complete_page_range": 0,
              "wrong_attribution": 0, "outside_model": 0, "snippets": 0}
    for card in cards:
        meta = card.select_one(".cite-meta").get_text(" ", strip=True)
        title = meta.split(" · ", 1)[0]
        if title not in expected:
            counts["outside_model"] += 1
            continue
        source, location, body = expected[title]
        matches_source = card.select_one(".cite-src").get_text(" ", strip=True) == source
        links = [link.get("href") for link in card.select("a[href]")]
        if location.startswith("https://"):
            correct = location in links
            wrong = bool(links) and not correct
        else:
            expected_start = location.split("–", 1)[0]
            correct = re.search(rf"{re.escape(expected_start)}(?!\d)", meta) is not None
            wrong = bool(re.search(r"стр\.\s*\d", meta)) and not correct
            counts["complete_page_range"] += matches_source and "–" in location and location in meta
        counts["correct_locator"] += matches_source and correct
        counts["wrong_attribution"] += wrong or not matches_source
        snippets = card.select(".cite-meta")[1:]
        normalized = " ".join(body.split())
        counts["snippets"] += any(normalized.startswith(s.get_text(" ", strip=True).rstrip("…")) for s in snippets)
    return counts


def compare(state, expected):
    prompts = []

    def answer(state, prompt, system):
        prompts.append(prompt)
        return "Ответ для проверки", "fixture"

    with patch.object(nodes, "_ask_llm", side_effect=answer):
        result = nodes.generate_answer_node(state)
    assert prompts and all(title in prompts[0] and body in prompts[0] for title, (_, _, body) in expected.items())
    old = audit(old_citations(state), expected)
    new = audit(result["citations"], expected)
    assert new["correct_locator"] == new["used"] and not new["outside_model"] and not new["wrong_attribution"], new
    assert new["snippets"] == new["used"], new
    return {"before": old, "after": new}


def main():
    book, section, body = "Книга для проверки", "Раздел патологии", "рентенокс Учебное описание ткани."
    ignored = {"title": "Лишняя публикация", "journal": "Другой журнал", "url": "https://example.org/unused"}
    with TemporaryDirectory() as tmp:
        cache = Path(tmp) / "chunks"
        cache.mkdir()
        (cache / "book.jsonl").write_text(json.dumps({
            "text": body,
            "metadata": {"book_title": book, "section_path": section, "page_start": 14, "page_end": 15},
        }) + "\n")
        with patch.object(retrieval, "SETTINGS", replace(SETTINGS, processed_dir=Path(tmp))):
            docs = retrieval._load_knowledge_corpus()
        with patch.object(retrieval, "_corpus", return_value=docs):
            retrieval._bm25_index.cache_clear()
            hits = retrieval._bm25_search("рентенокс", None, 4)
        assert len(hits) == 1
        bm25 = compare({"query": "рентенокс", "retrieved_docs": hits, "literature_results": [ignored]},
                       {section: (book, "стр. 14–15", body)})

    # Вектор взят из проверяемой коллекции. Поиск выполняется реальным Qdrant без Ollama.
    client = get_client()
    collection = SETTINGS.collection
    points, _ = client.scroll(collection, with_vectors=True, limit=16)
    vector_index = VectorStoreIndex.from_vector_store(
        get_vector_store(), embed_model=MockEmbedding(embed_dim=len(points[0].vector)),
    )
    anchors = {}
    for point in points:
        if url := point.payload.get("url"):
            anchors.setdefault(url, point.vector)
    vector_search = vector_index.as_retriever(similarity_top_k=1)
    qdrant_hits = []
    for vector in list(anchors.values())[:4]:
        retriever = SimpleNamespace(retrieve=lambda query, vector=vector: vector_search.retrieve(
            QueryBundle(query, embedding=vector),
        ))
        with patch.object(retrieval, "_qdrant_retriever", return_value=retriever):
            qdrant_hits.extend(retrieval._qdrant_search("контрольный вектор", None, 1))
    stored = client.retrieve(collection, ids=[h["id"] for h in qdrant_hits], with_payload=True)
    by_id = {str(point.id): json.loads(point.payload["_node_content"]) for point in stored}
    # Отбираем разные публикации с известными URL, чтобы не смешивать атрибуцию соседних чанков одной статьи.
    chosen = {}
    for hit in qdrant_hits:
        row = by_id[hit["id"]]
        meta = row["metadata"]
        if meta.get("url"):
            chosen.setdefault(meta["section_path"], (hit, (meta["book_title"], meta["url"], row["text"])))
    assert chosen
    qdrant = compare(
        {"query": "контрольный вектор", "retrieved_docs": [hit for hit, _ in chosen.values()]},
        {title: expected for title, (_, expected) in chosen.items()},
    )

    articles = [
        {"title": "Статья со ссылкой", "journal": "Журнал A", "abstract": "Первая аннотация.",
         "url": "https://example.org/article", "pmid": "99000001"},
        {"title": "Статья с DOI", "journal": "Журнал B", "abstract": "Вторая аннотация.",
         "doi": "10.1234/example"},
        {"title": "Статья с PMID", "journal": "Журнал C", "abstract": "Третья аннотация.",
         "pmid": "99000003"},
    ]
    external = compare(
        {"query": "внешний поиск", "needs_external_search": True, "retrieved_docs": hits, "literature_results": articles},
        {
            "Статья со ссылкой": ("Журнал A", "https://example.org/article", "Первая аннотация."),
            "Статья с DOI": ("Журнал B", "https://doi.org/10.1234/example", "Вторая аннотация."),
            "Статья с PMID": ("Журнал C", "https://pubmed.ncbi.nlm.nih.gov/99000003/", "Третья аннотация."),
        },
    )
    print(json.dumps({"bm25": bm25, "qdrant": qdrant, "external": external}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
