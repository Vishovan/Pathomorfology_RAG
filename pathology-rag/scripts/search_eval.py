#!/usr/bin/env python3
"""Воспроизводимая оценка поисковых компонентов без вызовов LLM."""
import argparse
import hashlib
import html
import json
import logging
import re
import subprocess
import sys
from collections import Counter
from datetime import date
from functools import partial
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "search_eval"
sys.path.insert(0, str(ROOT / "src"))

from pathrag import index
from pathrag.agent import ask_agent, llm, nodes, pathology_agent
from pathrag.config import KNOWLEDGE_DIR, SETTINGS
from pathrag.mcp_calculators import network
from pathrag.mcp_calculators.pubmed import pubmed_arguments
from pathrag.retrieval import external_search, hybrid_retriever, image_retriever, pubmed_query


def run_cases(split, corpus, blocks=None, *, render_sources=False):
    checks = {
        "text": partial(check_text, corpus=corpus),
        "atlas": check_atlas,
        "citations": partial(check_citation, corpus=corpus, render_sources=render_sources),
        "pubmed": check_pubmed,
        "pubmed_mcp": check_pubmed_mcp,
        "compound": check_compound,
    }
    cases = [case for case in load_cases(split) if blocks is None or case["block"] in blocks]
    with patch.object(index, "qdrant_collection_ready", return_value=False):
        return [{**case, **checks[case["block"]](case)} for case in cases]


def load_cases(split):
    dev, holdout = [
        json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("dev", "holdout")
    ]
    overlap = {c["group"] for c in dev} & {c["group"] for c in holdout}
    ids = [case["id"] for case in dev + holdout]
    if overlap or len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate case ID or group across splits: {overlap}")
    return dev if split == "dev" else holdout


def content_key(doc):
    return hashlib.sha256(" ".join(doc["text"].split()).encode()).hexdigest()


def check_text(case, corpus):
    hits = hybrid_retriever.retrieve(case["query"], filters=case["expected"]["filters"], top_k=4)
    return score_text_hits(case, corpus, hits)


def score_text_hits(case, corpus, hits):
    relevant = need_chunks(corpus, case["expected"]["relevant"])
    gold_by_content = {content_key(doc): doc["id"] for doc in relevant}
    matched = [
        (rank, gold_by_content[content_key(doc)])
        for rank, doc in enumerate(hits, 1)
        if content_key(doc) in gold_by_content
    ]
    result = {"actual_ids": [doc["id"] for doc in hits], "expected_empty": not relevant}
    if not relevant:
        return {**result, "status": "pass" if not hits else "fail"}
    return {
        **result,
        "matched": [id_ for _, id_ in matched],
        "rr_at_4": 1 / matched[0][0] if matched else 0.0,
        "recall_at_4": len({id_ for _, id_ in matched}) / len(relevant),
    }


def need_chunks(corpus, ids):
    docs = []
    for id_ in ids:
        matches = [doc for doc in corpus if doc["id"] == id_]
        if len(matches) != 1:
            raise ValueError(f"Expected one corpus chunk for {id_}, found {len(matches)}")
        docs.extend(matches)
    return docs


def atlas_ids(hits):
    return [hit.get("id") or hit["image_id"] for hit in hits]


def check_atlas(case):
    expected = case["expected"]
    known_ids = {image["id"] for image in image_retriever.load_local_images()}
    unknown_ids = set(expected["ids"]) - known_ids
    if unknown_ids:
        raise ValueError(f"Unknown atlas IDs in {case['id']}: {sorted(unknown_ids)}")
    filters = expected["filters"]
    if expected["filter_origin"] == "query":
        with patch.object(nodes, "search_pathology_images", wraps=image_retriever.search_pathology_images) as search:
            hits = nodes.image_search_node({"query": case["query"]})["retrieved_images"]
        applied = {key: search.call_args.kwargs.get(key) for key in filters}
    else:
        hits = image_retriever.search_pathology_images(case["query"], k=4, **filters)
        applied = filters
    ids = atlas_ids(hits)
    metadata_ok = all(
        value.casefold() in (hit.get(k) or "").casefold()
        for hit in hits for k, value in filters.items()
    )
    ok = set(ids) == set(expected["ids"]) and metadata_ok and applied == filters
    return {
        "actual_ids": ids, "applied_filters": applied, "metadata_ok": metadata_ok,
        "expected_empty": not expected["ids"], "status": "pass" if ok else "fail",
        "missing_feature": applied != filters,
    }


def check_citation(case, corpus, *, render_sources=False):
    expected = case["expected"]
    result = nodes.generate_answer_node({
        "query": case["query"], "intent": "pathology_qa", "use_llm": False,
        "retrieved_docs": need_chunks(corpus, [expected["chunk_id"]]) if expected["chunk_id"] else [],
    })
    citations = result["citations"]
    citation = citations[0] if len(citations) == 1 else {}
    reference = citation.get("reference", "")
    if not expected["chunk_id"]:
        ok = not citations
    elif "url" in expected:
        embedded_urls = re.findall(r"https?://\S+", reference)
        locator_ok = (citation.get("url") or next(iter(embedded_urls), "")) == expected["url"]
        ok = locator_ok and citation.get("source") == expected["source"]
    else:
        ok = reference == expected["page"] and citation.get("source") == expected["source"]
    report = {"actual": citations, "status": "pass" if ok else "fail"}
    if render_sources:
        rendered = check_rendered_sources(citations, expected)
        report.update(render_status="pass" if rendered else "fail")
    return report


def rendered_source_panels(citations):
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(ROOT / "streamlit_app.py"))
    app.session_state["workspace_section"] = "Справочный поиск"
    app.session_state["messages"] = [{"role": "assistant", "content": "Проверка источников", "citations": citations}]
    with patch.object(llm, "is_local_ollama_available", return_value=False):
        app.run()
    if app.exception:
        raise RuntimeError(f"Streamlit: {app.exception[0].message}")
    return [panel for panel in app.expander if panel.label.startswith("Источники (")]


def check_rendered_sources(citations, expected):
    panels = rendered_source_panels(citations)
    if not expected["chunk_id"]:
        return not panels
    if len(panels) != 1 or panels[0].label != "Источники (1)":
        return False
    markup = "".join(item.value for item in panels[0].markdown)
    source = html.escape(expected["source"])
    if "url" in expected:
        return source in markup and f'href="{html.escape(expected["url"])}"' in markup
    return source in markup and html.escape(expected["page"]) in markup and "href=" not in markup


def mock_articles(pmids, metadata=None):
    metadata = metadata or {}
    return {
        "result": {
            pmid: {"title": f"Synthetic article {pmid}", "authors": [{"name": "Fixture A"}],
                   "source": "Synthetic Journal", "pubdate": "2024", **metadata.get(pmid, {})}
            for pmid in reversed(pmids)
        }
    }


def check_pubmed(case):
    expected = case["expected"]
    pmids = expected["pmids"]
    records = mock_articles(pmids, expected.get("metadata"))
    requests = []
    target_search = {"db": "pubmed", "retmode": "json", "sort": "relevance",
                     "retmax": str(expected["max_results"]), "term": expected["term"]}

    def respond(request):
        endpoint = request.url.path.rsplit("/", 1)[-1]
        params = dict(request.url.params)
        requests.append({"endpoint": endpoint, "params": params})
        if endpoint == "esearch.fcgi":
            if expected["outcome"] == "upstream_503":
                return httpx.Response(503)
            return httpx.Response(200, json={"esearchresult": {"idlist": pmids if params == target_search else []}})
        if endpoint == "esummary.fcgi":
            return httpx.Response(200, json=records)
        if endpoint == "efetch.fcgi":
            fetch_outcome = expected.get("fetch_outcome")
            if fetch_outcome == "http_503":
                return httpx.Response(503)
            if fetch_outcome == "malformed_xml":
                return httpx.Response(200, text="<PubmedArticleSet")
            if fetch_outcome == "timeout":
                raise httpx.ReadTimeout("fixture timeout", request=request)
            from xml.etree.ElementTree import Element, SubElement, tostring

            root = Element("PubmedArticleSet")
            for pmid, abstract in reversed(tuple(expected["abstracts"].items())):
                citation = SubElement(SubElement(root, "PubmedArticle"), "MedlineCitation")
                SubElement(citation, "PMID").text = pmid
                article = SubElement(citation, "Article")
                SubElement(SubElement(article, "Abstract"), "AbstractText").text = abstract
            return httpx.Response(200, content=tostring(root), headers={"Content-Type": "application/xml"})
        return httpx.Response(404)

    client = partial(httpx.Client, transport=httpx.MockTransport(respond))
    class FixtureDate(date):
        @classmethod
        def today(cls):
            return date(2026, 12, 4)

    filters = case.get("filters", {})
    with patch.object(external_search.httpx, "Client", client), patch.object(pubmed_query, "date", FixtureDate):
        articles = external_search.search_pubmed(case["query"], max_results=expected["max_results"], **filters)
        direct_requests = list(requests)
        model_metrics = check_pubmed_model_inputs(case, expected) if case.get("model_paths") else {}
    requests = direct_requests

    ids = [article.get("pmid") for article in articles]
    abstracts = {article["pmid"]: article.get("abstract") for article in articles}
    abstract_ok = {pmid: value for pmid, value in abstracts.items() if value} == expected["abstracts"]
    endpoints = [item["endpoint"] for item in requests]
    expected_endpoints = ["esearch.fcgi"]
    if pmids:
        expected_endpoints.append("esummary.fcgi")
    if pmids:
        expected_endpoints.append("efetch.fcgi")
    summary_ok = not pmids or (
        len(requests) > 1 and requests[1]["params"] == {"db": "pubmed", "id": ",".join(pmids), "retmode": "json"}
    )
    search_ok = bool(requests) and requests[0]["params"] == target_search
    urls_ok = all(a.get("url") == f"https://pubmed.ncbi.nlm.nih.gov/{a.get('pmid')}/" for a in articles)
    fetch_ok = not pmids or (
        len(requests) == 3 and requests[2]["params"] == {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
    )
    retained = sum(
        article.get("title") == records["result"][article["pmid"]]["title"]
        and article.get("journal") == records["result"][article["pmid"]]["source"]
        and article.get("date") == records["result"][article["pmid"]]["pubdate"]
        and article.get("authors") == ["Fixture A"]
        and article.get("url") == f"https://pubmed.ncbi.nlm.nih.gov/{article['pmid']}/"
        for article in articles if article["pmid"] in records["result"]
    )
    criteria = expected.get("criteria")
    metrics = dict(model_metrics)
    if criteria:
        matching = sum(
            criteria["start"] <= article["date"] <= criteria["end"]
            and criteria["publication_type"] in article.get("publication_types", [])
            for article in articles
        )
        metrics["filter_compliance"] = {"passed": matching, "total": len(articles)}
    if expected.get("fetch_outcome"):
        metrics["bibliography_retention_on_fetch_failure"] = {"passed": retained, "total": len(pmids)}
    if expected["abstracts"] and len(expected["abstracts"]) < len(pmids):
        missing_abstracts = set(pmids) - expected["abstracts"].keys()
        metrics["bibliography_retention_without_abstract"] = {
            "passed": len(missing_abstracts.intersection(ids)), "total": len(missing_abstracts),
        }
    ok = (
        ids == pmids and urls_ok and abstract_ok and search_ok and summary_ok and fetch_ok
        and endpoints == expected_endpoints and retained == len(pmids)
        and all(metric["passed"] == metric["total"] for metric in metrics.values())
    )
    return {
        "actual_pmids": ids, "actual_abstracts": abstracts, "requests": requests,
        "expected_empty": not pmids and expected["outcome"] == "ok",
        "simulated_upstream_error": expected["outcome"] != "ok" or bool(expected.get("fetch_outcome")),
        "metrics": metrics,
        "missing_feature": not abstract_ok or not search_ok, "status": "pass" if ok else "fail",
    }


def check_pubmed_model_inputs(case, expected):
    metrics = {}
    for mode in case["model_paths"]:
        model_inputs = []
        paths = {"fixed": None, "grader": "pathology", "agent": "pubmed_agent"}

        def completion(url, payload, headers, timeout, *, model_inputs=model_inputs, mode=mode):
            if "tools" in payload:
                assert [tool["function"]["name"] for tool in payload["tools"]] == ["search_pubmed"]
                message = {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "fixture-call", "type": "function", "function": {
                        "name": "search_pubmed", "arguments": json.dumps({"query": "HER2-low"}),
                    },
                }]}
            else:
                model_inputs.extend(item["content"] for item in payload["messages"] if item["role"] in ("user", "tool"))
                if mode == "agent":
                    assert payload["messages"][-1]["role"] == "tool"
                    assert payload["messages"][-1]["tool_call_id"] == "fixture-call"
                message = {"role": "assistant", "content": "Synthetic answer with sources"}
            return httpx.Response(200, json={"choices": [{"message": message}]}, request=httpx.Request("POST", url))

        with (
            patch.object(llm, "_post_json", side_effect=completion),
            patch.object(nodes, "retrieve", return_value=[{"text": "unrelated local content"}]),
            patch.object(nodes, "search_pathology_images", return_value=[]),
            patch.object(nodes, "search_arxiv", return_value=[]),
            patch.object(nodes, "search_web", return_value=[]),
        ):
            state = ask_agent(case["query"], mode=paths[mode], llm_provider="groq", llm_api_key="fixture", use_llm=True)
        text = "\n".join(model_inputs)
        if mode == "agent":
            articles = {a["pmid"]: a for a in json.loads(model_inputs[-1])}
            matched = sum(
                articles.get(pmid, {}).get("abstract") == value
                and articles[pmid]["url"] == f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
                for pmid, value in expected["abstracts"].items()
            )
        else:
            publications = re.split(r"(?m)^\[\d+\] Публикация: ", text)[1:]
            matched = sum(
                any(value in publication and f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" in publication
                    for publication in publications)
                for pmid, value in expected["abstracts"].items()
            )
        if mode == "grader" and (not state.get("needs_external_search") or "unrelated local content" in text):
            matched = 0
        if not state.get("is_llm_generated"):
            matched = 0
        metrics[f"abstracts_to_model_{mode}"] = {"passed": matched, "total": len(expected["abstracts"])}
    return metrics


def check_pubmed_mcp(case):
    expected = case["expected"]
    calls = []
    schema = case.get("schema")
    catalog = {"tools": [{"name": "pubmed_search_articles", "inputSchema": schema}]}
    data = expected.get("structured_content")
    if data is None:
        data = {"articles": [{"pmid": pmid, "abstract": expected["abstracts"][pmid]} for pmid in expected["pmids"]]}

    def respond(request):
        if request.method == "DELETE":
            calls.append("DELETE")
            return httpx.Response(204)
        packet = json.loads(request.content)
        calls.append(packet["method"])
        method = packet["method"]
        if method == "initialize":
            return httpx.Response(
                200, headers={"Mcp-Session-Id": "fixture"},
                json={"jsonrpc": "2.0", "id": packet["id"], "result": {"protocolVersion": network.REVISION}},
            )
        if method == "notifications/initialized":
            return httpx.Response(202)
        if method == "tools/list":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": packet["id"], "result": catalog})
        params = packet["params"]
        query = params["arguments"]["query"]
        filters_ok = (
            params["arguments"] == expected["arguments"] if schema
            else query == case["query"] and all(f in query for f in expected["filters"])
        )
        valid = (
            method == "tools/call" and params["name"] == "pubmed_search_articles"
            and filters_ok
            and request.headers.get("Mcp-Session-Id") == "fixture"
            and request.headers.get("MCP-Protocol-Version") == network.REVISION
        )
        reply = {"jsonrpc": "2.0", "id": packet["id"],
                 "result": {"structuredContent": data if valid else {}}}
        if expected["wire"] == "sse":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  text="event: message\ndata: " + json.dumps(reply) + "\n\n")
        return httpx.Response(200, json=reply)

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(respond))
    with patch.object(network.httpx, "AsyncClient", client):
        arguments = {"query": case["query"]}
        if schema:
            response, _, catalog_error = network.invoke_network("PubMed", "tools/list", {})
            if catalog_error:
                return {"status": "fail", "error": catalog_error}
            tool_schema = response["tools"][0]["inputSchema"]
            arguments.update({
                key: spec["default"] for key, spec in tool_schema["properties"].items()
                if key in tool_schema["required"] and "default" in spec
            })
            arguments = pubmed_arguments(tool_schema, arguments, **case.get("filters", {}))
        params = {"name": "pubmed_search_articles", "arguments": arguments}
        result, _, error = network.invoke_network("PubMed", "tools/call", params)
    found = result.get("structuredContent", {})
    session = ["initialize", "notifications/initialized"]
    expected_calls = session + ["tools/call", "DELETE"]
    if schema:
        expected_calls = session + ["tools/list", "DELETE"] + expected_calls
    ok = not error and found == data and calls == expected_calls
    return {"actual": found.get("articles", found), "calls": calls, "error": error, "status": "pass" if ok else "fail"}


def check_compound(case):
    expected = case["expected"]["branches"]
    pmids = expected.get("pubmed", [])

    def respond(request):
        if request.url.path.endswith("/efetch.fcgi"):
            return httpx.Response(200, text="<PubmedArticleSet/>")
        payload = (
            {"esearchresult": {"idlist": pmids}}
            if request.url.path.endswith("/esearch.fcgi") else mock_articles(pmids)
        )
        return httpx.Response(200, json=payload)

    client = partial(httpx.Client, transport=httpx.MockTransport(respond))
    state = {}
    visited = []
    with (
        patch.object(external_search.httpx, "Client", client),
        patch.object(nodes, "search_arxiv", return_value=[]),
        patch.object(nodes, "search_web", return_value=[]),
    ):
        for update in pathology_agent.stream({"query": case["query"], "use_llm": False}, stream_mode="updates"):
            for name, value in update.items():
                visited.append(name)
                state.update(value)
    actual = {
        "text": [d["id"] for d in state.get("retrieved_docs", [])],
        "atlas": atlas_ids(state.get("retrieved_images", [])),
        "pubmed": [d["pmid"] for d in state.get("literature_results", [])],
    }
    executed = {
        "text": "retrieve_pathology" in visited,
        "atlas": "retrieved_images" in state,
        "pubmed": "literature_search" in visited,
    }
    branch_ok = {}
    for branch, ids in expected.items():
        hits = actual[branch]
        result_ok = bool(set(ids) & set(hits)) if branch == "text" and ids else hits == ids
        branch_ok[branch] = executed[branch] and result_ok
    required_nodes = {
        "text": "retrieve_pathology", "atlas": "image_search", "pubmed": "literature_search",
    }
    missing = [branch for branch in expected if required_nodes[branch] not in visited]
    return {
        "intent": state.get("intent"), "nodes": visited, "actual_ids": actual,
        "branch_pass": branch_ok, "expected_empty_branches": [b for b, ids in expected.items() if not ids],
        "missing_requested_nodes": missing,
        "status": "pass" if all(branch_ok.values()) and not missing else "fail",
    }


def summarize(rows):
    summary = {}
    for block in dict.fromkeys(r["block"] for r in rows):
        cases = [r for r in rows if r["block"] == block]
        scored = [r for r in cases if "status" in r]
        empties = [r for r in cases if r.get("expected_empty")]
        totals = {"cases": len(cases)}
        if scored:
            totals.update(passed=sum(r["status"] == "pass" for r in scored), scored=len(scored))
        rendered = [r for r in cases if "render_status" in r]
        if rendered:
            totals["rendered"] = {"passed": sum(r["render_status"] == "pass" for r in rendered), "total": len(rendered)}
        if empties:
            totals["expected_empty"] = {"passed": sum(r["status"] == "pass" for r in empties), "total": len(empties)}
        ranked = [r for r in cases if "rr_at_4" in r]
        if ranked:
            totals.update(ranked=len(ranked), mrr_at_4=mean(r["rr_at_4"] for r in ranked),
                          recall_at_4=mean(r["recall_at_4"] for r in ranked))
        missing = [r["id"] for r in cases if r.get("missing_feature") or r.get("missing_requested_nodes")]
        if missing:
            totals["missing_feature_cases"] = missing
        metrics = {}
        for row in cases:
            for name, result in row.get("metrics", {}).items():
                current = metrics.setdefault(name, {"passed": 0, "total": 0})
                current["passed"] += result["passed"]
                current["total"] += result["total"]
        if metrics:
            totals["metrics"] = metrics
        summary[block] = totals
    return summary


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(corpus, split):
    paths = [KNOWLEDGE_DIR / name for name in ("breast_cancer.json", "general_pathology.json", "images_db.json")]
    paths += sorted((KNOWLEDGE_DIR / "corpus").glob("*.jsonl"))
    paths += sorted((SETTINGS.processed_dir / "chunks").glob("*.jsonl"))
    duplicate_ids = {i: n for i, n in Counter(d["id"] for d in corpus).items() if n > 1}
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return {
        "git_head": head,
        "python": sys.version.split()[0],
        "httpx": httpx.__version__,
        "corpus_counts": dict(Counter(d["category"] for d in corpus)),
        "atlas_count": len(image_retriever.load_local_images()),
        "duplicate_chunk_ids": duplicate_ids,
        "sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in paths},
        "fixture_sha256": file_hash(FIXTURES / f"{split}.json"),
    }


def check_qdrant(split, corpus, blocks=None):
    report = {}
    for kind, collection in (("hybrid", SETTINGS.collection), ("atlas_qdrant", SETTINGS.images_collection)):
        block = "text" if kind == "hybrid" else "atlas"
        if blocks is not None and block not in blocks:
            continue
        modes = ("hybrid", "dense") if kind == "hybrid" else (kind,)
        try:
            client = index.get_client()
            if not client.collection_exists(collection):
                report.update({mode: {"status": "missing_collection", "collection": collection} for mode in modes})
                continue
            count = client.count(collection, exact=True).count
        except Exception as exc:
            report.update({
                mode: {"status": "unavailable", "collection": collection, "error": type(exc).__name__}
                for mode in modes
            })
            continue
        result = {"collection": collection, "points": count, "embedding_model": SETTINGS.embed_model}
        if not count:
            report.update({mode: {**result, "status": "empty_index"} for mode in modes})
            continue
        if kind == "hybrid":
            report.update({mode: {**result, **scores} for mode, scores in check_vector_modes(split, corpus).items()})
        else:
            # Use the vector atlas entry point directly so fallback cannot hide errors.
            from pathrag.image_search import search_images

            cases = [c for c in load_cases(split) if c["block"] == "atlas"
                     and c["expected"]["filter_origin"] == "kwargs"]
            vector_rows = []
            for case in cases:
                filters = case["expected"]["filters"]
                try:
                    hits = search_images(case["query"], k=4, **filters)
                except Exception as exc:
                    report[kind] = {**result, "status": "unavailable", "error": type(exc).__name__}
                    break
                vector_rows.append({"id": case["id"], "qdrant_ids": atlas_ids(hits),
                                    "expected_local_ids": case["expected"]["ids"]})
            else:
                report[kind] = {**result, "status": "needs_vector_atlas_labels",
                                "reason": "Fixture IDs refer to the bundled atlas only.", "rows": vector_rows}
    return report


def check_vector_modes(split, corpus):
    hybrid_rows = []
    dense_rows = []
    vector_hits = []
    real_search = hybrid_retriever._qdrant_search

    def record(*args, **kwargs):
        hits = real_search(*args, **kwargs)
        vector_hits.extend(hits)
        return hits

    with patch.object(hybrid_retriever, "_qdrant_search", side_effect=record):
        for case in load_cases(split):
            if case["block"] != "text":
                continue
            vector_hits.clear()
            hybrid = check_text(case, corpus)
            meta = {"id": case["id"], "block": "text", "vector_candidates": len(vector_hits)}
            hybrid_rows.append({**meta, **hybrid})
            dense_rows.append({**meta, **score_text_hits(case, corpus, vector_hits)})
    active = sum(row["vector_candidates"] > 0 for row in dense_rows)
    status = {"status": "measured" if active else "no_vector_hits", "cases_with_vector_hits": active}
    return {
        "hybrid": {**status, "rows": hybrid_rows,
                   "summary_hybrid_with_fallback": summarize(hybrid_rows) if active else {}},
        "dense": {**status, "rows": dense_rows, "summary": summarize(dense_rows) if active else {}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--block", action="append", choices=("text", "atlas", "pubmed", "compound", "citations"))
    parser.add_argument("--render-sources", action="store_true", help="Also render citations in Streamlit AppTest")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--qdrant", action="store_true", help="Also evaluate dense and hybrid Qdrant search")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    blocks = set(args.block) if args.block else None
    if blocks is not None and "pubmed" in blocks:
        blocks.add("pubmed_mcp")
    corpus = hybrid_retriever._corpus()
    rows = run_cases(args.split, corpus, blocks, render_sources=args.render_sources)
    report = {"split": args.split, "version": provenance(corpus, args.split),
              "local_mode": "bm25_only", "pubmed_mode": "mock_http",
              "summary": summarize(rows), "cases": rows}
    if args.qdrant:
        report["qdrant"] = check_qdrant(args.split, corpus, blocks)
    if args.output:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        terminal = {key: value for key, value in report.items() if key not in ("version", "cases")}
    else:
        terminal = report
    print(json.dumps(terminal, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
