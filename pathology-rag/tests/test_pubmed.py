from pathlib import Path

import httpx
import pytest

from pathrag.retrieval.external_search import _pubmed_abstracts


def test_efetch_preserves_structured_abstract_and_skips_missing():
    xml = """<PubmedArticleSet>
    <PubmedArticle><MedlineCitation><PMID>2</PMID><Article/></MedlineCitation></PubmedArticle>
    <PubmedArticle><MedlineCitation><PMID>1</PMID><Article><Abstract>
      <AbstractText Label="METHODS">An <i>inline</i> term.</AbstractText>
      <AbstractText Label="RESULTS">One finding.</AbstractText>
    </Abstract></Article></MedlineCitation></PubmedArticle>
    </PubmedArticleSet>"""

    def respond(request):
        assert request.url.path.endswith("/efetch.fcgi")
        assert dict(request.url.params) == {"db": "pubmed", "id": "1,2", "retmode": "xml"}
        return httpx.Response(200, text=xml)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert _pubmed_abstracts(client, ["1", "2"]) == {"1": "METHODS: An inline term.\nRESULTS: One finding."}


def test_pubmed_mcp_tab_sends_structured_period_and_type(monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    from pathrag.mcp_calculators import panel

    tool = {
        "name": "pubmed_search_articles",
        "inputSchema": {
            "properties": {
                "query": {"type": "string"},
                "maxResults": {"type": "integer", "default": 20},
                "offset": {"type": "integer", "default": 0},
                "sort": {"enum": ["relevance", "pub_date"], "default": "relevance"},
                "summaryCount": {"type": "integer", "default": 0},
                "dateRange": {"type": "object"},
                "publicationTypes": {"type": "array"},
            },
            "required": ["maxResults", "offset", "sort", "summaryCount"],
            "additionalProperties": False,
        },
    }
    sent = []

    def dispatch(source, method, params):
        if method == "tools/list":
            return {"tools": [tool]}, [], None
        sent.append((source, params))
        return {"structuredContent": {"pmids": ["99000011"]}}, [], None

    monkeypatch.setattr(panel, "dispatch", dispatch)
    entry = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = testing.AppTest.from_file(str(entry))
    app.run()
    next(radio for radio in app.radio if radio.label == "Раздел").set_value("Калькуляторы и источники").run()
    next(radio for radio in app.radio if radio.label == "Источник MCP").set_value("PubMed").run()

    for label, value in {
        "Поисковый запрос": "HER2-low",
        "Опубликовано с": "2021-12-04",
        "Опубликовано по": "2026-12-04",
    }.items():
        next(field for field in app.text_input if field.label == label).set_value(value)
    next(field for field in app.selectbox if field.label == "Тип публикации").select("Review")
    next(button for button in app.button if button.label == "Выполнить").click().run()

    assert not app.exception
    assert sent == [("PubMed", {
        "name": "pubmed_search_articles",
        "arguments": {
            "query": "HER2-low", "maxResults": 20, "offset": 0, "summaryCount": 0, "sort": "relevance",
            "dateRange": {"minDate": "2021/12/04", "maxDate": "2026/12/04", "dateType": "pdat"},
            "publicationTypes": ["Review"],
        },
    })]
    assert any("99000011" in item.value for item in app.json)
