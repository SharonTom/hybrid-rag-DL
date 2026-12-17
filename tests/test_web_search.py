import httpx
import pytest

from app.models.retrieval import RetrievalSource
from app.retrieval.corrective.web_search import (
    TavilyWebSearch,
    WebSearchError,
    domain_allowed,
    web_results_to_retrieval,
)

ALLOWED = ["en.wikipedia.org", "arxiv.org"]


def search(response=None, exc=None, seen=None):
    def handler(request):
        if seen is not None:
            seen.append(request)
        if exc:
            raise exc
        return response

    return TavilyWebSearch("t-key", ALLOWED, max_results=3, transport=httpx.MockTransport(handler))


def test_domain_allowlist():
    assert domain_allowed("https://en.wikipedia.org/wiki/Dropout", ALLOWED)
    assert domain_allowed("https://export.arxiv.org/abs/1", ALLOWED)
    assert not domain_allowed("https://evil-arxiv.org/x", ALLOWED)
    assert not domain_allowed("ftp://arxiv.org/x", ALLOWED)


def test_request_and_filtering():
    seen = []
    body = {"results": [
        {"title": "Dropout", "url": "https://en.wikipedia.org/wiki/Dropout", "content": "Dropout is a regularization method."},
        {"title": "Spam", "url": "https://spam.example.com/x", "content": "Buy now."},
        {"title": "Empty", "url": "https://arxiv.org/abs/2", "content": ""},
    ]}
    results = search(httpx.Response(200, json=body), seen=seen).search("dropout")
    assert [r.url for r in results] == ["https://en.wikipedia.org/wiki/Dropout"]
    sent = seen[0]
    assert sent.headers["authorization"] == "Bearer t-key"
    assert b'"include_domains"' in sent.content and b'"max_results":3' in sent.content.replace(b" ", b"")


def test_errors():
    with pytest.raises(WebSearchError):
        search(httpx.Response(500)).search("q")
    with pytest.raises(WebSearchError):
        search(exc=httpx.ConnectError("no network")).search("q")
    with pytest.raises(WebSearchError):
        TavilyWebSearch("", ALLOWED)


def test_results_become_web_chunks():
    body = {"results": [{"title": "Dropout", "url": "https://en.wikipedia.org/wiki/Dropout", "content": "Dropout text."}]}
    results = web_results_to_retrieval(search(httpx.Response(200, json=body)).search("q"))
    assert results[0].source is RetrievalSource.WEB
    assert results[0].chunk.metadata["source_type"] == "web"
    assert results[0].chunk.metadata["url"].startswith("https://en.wikipedia.org")


def test_results_from_the_same_page_are_merged():
    from app.retrieval.corrective.web_search import WebSearchResult, web_results_to_retrieval

    url = "https://en.wikipedia.org/wiki/Playtech"
    results = web_results_to_retrieval([
        WebSearchResult("Playtech", url, "Founded 1999. Founder Teddy Sagi."),
        WebSearchResult("Aristocrat", "https://en.wikipedia.org/wiki/Aristocrat_Leisure", "Slot machines."),
        WebSearchResult("Playtech", url, "Headquarters Douglas, Isle of Man."),
        WebSearchResult("Playtech", url, "Founded 1999. Founder Teddy Sagi."),
    ])
    assert [r.chunk.metadata["url"] for r in results] == [url, "https://en.wikipedia.org/wiki/Aristocrat_Leisure"]
    assert "Teddy Sagi" in results[0].chunk.text and "Douglas" in results[0].chunk.text
    assert results[0].chunk.text.count("Teddy Sagi") == 1
