"""Web fallback for corrective retrieval (Tavily search API).

The web is a separately governed source, used only on CRAG's fallback
path when the indexed corpus cannot support an answer:

* Only domains on the allowlist are searched, and any result from
  another domain is dropped again on our side.
* Results become ``Chunk`` objects marked ``source_type: web`` with
  their URL and title, so the reranker scores them against the question
  and the UI labels them as web sources.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from urllib.parse import urlparse
from uuid import NAMESPACE_URL, uuid5

import httpx

from app.generation.context_assembler import estimate_tokens
from app.models.chunk import Chunk
from app.models.retrieval import RetrievalResult, RetrievalSource

logger = logging.getLogger(__name__)

TAVILY_URL = "https://api.tavily.com/search"


class WebSearchError(RuntimeError):
    pass


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    url: str
    content: str
    published_date: str | None = None


def domain_allowed(url: str, allowed_domains: list[str]) -> bool:
    host = (urlparse(url).hostname or "").lower()
    if not host or urlparse(url).scheme not in {"http", "https"}:
        return False
    return any(host == d or host.endswith("." + d) for d in (x.lower() for x in allowed_domains))


class TavilyWebSearch:
    def __init__(
        self,
        api_key: str,
        allowed_domains: list[str],
        max_results: int = 5,
        timeout: float = 15.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise WebSearchError("Tavily API key is not configured.")
        if not allowed_domains:
            raise WebSearchError("At least one allowed web domain is required.")
        self.api_key = api_key
        self.allowed_domains = list(allowed_domains)
        self.max_results = max_results
        self.timeout = timeout
        self._transport = transport

    def search(self, query: str) -> list[WebSearchResult]:
        payload = {
            "query": query[:400],
            "max_results": self.max_results,
            "include_domains": self.allowed_domains,
            "search_depth": "basic",
            "topic": "general",
        }
        try:
            with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
                response = client.post(
                    TAVILY_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise WebSearchError(f"Web search failed: {type(exc).__name__}") from exc
        if response.status_code >= 400:
            raise WebSearchError(f"Web search returned HTTP {response.status_code}")
        try:
            items = response.json().get("results") or []
        except ValueError as exc:
            raise WebSearchError("Web search returned invalid JSON") from exc

        results: list[WebSearchResult] = []
        for item in items:
            url = str(item.get("url") or "")
            content = " ".join(str(item.get("content") or "").split())
            if not content or not domain_allowed(url, self.allowed_domains):
                continue
            results.append(WebSearchResult(
                title=str(item.get("title") or url)[:200],
                url=url,
                content=content[:2000],
                published_date=item.get("published_date"),
            ))
        logger.info("Web search returned %d allowed results", len(results))
        return results


def web_results_to_retrieval(results: list[WebSearchResult]) -> list[RetrievalResult]:
    """Wrap web results as retrieval results so the reranker can score them.

    Several results from the same page (the search engine sometimes returns
    two extracts of one article) become one result holding all their text,
    so the answer cannot cite a cut-short copy of a page.
    """
    merged: dict[str, WebSearchResult] = {}
    for item in results:
        if item.url not in merged:
            merged[item.url] = item
            continue
        first = merged[item.url]
        if item.content and item.content not in first.content:
            merged[item.url] = replace(first, content=f"{first.content}\n\n{item.content}")
    out = []
    for rank, item in enumerate(merged.values(), start=1):
        chunk = Chunk(
            document_id=uuid5(NAMESPACE_URL, item.url),
            page_number=1,
            chunk_index=0,
            text=item.content,
            token_count=estimate_tokens(item.content),
            metadata={
                "source_type": "web",
                "url": item.url,
                "title": item.title,
                "section_title": item.title,
                "published_date": item.published_date,
            },
        )
        out.append(RetrievalResult(chunk=chunk, score=1.0 / rank, source=RetrievalSource.WEB, rank=rank))
    return out
