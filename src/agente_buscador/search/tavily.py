"""Adaptador de búsqueda web para la API REST de Tavily."""

from __future__ import annotations

from typing import Any

import httpx

from agente_buscador.config import TavilySearchDepth
from agente_buscador.models import (
    SearchProviderError,
    SearchQuery,
    SearchResponse,
    SearchResult,
)
from agente_buscador.search.base import SearchProvider, parse_published_datetime
from agente_buscador.utils.urls import (
    canonicalize_url,
    classify_source_tier,
    extract_domain,
    is_valid_http_url,
)

TAVILY_COUNTRY_NAMES: dict[str, str] = {
    "es": "spain",
    "us": "united states",
    "gb": "united kingdom",
    "uk": "united kingdom",
    "mx": "mexico",
    "ar": "argentina",
    "co": "colombia",
    "cl": "chile",
    "pe": "peru",
    "fr": "france",
    "de": "germany",
    "it": "italy",
    "pt": "portugal",
    "br": "brazil",
    "ca": "canada",
}


class TavilySearchProvider(SearchProvider):
    """Implementación de SearchProvider usando POST /search de Tavily."""

    provider_name = "tavily"

    def __init__(
        self,
        api_key: str,
        *,
        search_depth: TavilySearchDepth = "advanced",
        base_url: str = "https://api.tavily.com",
        timeout_seconds: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(timeout_seconds=timeout_seconds, client=client)
        self._api_key = api_key
        self._search_depth = search_depth
        self._endpoint = f"{base_url.rstrip('/')}/search"

    def _build_payload(self, query: SearchQuery) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": query.query,
            "search_depth": self._search_depth,
            "max_results": query.max_results,
            "topic": query.topic,
            "include_answer": False,
            "include_raw_content": False,
            "include_images": False,
        }
        if query.include_domains:
            payload["include_domains"] = query.include_domains
        if query.exclude_domains:
            payload["exclude_domains"] = query.exclude_domains
        if query.days is not None:
            payload["days"] = query.days
        if query.country and query.topic == "general":
            mapped_country = TAVILY_COUNTRY_NAMES.get(query.country.lower(), query.country.lower())
            if len(mapped_country) > 2:
                payload["country"] = mapped_country
        return payload

    async def search(self, query: SearchQuery) -> SearchResponse:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = self._build_payload(query)

        try:
            response = await self._client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise SearchProviderError(
                f"Tavily devolvió HTTP {exc.response.status_code}: {exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise SearchProviderError(
                f"Error de red al consultar Tavily: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        warnings: list[str] = []
        normalized_results: list[SearchResult] = []

        for raw_item in data.get("results", []):
            raw_url = raw_item.get("url", "")
            if not is_valid_http_url(raw_url):
                warnings.append(f"Se omitió una URL inválida devuelta por Tavily: {raw_url!r}")
                continue

            canonical = canonicalize_url(raw_url)
            published_raw = raw_item.get("published_date")
            normalized_results.append(
                SearchResult(
                    title=(raw_item.get("title") or canonical).strip(),
                    url=raw_url.strip(),
                    canonical_url=canonical,
                    domain=extract_domain(canonical),
                    snippet=(raw_item.get("content") or "").strip(),
                    published_at=parse_published_datetime(published_raw),
                    published_at_raw=published_raw,
                    score=raw_item.get("score"),
                    provider=self.provider_name,
                    source_tier=classify_source_tier(canonical),
                    query=query.query,
                    raw_metadata={
                        key: value
                        for key, value in raw_item.items()
                        if key not in {"title", "url", "content", "score", "published_date"}
                    },
                )
            )

        return SearchResponse(
            query=query,
            provider=self.provider_name,
            results=normalized_results,
            warnings=warnings,
        )
