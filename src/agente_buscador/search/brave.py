"""Adaptador de búsqueda web para la API REST de Brave Search."""

from __future__ import annotations

import httpx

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


def _days_to_brave_freshness(days: int | None) -> str | None:
    if days is None:
        return None
    if days <= 1:
        return "pd"
    if days <= 7:
        return "pw"
    if days <= 31:
        return "pm"
    return "py"


class BraveSearchProvider(SearchProvider):
    """Implementación de SearchProvider usando GET /res/v1/web/search de Brave."""

    provider_name = "brave"

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://api.search.brave.com",
        timeout_seconds: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(timeout_seconds=timeout_seconds, client=client)
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/res/v1/web/search"

    def _build_query_string(self, query: SearchQuery) -> str:
        parts = [query.query]
        if query.include_domains:
            site_clauses = " OR ".join(f"site:{domain}" for domain in query.include_domains)
            if len(query.include_domains) > 1:
                parts.append(f"({site_clauses})")
            else:
                parts.append(site_clauses)
        for domain in query.exclude_domains:
            parts.append(f"-site:{domain}")
        return " ".join(parts)

    def _build_params(self, query: SearchQuery) -> dict[str, str | int]:
        params: dict[str, str | int] = {
            "q": self._build_query_string(query),
            "count": query.max_results,
            "extra_snippets": "true",
        }
        if query.language:
            params["search_lang"] = query.language.lower()
        if query.country:
            params["country"] = query.country.upper()
        freshness = _days_to_brave_freshness(query.days)
        if freshness:
            params["freshness"] = freshness
        return params

    async def search(self, query: SearchQuery) -> SearchResponse:
        headers = {
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "X-Subscription-Token": self._api_key,
        }
        params = self._build_params(query)

        try:
            response = await self._client.get(self._endpoint, params=params, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise SearchProviderError(
                f"Brave Search devolvió HTTP {exc.response.status_code}: {exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise SearchProviderError(
                f"Error de red al consultar Brave Search: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        warnings: list[str] = []
        normalized_results: list[SearchResult] = []

        web_results = data.get("web", {}).get("results", [])
        total = max(len(web_results), 1)

        for idx, raw_item in enumerate(web_results):
            raw_url = raw_item.get("url", "")
            if not is_valid_http_url(raw_url):
                warnings.append(f"Se omitió una URL inválida devuelta por Brave: {raw_url!r}")
                continue

            canonical = canonicalize_url(raw_url)
            description = (raw_item.get("description") or "").strip()
            extra_snippets = [
                str(snippet).strip()
                for snippet in raw_item.get("extra_snippets", [])
                if str(snippet).strip()
            ]
            combined_snippet = " ".join([description, *extra_snippets]).strip()

            published_raw = raw_item.get("page_age") or raw_item.get("age")
            rank_score = round(1.0 - (idx / total) * 0.5, 4)

            normalized_results.append(
                SearchResult(
                    title=(raw_item.get("title") or canonical).strip(),
                    url=raw_url.strip(),
                    canonical_url=canonical,
                    domain=extract_domain(canonical),
                    snippet=combined_snippet,
                    published_at=parse_published_datetime(published_raw),
                    published_at_raw=published_raw,
                    score=rank_score,
                    provider=self.provider_name,
                    source_tier=classify_source_tier(canonical),
                    query=query.query,
                    raw_metadata={
                        key: value
                        for key, value in raw_item.items()
                        if key not in {"title", "url", "description", "extra_snippets"}
                    },
                )
            )

        return SearchResponse(
            query=query,
            provider=self.provider_name,
            results=normalized_results,
            warnings=warnings,
        )
