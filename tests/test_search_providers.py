"""Tests unitarios de la Fase 1: configuración, URLs, búsqueda y variantes."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import httpx
import pytest

from agente_buscador.browser.extractor import extract_page_content
from agente_buscador.config import Settings
from agente_buscador.models import (
    ConfigurationError,
    IntentType,
    SearchProviderError,
    SearchQuery,
    SearchResult,
    SourceTier,
)
from agente_buscador.search.base import parse_published_datetime
from agente_buscador.search.brave import BraveSearchProvider
from agente_buscador.search.factory import create_search_provider
from agente_buscador.search.tavily import TavilySearchProvider
from agente_buscador.search.variants import (
    detect_intent,
    extract_budget_constraint,
    generate_query_variants,
)
from agente_buscador.utils.urls import (
    canonicalize_url,
    classify_source_tier,
    deduplicate_search_results,
    extract_domain,
    is_listing_or_search_url,
    is_retail_store,
    is_social_or_editorial,
    is_valid_http_url,
)


def test_settings_defaults_and_empty_key_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TAVILY_API_KEY", "   ")
    monkeypatch.setenv("BRAVE_SEARCH_API_KEY", "")
    settings = Settings(_env_file=None)

    assert settings.search_provider == "tavily"
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-2.5-pro"
    assert settings.vision_provider == "gemini"
    assert settings.vision_model == "gemini-2.5-pro"
    assert settings.tavily_api_key is None
    assert settings.brave_search_api_key is None

    with pytest.raises(ConfigurationError, match="TAVILY_API_KEY"):
        settings.get_search_api_key("tavily")

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        settings.get_model_api_key("gemini")


def test_url_canonicalization_and_source_classification() -> None:
    assert is_valid_http_url("https://example.com/path")
    assert not is_valid_http_url("ftp://example.com/file")
    assert not is_valid_http_url("https://example.com/bad url")

    normalized = canonicalize_url(
        "HTTPS://WWW.Example.com:443/ofertas/item/?b=2&utm_source=x&fbclid=123&a=1#frag"
    )
    assert normalized == "https://www.example.com/ofertas/item?a=1&b=2"
    assert extract_domain(normalized) == "example.com"

    assert classify_source_tier("https://arxiv.org/abs/2501.00001") == SourceTier.PRIMARY
    assert classify_source_tier("https://www.boe.es/diario_boe/") == SourceTier.PRIMARY
    assert classify_source_tier("https://docs.python.org/3/") == SourceTier.OFFICIAL
    assert classify_source_tier("https://boards.greenhouse.io/acme/jobs/1") == SourceTier.OFFICIAL
    assert classify_source_tier("https://www.indeed.es/jobs?q=python") == SourceTier.AGGREGATOR
    assert classify_source_tier("https://www.chollometro.com/ofertas/x") == SourceTier.AGGREGATOR
    assert classify_source_tier("https://medium.com/@author/post") == SourceTier.SECONDARY
    assert classify_source_tier("https://tienda-directa.example/producto") == SourceTier.UNKNOWN


def test_deduplicate_search_results_merges_best_fields() -> None:
    r1 = SearchResult(
        title="Item A",
        url="https://tienda.example/item?utm_source=1",
        canonical_url="https://tienda.example/item",
        domain="tienda.example",
        snippet="Corto",
        score=0.6,
        provider="tavily",
    )
    r2 = SearchResult(
        title="Item A - Tienda",
        url="https://tienda.example/item",
        canonical_url="https://tienda.example/item",
        domain="tienda.example",
        snippet="Descripción mucho más completa del producto con precio",
        published_at=datetime(2026, 11, 20, tzinfo=UTC),
        score=0.9,
        provider="tavily",
    )

    deduped = deduplicate_search_results([r1, r2])
    assert len(deduped) == 1
    assert deduped[0].title == "Item A - Tienda"
    assert deduped[0].score == 0.9
    assert deduped[0].published_at == datetime(2026, 11, 20, tzinfo=UTC)
    assert "completa" in deduped[0].snippet


def test_parse_published_datetime_formats() -> None:
    ref = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    assert parse_published_datetime("2026-11-20T10:30:00Z") == datetime(
        2026, 11, 20, 10, 30, tzinfo=UTC
    )
    assert parse_published_datetime("2 days ago", reference_now=ref) == datetime(
        2026, 11, 26, 12, 0, tzinfo=UTC
    )
    assert parse_published_datetime("hace 3 días", reference_now=ref) == datetime(
        2026, 11, 25, 12, 0, tzinfo=UTC
    )
    assert parse_published_datetime("ayer", reference_now=ref) == datetime(
        2026, 11, 27, 12, 0, tzinfo=UTC
    )
    assert parse_published_datetime("28 de noviembre de 2026") == datetime(
        2026, 11, 28, 0, 0, tzinfo=UTC
    )
    assert parse_published_datetime("5 nov. 2026") == datetime(2026, 11, 5, 0, 0, tzinfo=UTC)
    assert parse_published_datetime("28-11-2026") == datetime(2026, 11, 28, 0, 0, tzinfo=UTC)
    assert parse_published_datetime("fecha desconocida") is None


async def test_tavily_search_provider_request_and_normalization() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Documentación oficial Python",
                        "url": "https://docs.python.org/3/library/asyncio.html?utm_source=test",
                        "content": "asyncio is a library to write concurrent code.",
                        "score": 0.95,
                        "published_date": "2026-10-01",
                    },
                    {
                        "title": "URL rota",
                        "url": "javascript:void(0)",
                        "content": "ignorar",
                    },
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = TavilySearchProvider("tvly-test-key", client=client)
        response = await provider.search(
            SearchQuery(
                query="python asyncio",
                country="es",
                days=30,
                include_domains=["docs.python.org"],
                max_results=5,
            )
        )

    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.tavily.com/search"
    assert captured["auth"] == "Bearer tvly-test-key"
    assert captured["body"] == {
        "query": "python asyncio",
        "search_depth": "advanced",
        "max_results": 5,
        "topic": "general",
        "include_answer": False,
        "include_raw_content": False,
        "include_images": False,
        "include_domains": ["docs.python.org"],
        "days": 30,
        "country": "spain",
    }

    assert response.provider == "tavily"
    assert len(response.results) == 1
    assert len(response.warnings) == 1
    res = response.results[0]
    assert res.canonical_url == "https://docs.python.org/3/library/asyncio.html"
    assert res.source_tier == SourceTier.OFFICIAL
    assert res.published_at == datetime(2026, 10, 1, tzinfo=UTC)


async def test_brave_search_provider_request_and_normalization() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["token"] = request.headers.get("X-Subscription-Token")
        return httpx.Response(
            200,
            json={
                "web": {
                    "results": [
                        {
                            "title": "Vacante Backend Python",
                            "url": "https://boards.greenhouse.io/empresa/jobs/42?utm_medium=web",
                            "description": "Puesto remoto en España.",
                            "extra_snippets": ["Contrato indefinido."],
                            "page_age": "2026-11-22T09:00:00",
                        }
                    ]
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = BraveSearchProvider("brave-test-key", client=client)
        response = await provider.search(
            SearchQuery(
                query="backend python",
                language="es",
                country="es",
                days=7,
                include_domains=["boards.greenhouse.io", "jobs.lever.co"],
                exclude_domains=["indeed.es"],
                max_results=8,
            )
        )

    assert captured["method"] == "GET"
    assert captured["token"] == "brave-test-key"
    url_str = str(captured["url"])
    assert "freshness=pw" in url_str
    assert "search_lang=es" in url_str
    assert "country=ES" in url_str
    assert "site%3Aboards.greenhouse.io" in url_str
    assert "-site%3Aindeed.es" in url_str

    assert response.provider == "brave"
    assert len(response.results) == 1
    res = response.results[0]
    assert res.canonical_url == "https://boards.greenhouse.io/empresa/jobs/42"
    assert res.source_tier == SourceTier.OFFICIAL
    assert "Contrato indefinido." in res.snippet
    assert res.published_at == datetime(2026, 11, 22, 9, 0, tzinfo=UTC)


async def test_search_provider_raises_on_http_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        tavily = TavilySearchProvider("bad-key", client=client)
        with pytest.raises(SearchProviderError) as exc_info:
            await tavily.search(SearchQuery(query="test"))
        assert exc_info.value.status_code == 401
        assert exc_info.value.provider == "tavily"


async def test_factory_switches_providers_and_merges_batch() -> None:
    settings = Settings(
        _env_file=None,
        search_provider="brave",
        tavily_api_key="tvly-key",
        brave_search_api_key="brave-key",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if "api.search.brave.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "web": {
                        "results": [
                            {
                                "title": "Portátil X en Tienda",
                                "url": "https://tienda.example/portatil-x",
                                "description": "Precio 899 EUR",
                            }
                        ]
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Portátil X",
                        "url": "https://tienda.example/portatil-x?utm_source=tavily",
                        "content": "Oferta verificada 899 EUR",
                        "score": 0.99,
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        brave = create_search_provider(settings, client=client)
        assert isinstance(brave, BraveSearchProvider)

        tavily = create_search_provider(settings, provider_name="tavily", client=client)
        assert isinstance(tavily, TavilySearchProvider)

        batch = generate_query_variants("mejor oferta portátil Dell XPS", max_variants=3)
        assert batch.intent == IntentType.OFFERS
        assert len(batch.queries) == 3

        responses, merged = await tavily.search_and_merge(batch.queries)
        assert len(responses) == 3
        assert len(merged) == 1
        assert merged[0].canonical_url == "https://tienda.example/portatil-x"


def test_intent_detection_and_query_variants() -> None:
    assert detect_intent("Busco ofertas de monitor OLED 27 pulgadas") == IntentType.OFFERS
    assert detect_intent("Vacantes de empleo Python remoto en España") == IntentType.JOBS
    assert detect_intent("Comparativa PostgreSQL vs DuckDB") == IntentType.COMPARISON
    assert detect_intent("Web oficial de Playwright Python") == IntentType.LOCATE
    assert detect_intent("Investigación sobre eficiencia energética de centros de datos") == (
        IntentType.RESEARCH
    )

    jobs_batch = generate_query_variants("ingeniero de datos remoto")
    assert jobs_batch.intent == IntentType.JOBS
    assert any(q.include_domains for q in jobs_batch.queries)

    research_batch = generate_query_variants("estudio sobre baterías de estado sólido")
    assert research_batch.intent == IntentType.RESEARCH
    assert any("arxiv.org" in q.include_domains for q in research_batch.queries)

    # Evitar falsos positivos por subcadenas ("ley" en "Valley", "vs" en "devs")
    assert detect_intent("Historia de Silicon Valley") == IntentType.GENERAL
    assert detect_intent("Eventos para devs en Madrid") == IntentType.GENERAL


def test_budget_extraction_and_retail_offer_variants() -> None:
    assert extract_budget_constraint("portátil SolidWorks por 700€ o menos") == (700.0, "EUR")
    assert extract_budget_constraint("portátil ingeniería mecánica 700 euros") == (700.0, "EUR")
    assert extract_budget_constraint("laptop under $850") == (850.0, "USD")
    assert extract_budget_constraint("monitor OLED sin límite") == (None, None)

    assert is_retail_store("https://www.pccomponentes.com/portatil-x")
    assert is_social_or_editorial("https://www.instagram.com/p/abc")
    assert is_social_or_editorial("https://www.mundodeportivo.com/algo")
    assert is_listing_or_search_url(
        "https://www.asus.com/es/laptops/for-gaming/all-series/filter?Spec=34"
    )
    assert not is_listing_or_search_url("https://www.amazon.es/dp/B0EXAMPLE1")
    assert classify_source_tier("https://www.pccomponentes.com/x", IntentType.OFFERS) == (
        SourceTier.OFFICIAL
    )
    assert classify_source_tier("https://www.instagram.com/p/x", IntentType.OFFERS) == (
        SourceTier.SECONDARY
    )

    laptop_offers = generate_query_variants(
        "Quiero buscar una buena oferta en este black friday de un ordenador portátil "
        "para SolidWorks e IA por 700€ o menos",
        country="es",
    )
    assert laptop_offers.intent == IntentType.OFFERS
    assert any("amazon.es" in q.include_domains for q in laptop_offers.queries)
    assert all("instagram.com" in q.exclude_domains for q in laptop_offers.queries)
    assert any(q.days == 30 for q in laptop_offers.queries)

    _, extracted_meta = extract_page_content(
        '<html><body><a href="https://www.amazon.es/Lenovo-LOQ/dp/B0ABC12345/ref=sr_1_1?qid=123">'
        "Ver oferta</a></body></html>",
        base_url="https://www.amazon.es/s?k=portatil",
    )
    assert extracted_meta.links_found == ["https://www.amazon.es/Lenovo-LOQ/dp/B0ABC12345"]
