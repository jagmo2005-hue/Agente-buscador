"""Tests de integración end-to-end del agente iterativo completo y del CLI."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from agente_buscador.agent.llm import GeminiLLMClient
from agente_buscador.agent.orchestrator import SearchAgent
from agente_buscador.browser.navigator import WebNavigator
from agente_buscador.cli import app
from agente_buscador.config import Settings
from agente_buscador.models import IntentType
from agente_buscador.search.tavily import TavilySearchProvider
from agente_buscador.verification.checker import validate_report_links
from agente_buscador.verification.formatter import format_report_markdown
from agente_buscador.verification.ledger import EvidenceLedger


class _E2EResources:
    base_url: str = ""


def _make_handler(resources: _E2EResources) -> type[BaseHTTPRequestHandler]:
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            base = resources.base_url
            if self.path == "/agregador-ofertas":
                html = f"""<!doctype html>
                <html lang="es">
                <head><title>Agregador de Chollos</title></head>
                <body>
                  <main>
                    <h1>Resumen de chollos</h1>
                    <p>Listado recopilatorio sin precio final garantizado.</p>
                    <a href="{base}/tienda-directa">Ir a la tienda oficial</a>
                  </main>
                </body>
                </html>"""
                status = 200
            elif self.path == "/tienda-directa":
                html = f"""<!doctype html>
                <html lang="es">
                <head>
                  <title>Auriculares Pro ANC - Tienda Oficial</title>
                  <meta property="og:site_name" content="AudioStore Oficial">
                  <meta property="article:published_time" content="2026-11-27T09:00:00Z">
                  <script type="application/ld+json">
                  {{
                    "@context": "https://schema.org",
                    "@type": "Product",
                    "name": "Auriculares Pro ANC",
                    "offers": {{
                      "@type": "Offer",
                      "price": "179.00",
                      "priceCurrency": "EUR",
                      "availability": "https://schema.org/InStock",
                      "url": "{base}/tienda-directa",
                      "seller": {{"@type": "Organization", "name": "AudioStore Oficial"}}
                    }}
                  }}
                  </script>
                </head>
                <body>
                  <main>
                    <h1>Auriculares Pro ANC</h1>
                    <p>Oferta vigente en AudioStore Oficial por 179.00 EUR con envío inmediato.</p>
                  </main>
                </body>
                </html>"""
                status = 200
            elif self.path == "/bloqueado":
                html = "<html><body>Access denied</body></html>"
                status = 403
            elif self.path == "/paper-primario":
                html = """<!doctype html>
                <html lang="es">
                <head>
                  <title>Informe Técnico Oficial 2026</title>
                  <meta property="article:published_time" content="2026-11-10T00:00:00Z">
                </head>
                <body>
                  <main>
                    <h1>Informe Técnico Oficial sobre Memoria HBM</h1>
                    <p>El estudio primario de referencia mide un ancho de banda de 1.2 TB/s.</p>
                  </main>
                </body>
                </html>"""
                status = 200
            else:
                html = "<html><body>Not found</body></html>"
                status = 404

            encoded = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return _Handler


@pytest.fixture()
def e2e_server() -> Iterator[str]:
    resources = _E2EResources()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(resources))
    base = f"http://127.0.0.1:{server.server_address[1]}"
    resources.base_url = base
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield base
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


async def test_iterative_search_agent_with_gemini_llm_and_real_playwright(
    e2e_server: str,
    tmp_path: Path,
) -> None:
    def tavily_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        query_str = str(body.get("query", ""))
        if "AudioStore Oficial" in query_str:
            results = [
                {
                    "title": "Auriculares Pro ANC - Tienda Oficial",
                    "url": f"{e2e_server}/tienda-directa",
                    "content": "Precio oficial 179 EUR.",
                    "score": 0.99,
                    "published_date": "2026-11-27",
                }
            ]
        else:
            results = [
                {
                    "title": "Agregador de Chollos",
                    "url": f"{e2e_server}/agregador-ofertas",
                    "content": "Consulta recopilatorio de auriculares.",
                    "score": 0.9,
                },
                {
                    "title": "Tienda bloqueada",
                    "url": f"{e2e_server}/bloqueado",
                    "content": "Oferta bloqueada.",
                    "score": 0.85,
                },
            ]
        return httpx.Response(200, json={"results": results})

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        prompt_text = payload["contents"][0]["parts"][0]["text"]

        if "Genera hasta 3 variantes complementarias" in prompt_text:
            body = {
                "intent": "offers",
                "queries": [
                    {
                        "query": "Auriculares Pro ANC oferta precio oficial",
                        "language": "es",
                        "rationale": "Buscar oferta oficial",
                    }
                ],
            }
        elif "Evalúa si la pregunta queda cubierta" in prompt_text:
            if f"{e2e_server}/tienda-directa" not in prompt_text:
                body = {
                    "is_covered": False,
                    "gaps": ["Falta precio confirmado en tienda oficial directa."],
                    "follow_up_queries": [
                        {"query": "Auriculares Pro ANC AudioStore Oficial", "language": "es"}
                    ],
                    "contradictions": [],
                }
            else:
                body = {
                    "is_covered": True,
                    "gaps": [],
                    "follow_up_queries": [],
                    "contradictions": [],
                }
        else:
            # Síntesis final: incluimos una URL alucinada a propósito para comprobar que el
            # verificador la rechaza y conserva únicamente URLs realmente leídas.
            body = {
                "brief_summary": (
                    "Los Auriculares Pro ANC cuestan 179.00 EUR en AudioStore Oficial."
                ),
                "summary_claims": [
                    {
                        "statement": "Precio confirmado de 179.00 EUR en AudioStore Oficial.",
                        "source_ids": ["S1", "https://alucinada.example/nunca-abierta"],
                    }
                ],
                "items": [
                    {
                        "source_id": "S1",
                        "summary": "Oferta verificada a 179.00 EUR con stock disponible.",
                        "claims": [
                            {"statement": "Precio 179.00 EUR en stock", "source_ids": ["S1"]}
                        ],
                    }
                ],
                "contradictions": [],
            }

        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": json.dumps(body)}]}}]},
        )

    settings = Settings(
        _env_file=None,
        tavily_api_key="tvly-test",
        gemini_api_key="gem-test",
        max_iterations=2,
        max_pages_per_iteration=2,
        browser_wait_after_load_ms=50,
        browser_scroll_steps=1,
        browser_capture_screenshots=False,
        screenshots_dir=str(tmp_path / "screens"),
    )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(tavily_handler)) as search_client,
        httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler)) as llm_client,
        WebNavigator(settings) as navigator,
    ):
        provider = TavilySearchProvider("tvly-test", client=search_client)
        llm = GeminiLLMClient("gem-test", client=llm_client)
        agent = SearchAgent(
            settings,
            search_provider=provider,
            navigator=navigator,
            llm_client=llm,
            enable_optional_models=False,
        )
        report = await agent.run("Mejor oferta de Auriculares Pro ANC", intent=IntentType.OFFERS)

        assert report.iterations_run == 2
        assert report.verification.verified_count >= 1
        assert f"{e2e_server}/tienda-directa" in report.verification.verified_urls
        assert (
            "https://alucinada.example/nunca-abierta" in report.verification.rejected_unvisited_urls
        )
        assert any(
            f"{e2e_server}/bloqueado" in entry
            for entry in report.verification.unverified_or_blocked
        )

        # Auditoría manual independiente frente a un EvidenceLedger equivalente
        check_ledger = EvidenceLedger()
        opened_check = await navigator.open_many(
            [f"{e2e_server}/tienda-directa", f"{e2e_server}/agregador-ofertas"]
        )
        check_ledger.record_pages(opened_check)
        assert validate_report_links(report, check_ledger) == []

    markdown = format_report_markdown(report)
    assert "## Resumen breve" in markdown
    assert "## Resultados verificados" in markdown
    assert "## Nota de verificación" in markdown
    assert "179.00 EUR" in markdown
    assert f"{e2e_server}/tienda-directa" in markdown


async def test_iterative_search_agent_fallback_without_llm_keys(
    e2e_server: str,
    tmp_path: Path,
) -> None:
    def tavily_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Informe Técnico Oficial 2026",
                        "url": f"{e2e_server}/paper-primario",
                        "content": "Ancho de banda 1.2 TB/s.",
                        "score": 0.95,
                        "published_date": "2026-11-10",
                    }
                ]
            },
        )

    settings = Settings(
        _env_file=None,
        tavily_api_key="tvly-test",
        max_iterations=1,
        max_pages_per_iteration=3,
        browser_wait_after_load_ms=50,
        browser_scroll_steps=1,
        browser_capture_screenshots=False,
        screenshots_dir=str(tmp_path / "screens"),
    )

    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(tavily_handler)) as search_client,
        WebNavigator(settings) as navigator,
    ):
        provider = TavilySearchProvider("tvly-test", client=search_client)
        agent = SearchAgent(
            settings,
            search_provider=provider,
            navigator=navigator,
            enable_optional_models=False,
        )
        report = await agent.run("Estudio técnico sobre memoria HBM")

    assert report.intent == IntentType.RESEARCH
    assert len(report.results) == 1
    assert report.results[0].url == f"{e2e_server}/paper-primario"
    assert "1.2 TB/s" in report.results[0].summary


def test_cli_config_and_missing_key_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.delenv("BRAVE_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    runner = CliRunner()

    config_res = runner.invoke(app, ["config"])
    assert config_res.exit_code == 0
    assert "gemini" in config_res.output.lower()
    assert "tavily" in config_res.output.lower()

    search_res = runner.invoke(app, ["buscar", "prueba sin clave"])
    assert search_res.exit_code == 1
    assert "TAVILY_API_KEY" in search_res.output or "TAVILY_API_KEY" in (search_res.stderr or "")
