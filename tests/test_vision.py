"""Tests de la Fase 3: módulo multimodal de visión con capturas reales de Playwright."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from agente_buscador.browser.navigator import WebNavigator
from agente_buscador.config import Settings
from agente_buscador.models import (
    ConfigurationError,
    FetchedPage,
    IntentType,
    PageStatus,
    VisionAnalysisError,
)
from agente_buscador.vision.base import load_image_as_base64, parse_vision_json
from agente_buscador.vision.providers import (
    AnthropicVisionAnalyzer,
    GeminiVisionAnalyzer,
    OpenAIVisionAnalyzer,
    create_optional_vision_analyzer,
    create_vision_analyzer,
)

# PNG válido 1x1 píxel para tests unitarios rápidos
TINY_PNG = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc`\x00\x00"
    b"\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82"
)

CANVAS_PRICE_HTML = """<!doctype html>
<html lang="es">
<head><meta charset="utf-8"><title>Oferta Visual</title></head>
<body>
  <canvas id="price-canvas" width="320" height="80"></canvas>
  <script>
    const ctx = document.getElementById("price-canvas").getContext("2d");
    ctx.fillStyle = "#111";
    ctx.font = "28px sans-serif";
    ctx.fillText("OFERTA: 449 EUR", 20, 50);
  </script>
</body>
</html>
"""


class _CanvasTestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        body = CANVAS_PRICE_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def canvas_server_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CanvasTestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_load_image_and_parse_vision_json(tmp_path: Path) -> None:
    png_file = tmp_path / "sample.png"
    png_file.write_bytes(TINY_PNG)
    mime_type, encoded = load_image_as_base64(png_file)
    assert mime_type == "image/png"
    assert len(encoded) > 10

    missing_file = tmp_path / "missing.png"
    with pytest.raises(VisionAnalysisError, match="No existe"):
        load_image_as_base64(missing_file)

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hola", encoding="utf-8")
    with pytest.raises(VisionAnalysisError, match="no soportado"):
        load_image_as_base64(bad_file)

    fenced = '```json\n{"summary": "Precio visible 199 EUR", "confidence": "high"}\n```'
    finding = parse_vision_json(fenced)
    assert finding.summary == "Precio visible 199 EUR"
    assert finding.confidence == "high"

    plain = parse_vision_json("Texto sin formato JSON")
    assert plain.confidence == "low"
    assert plain.limitations


async def test_gemini_vision_analyzer_request_and_url_anchoring(tmp_path: Path) -> None:
    img_path = tmp_path / "offer.png"
    img_path.write_bytes(TINY_PNG)
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["key"] = request.headers.get("x-goog-api-key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "pensamiento interno", "thought": True},
                                {
                                    "text": json.dumps(
                                        {
                                            "summary": "Oferta visible de 449 EUR.",
                                            "extracted_facts": ["Precio 449 EUR en el banner"],
                                            "detected_offers": [
                                                {
                                                    "product_name": "Monitor 27",
                                                    "price": "449",
                                                    "currency": "EUR",
                                                    "store": "Tienda Visual",
                                                    "direct_url": "https://inventado.example/fake",
                                                }
                                            ],
                                            "detected_dates": ["28/11/2026"],
                                            "visible_text_snippets": ["OFERTA: 449 EUR"],
                                            "confidence": "high",
                                            "limitations": [],
                                        }
                                    )
                                },
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        analyzer = GeminiVisionAnalyzer("gem-key", client=client)
        result = await analyzer.analyze_image(
            img_path,
            source_url="https://tienda.example/producto",
            question="¿Cuál es el precio?",
            intent=IntentType.OFFERS,
        )

    assert (
        captured["url"]
        == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent"
    )
    assert captured["key"] == "gem-key"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["generationConfig"]["responseMimeType"] == "application/json"

    assert result.provider == "gemini"
    assert result.model == "gemini-2.5-pro"
    assert result.source_url == "https://tienda.example/producto"
    assert result.finding.confidence == "high"
    # La URL del hallazgo visual siempre queda anclada a la URL real visitada
    assert result.finding.detected_offers[0].direct_url == "https://tienda.example/producto"


async def test_openai_and_anthropic_vision_adapters_and_errors(tmp_path: Path) -> None:
    img_path = tmp_path / "shot.png"
    img_path.write_bytes(TINY_PNG)

    def openai_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("Authorization") == "Bearer oa-key"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps({"summary": "OK OpenAI", "confidence": "high"})
                        }
                    }
                ]
            },
        )

    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-api-key") == "ant-key"
        assert request.headers.get("anthropic-version") == "2023-06-01"
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"summary": "OK Anthropic", "confidence": "medium"}),
                    }
                ]
            },
        )

    def error_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="Rate limit")

    async with httpx.AsyncClient(transport=httpx.MockTransport(openai_handler)) as client:
        oa = OpenAIVisionAnalyzer("oa-key", client=client)
        res_oa = await oa.analyze_image(img_path, source_url="https://a.example", question="ver")
        assert res_oa.finding.summary == "OK OpenAI"

    async with httpx.AsyncClient(transport=httpx.MockTransport(anthropic_handler)) as client:
        ant = AnthropicVisionAnalyzer("ant-key", client=client)
        res_ant = await ant.analyze_image(img_path, source_url="https://a.example", question="ver")
        assert res_ant.finding.summary == "OK Anthropic"

    async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as client:
        gem = GeminiVisionAnalyzer("gem-key", client=client)
        with pytest.raises(VisionAnalysisError) as exc_info:
            await gem.analyze_image(img_path, source_url="https://a.example", question="ver")
        assert exc_info.value.status_code == 429


def test_vision_factory_defaults_to_gemini_pro() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="gem-key",
        openai_api_key="oa-key",
        anthropic_api_key="ant-key",
    )
    default_analyzer = create_vision_analyzer(settings)
    assert isinstance(default_analyzer, GeminiVisionAnalyzer)
    assert default_analyzer.model_name == "gemini-2.5-pro"

    assert isinstance(
        create_vision_analyzer(settings, provider_name="openai", model_name="gpt-4o"),
        OpenAIVisionAnalyzer,
    )
    assert isinstance(
        create_vision_analyzer(settings, provider_name="anthropic", model_name="claude-sonnet-4-5"),
        AnthropicVisionAnalyzer,
    )

    no_key_settings = Settings(_env_file=None)
    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY"):
        create_vision_analyzer(no_key_settings)
    assert create_optional_vision_analyzer(no_key_settings) is None


async def test_playwright_screenshot_analyzed_by_vision_pipeline(
    canvas_server_url: str,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key="gem-key",
        browser_timeout_ms=10_000,
        browser_wait_after_load_ms=100,
        browser_scroll_steps=1,
        browser_scroll_delay_ms=50,
        screenshots_dir=str(tmp_path / "screens"),
    )

    async with WebNavigator(settings) as navigator:
        fetched = await navigator.open_page(f"{canvas_server_url}/canvas-offer")

    assert fetched.screenshot_path is not None
    assert fetched.needs_visual_analysis is True

    blocked_page = FetchedPage(
        requested_url="https://blocked.example",
        final_url="https://blocked.example",
        canonical_url="https://blocked.example",
        domain="blocked.example",
        status=PageStatus.BLOCKED,
        screenshot_path=fetched.screenshot_path,
        blocked_reason="CAPTCHA",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "text": json.dumps(
                                        {
                                            "summary": "Captura muestra OFERTA: 449 EUR en canvas.",
                                            "extracted_facts": ["OFERTA: 449 EUR"],
                                            "detected_offers": [
                                                {
                                                    "price": "449",
                                                    "currency": "EUR",
                                                }
                                            ],
                                            "confidence": "high",
                                        }
                                    )
                                }
                            ]
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        analyzer = create_vision_analyzer(settings, client=client)
        analyzed_pages = await analyzer.analyze_pages(
            [fetched, blocked_page],
            question="¿Qué precio aparece en la página?",
            intent=IntentType.OFFERS,
        )

    analyzed_ok, analyzed_blocked = analyzed_pages
    assert analyzed_ok.visual_analysis is not None
    assert analyzed_ok.visual_analysis.finding.detected_offers[0].price == "449"
    assert analyzed_ok.visual_analysis.source_url == fetched.final_url
    # Las páginas bloqueadas no se analizan para extraer contenido
    assert analyzed_blocked.visual_analysis is None
