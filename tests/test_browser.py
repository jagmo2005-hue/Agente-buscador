"""Tests de integración reales de la Fase 2: Playwright, cookies, scroll, JSON-LD y capturas."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from agente_buscador.browser.extractor import extract_page_content
from agente_buscador.browser.navigator import WebNavigator
from agente_buscador.config import Settings
from agente_buscador.models import PageStatus

DYNAMIC_OFFER_HTML = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Monitor OLED 27 - Tienda Oficial</title>
  <meta name="description" content="Oferta verificada de monitor OLED">
  <meta property="og:site_name" content="Tienda Oficial Tech">
  <meta property="article:published_time" content="2026-11-25T10:00:00Z">
  <link rel="canonical" href="/producto/monitor-oled-27">
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "Product",
    "name": "Monitor OLED 27 Pro",
    "offers": {
      "@type": "Offer",
      "price": "599.00",
      "priceCurrency": "EUR",
      "availability": "https://schema.org/InStock",
      "url": "/producto/monitor-oled-27",
      "seller": {"@type": "Organization", "name": "Tienda Oficial Tech"}
    }
  }
  </script>
  <style>
    body { margin: 0; font-family: sans-serif; }
    #cookie-banner {
      position: fixed; bottom: 0; left: 0; right: 0;
      background: #222; color: #fff; padding: 16px;
    }
    .spacer { height: 1800px; }
  </style>
</head>
<body>
  <div id="cookie-banner">
    <p>Usamos cookies para mejorar tu experiencia.</p>
    <button
      id="onetrust-accept-btn-handler"
      onclick="document.getElementById('cookie-banner').remove()"
    >
      Aceptar todas las cookies
    </button>
  </div>
  <main>
    <h1>Monitor OLED 27 Pro</h1>
    <div id="dynamic-price">Cargando precio...</div>
    <div class="spacer"></div>
    <div id="lazy-specs"></div>
  </main>
  <script>
    setTimeout(() => {
      document.getElementById("dynamic-price").textContent = "Precio actual confirmado: 599,00 EUR";
    }, 120);
    window.addEventListener("scroll", () => {
      if (window.scrollY > 300) {
        const el = document.getElementById("lazy-specs");
        el.textContent = "Especificación cargada tras scroll: 240Hz HDR";
      }
    });
  </script>
</body>
</html>
"""

JOB_HTML = """<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>Senior Python Engineer - Acme Cloud</title>
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "JobPosting",
    "title": "Senior Python Engineer",
    "datePosted": "2026-11-24",
    "jobLocationType": "TELECOMMUTE",
    "hiringOrganization": {"@type": "Organization", "name": "Acme Cloud"},
    "jobLocation": {
      "@type": "Place",
      "address": {
        "@type": "PostalAddress",
        "addressLocality": "Madrid",
        "addressCountry": "ES"
      }
    },
    "baseSalary": {
      "@type": "MonetaryAmount",
      "currency": "EUR",
      "value": {
        "@type": "QuantitativeValue",
        "minValue": 60000,
        "maxValue": 75000,
        "unitText": "YEAR"
      }
    },
    "url": "/careers/senior-python-engineer"
  }
  </script>
</head>
<body>
  <main>
    <h1>Senior Python Engineer</h1>
    <p>Trabajo 100% remoto en España con stack Python, Playwright y Gemini.</p>
  </main>
</body>
</html>
"""

CAPTCHA_HTML = """<!doctype html>
<html lang="en">
<head><title>Just a moment...</title></head>
<body>
  <div class="cf-turnstile">Checking your browser before accessing the site.</div>
</body>
</html>
"""


class _LocalTestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        routes: dict[str, tuple[int, str]] = {
            "/offer": (200, DYNAMIC_OFFER_HTML),
            "/job": (200, JOB_HTML),
            "/captcha": (200, CAPTCHA_HTML),
            "/forbidden": (403, "<html><body>Forbidden</body></html>"),
            "/missing": (404, "<html><body>Not Found</body></html>"),
        }
        status, body = routes.get(self.path, (404, "<html><body>Not Found</body></html>"))
        encoded = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


@pytest.fixture()
def local_server_url() -> Iterator[str]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _LocalTestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_extract_page_content_parses_json_ld_offer_and_job() -> None:
    offer_text, offer_meta = extract_page_content(
        DYNAMIC_OFFER_HTML,
        base_url="https://tienda.example/offer",
        visible_text_fallback="Monitor OLED 27 Pro\nPrecio actual confirmado: 599,00 EUR",
    )
    assert "599,00 EUR" in offer_text
    assert offer_meta.canonical_url == "https://tienda.example/producto/monitor-oled-27"
    assert offer_meta.published_at == datetime(2026, 11, 25, 10, 0, tzinfo=UTC)
    assert len(offer_meta.offers) == 1
    assert offer_meta.offers[0].price == "599.00"
    assert offer_meta.offers[0].currency == "EUR"
    assert offer_meta.offers[0].store == "Tienda Oficial Tech"
    assert offer_meta.offers[0].availability == "InStock"

    _, job_meta = extract_page_content(JOB_HTML, base_url="https://acme.example/job")
    assert len(job_meta.jobs) == 1
    job = job_meta.jobs[0]
    assert job.title == "Senior Python Engineer"
    assert job.company == "Acme Cloud"
    assert job.location == "Madrid, ES"
    assert job.modality == "remote"
    assert job.salary == "60000-75000 EUR YEAR"
    assert job.original_url == "https://acme.example/careers/senior-python-engineer"
    assert job.published_at == datetime(2026, 11, 24, 0, 0, tzinfo=UTC)


async def test_playwright_navigator_opens_dynamic_page_cookies_scroll_and_screenshot(
    local_server_url: str,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        browser_timeout_ms=10_000,
        browser_wait_after_load_ms=250,
        browser_scroll_steps=3,
        browser_scroll_delay_ms=100,
        screenshots_dir=str(tmp_path / "screens"),
    )

    async with WebNavigator(settings) as navigator:
        page = await navigator.open_page(f"{local_server_url}/offer")

    assert page.status == PageStatus.OK
    assert page.is_readable
    assert page.http_status == 200
    assert page.cookies_accepted is True
    assert page.scroll_steps_performed >= 1
    assert "Precio actual confirmado: 599,00 EUR" in page.text
    assert "Especificación cargada tras scroll: 240Hz HDR" in page.text
    assert len(page.metadata.offers) == 1
    assert page.metadata.offers[0].price == "599.00"

    assert page.screenshot_path is not None
    screenshot_file = Path(page.screenshot_path)
    assert screenshot_file.exists()
    assert screenshot_file.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


async def test_playwright_navigator_handles_blocks_errors_and_open_many(
    local_server_url: str,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        browser_timeout_ms=10_000,
        browser_wait_after_load_ms=50,
        browser_scroll_steps=1,
        browser_scroll_delay_ms=50,
        browser_capture_screenshots=False,
        screenshots_dir=str(tmp_path / "screens"),
    )

    async with WebNavigator(settings) as navigator:
        pages = await navigator.open_many(
            [
                f"{local_server_url}/job",
                f"{local_server_url}/captcha",
                f"{local_server_url}/forbidden",
                f"{local_server_url}/missing",
                "ftp://invalid.example/test",
            ],
            max_concurrency=2,
        )

    assert len(pages) == 5

    job_page, captcha_page, forbidden_page, missing_page, invalid_page = pages

    assert job_page.status == PageStatus.OK
    assert job_page.metadata.jobs[0].company == "Acme Cloud"

    assert captcha_page.status == PageStatus.BLOCKED
    assert not captcha_page.is_readable
    assert captcha_page.blocked_reason is not None

    assert forbidden_page.status == PageStatus.BLOCKED
    assert forbidden_page.http_status == 403
    assert forbidden_page.blocked_reason is not None

    assert missing_page.status == PageStatus.HTTP_ERROR
    assert missing_page.http_status == 404

    assert invalid_page.status == PageStatus.NAVIGATION_ERROR
    assert invalid_page.error is not None
