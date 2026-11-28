"""Navegador web basado en Playwright para abrir y leer páginas reales."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

from playwright.async_api import (
    Browser,
    BrowserContext,
    Frame,
    Page,
    Playwright,
    async_playwright,
)
from playwright.async_api import (
    Error as PlaywrightError,
)
from playwright.async_api import (
    TimeoutError as PlaywrightTimeoutError,
)

from agente_buscador.browser.extractor import detect_block_or_captcha, extract_page_content
from agente_buscador.config import Settings
from agente_buscador.models import (
    BrowserNavigationError,
    FetchedPage,
    IntentType,
    PageStatus,
)
from agente_buscador.utils.urls import (
    canonicalize_url,
    classify_source_tier,
    extract_domain,
    is_valid_http_url,
)

_COOKIE_SELECTORS = (
    "#onetrust-accept-btn-handler",
    "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
    "[data-testid='uc-accept-all-button']",
    "button[id*='accept'][id*='cookie' i]",
    "button[class*='accept'][class*='cookie' i]",
    "[aria-label*='accept all' i]",
    "[aria-label*='aceptar' i]",
)

_COOKIE_TEXT_PATTERN = re.compile(
    r"^\s*(aceptar\s+todas(\s+las\s+cookies)?|aceptar\s+todo|aceptar\s+cookies|"
    r"aceptar\s+y\s+continuar|aceptar|accept\s+all(\s+cookies)?|accept\s+cookies|"
    r"allow\s+all|i\s+agree|agree\s*&\s*continue|consent)\s*$",
    re.IGNORECASE,
)


def _slugify_url(url: str) -> str:
    domain = extract_domain(url) or "page"
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", domain).strip("_")[:40]
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12]
    return f"{slug}_{digest}"


class WebNavigator:
    """Controlador asíncrono de Playwright para navegación, cookies, scroll y capturas."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        headless: bool | None = None,
        timeout_ms: int | None = None,
        wait_after_load_ms: int | None = None,
        scroll_steps: int | None = None,
        scroll_delay_ms: int | None = None,
        capture_screenshots: bool | None = None,
        screenshots_dir: str | Path | None = None,
    ) -> None:
        cfg = settings or Settings()
        self._headless = cfg.browser_headless if headless is None else headless
        self._timeout_ms = cfg.browser_timeout_ms if timeout_ms is None else timeout_ms
        self._wait_after_load_ms = (
            cfg.browser_wait_after_load_ms if wait_after_load_ms is None else wait_after_load_ms
        )
        self._scroll_steps = cfg.browser_scroll_steps if scroll_steps is None else scroll_steps
        self._scroll_delay_ms = (
            cfg.browser_scroll_delay_ms if scroll_delay_ms is None else scroll_delay_ms
        )
        self._capture_screenshots = (
            cfg.browser_capture_screenshots if capture_screenshots is None else capture_screenshots
        )
        self._screenshots_dir = Path(screenshots_dir or cfg.screenshots_dir)
        self._locale = "es-ES" if cfg.search_language == "es" else "en-US"

        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._start_lock = asyncio.Lock()

    async def __aenter__(self) -> WebNavigator:
        await self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def start(self) -> None:
        """Inicializa Playwright y el navegador Chromium si no están activos."""
        async with self._start_lock:
            if self._browser is not None:
                return
            try:
                self._playwright = await async_playwright().start()
                self._browser = await self._launch_browser(self._playwright)
            except PlaywrightError as exc:
                await self.aclose()
                raise BrowserNavigationError(
                    f"No se pudo iniciar Chromium con Playwright: {exc}"
                ) from exc

    async def _launch_browser(self, playwright: Playwright) -> Browser:
        launch_args = ["--disable-dev-shm-usage"]
        try:
            return await playwright.chromium.launch(headless=self._headless, args=launch_args)
        except PlaywrightError as exc:
            chrome_path = os.environ.get("CHROME_EXECUTABLE") or "/usr/bin/google-chrome"
            if Path(chrome_path).exists():
                return await playwright.chromium.launch(
                    headless=self._headless,
                    executable_path=chrome_path,
                    args=launch_args,
                )
            raise exc

    async def aclose(self) -> None:
        """Cierra el navegador y detiene Playwright limpiamente."""
        if self._browser is not None:
            try:
                await self._browser.close()
            finally:
                self._browser = None
        if self._playwright is not None:
            try:
                await self._playwright.stop()
            finally:
                self._playwright = None

    async def _accept_cookies_in_frame(self, frame: Frame) -> bool:
        for selector in _COOKIE_SELECTORS:
            try:
                locator = frame.locator(selector).first
                if await locator.is_visible(timeout=200):
                    await locator.click(timeout=500)
                    return True
            except PlaywrightError:
                continue

        try:
            button = frame.get_by_role("button", name=_COOKIE_TEXT_PATTERN).first
            if await button.is_visible(timeout=250):
                await button.click(timeout=500)
                return True
        except PlaywrightError:
            pass
        return False

    async def _accept_cookies(self, page: Page) -> bool:
        for frame in page.frames:
            if await self._accept_cookies_in_frame(frame):
                await page.wait_for_timeout(200)
                return True
        return False

    async def _scroll_page(self, page: Page, steps: int, delay_ms: int) -> int:
        if steps <= 0:
            return 0
        performed = 0
        previous_height = 0
        for _ in range(steps):
            try:
                metrics = await page.evaluate(
                    """() => {
                        const beforeY = window.scrollY;
                        const height = document.body ? document.body.scrollHeight : 0;
                        window.scrollBy(0, Math.max(400, Math.floor(window.innerHeight * 0.85)));
                        return { beforeY, afterY: window.scrollY, height };
                    }"""
                )
            except PlaywrightError:
                break

            performed += 1
            if delay_ms > 0:
                await page.wait_for_timeout(delay_ms)

            current_height = int(metrics.get("height", 0))
            if (
                performed > 1
                and metrics.get("afterY") == metrics.get("beforeY")
                and (current_height <= previous_height)
            ):
                break
            previous_height = current_height

        try:
            await page.evaluate("() => window.scrollTo(0, 0)")
        except PlaywrightError:
            pass
        return performed

    async def _capture_screenshot(self, page: Page, url: str) -> str | None:
        self._screenshots_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{_slugify_url(url)}.png"
        target = self._screenshots_dir / filename
        try:
            doc_height = await page.evaluate("() => document.body ? document.body.scrollHeight : 0")
            full_page = isinstance(doc_height, (int, float)) and doc_height <= 4500
            await page.screenshot(path=str(target), full_page=full_page)
            return str(target)
        except PlaywrightError:
            return None

    async def open_page(
        self,
        url: str,
        *,
        intent: IntentType = IntentType.GENERAL,
        capture_screenshot: bool | None = None,
        wait_for_selector: str | None = None,
        scroll_steps: int | None = None,
    ) -> FetchedPage:
        """Abre una URL real en Playwright, espera contenido dinámico y extrae texto/captura."""
        cleaned_url = url.strip()
        if not is_valid_http_url(cleaned_url):
            return FetchedPage(
                requested_url=url,
                final_url=url,
                canonical_url=url,
                domain="",
                status=PageStatus.NAVIGATION_ERROR,
                error=f"URL inválida o protocolo no soportado: {url!r}",
            )

        await self.start()
        assert self._browser is not None

        should_capture = (
            self._capture_screenshots if capture_screenshot is None else capture_screenshot
        )
        effective_scrolls = self._scroll_steps if scroll_steps is None else scroll_steps

        context: BrowserContext | None = None
        page: Page | None = None
        try:
            context = await self._browser.new_context(
                viewport={"width": 1280, "height": 900},
                locale=self._locale,
            )
            page = await context.new_page()
            page.set_default_timeout(self._timeout_ms)

            response = await page.goto(
                cleaned_url,
                wait_until="domcontentloaded",
                timeout=self._timeout_ms,
            )
            http_status = response.status if response is not None else None

            try:
                await page.wait_for_load_state(
                    "networkidle",
                    timeout=min(3_500, max(500, self._timeout_ms // 4)),
                )
            except PlaywrightTimeoutError:
                pass

            if wait_for_selector:
                await page.wait_for_selector(wait_for_selector, timeout=self._timeout_ms)

            if self._wait_after_load_ms > 0:
                await page.wait_for_timeout(self._wait_after_load_ms)

            cookies_accepted = await self._accept_cookies(page)
            scrolls_done = await self._scroll_page(page, effective_scrolls, self._scroll_delay_ms)

            final_url = page.url if is_valid_http_url(page.url) else cleaned_url
            canonical_final = canonicalize_url(final_url)
            domain = extract_domain(canonical_final)

            html = await page.content()
            try:
                visible_text = await page.evaluate(
                    "() => document.body ? document.body.innerText : ''"
                )
            except PlaywrightError:
                visible_text = ""

            extracted_text, metadata = extract_page_content(
                html,
                base_url=final_url,
                visible_text_fallback=visible_text if isinstance(visible_text, str) else "",
            )
            resolved_title = metadata.title or (await page.title()).strip()
            blocked_reason = detect_block_or_captcha(
                http_status=http_status,
                title=resolved_title,
                text=extracted_text,
                html=html,
            )

            screenshot_path: str | None = None
            if should_capture and (http_status is None or http_status < 500):
                screenshot_path = await self._capture_screenshot(page, canonical_final)

            if blocked_reason:
                status = PageStatus.BLOCKED
            elif http_status is not None and http_status >= 400:
                status = PageStatus.HTTP_ERROR
            elif not extracted_text.strip():
                status = PageStatus.EMPTY
            else:
                status = PageStatus.OK

            needs_visual = bool(screenshot_path) and (
                status == PageStatus.EMPTY
                or (status == PageStatus.OK and len(extracted_text.strip()) < 250)
            )

            return FetchedPage(
                requested_url=cleaned_url,
                final_url=final_url,
                canonical_url=metadata.canonical_url or canonical_final,
                domain=domain,
                status=status,
                http_status=http_status,
                title=resolved_title,
                text=extracted_text,
                text_length=len(extracted_text),
                metadata=metadata,
                source_tier=classify_source_tier(canonical_final, intent),
                screenshot_path=screenshot_path,
                cookies_accepted=cookies_accepted,
                scroll_steps_performed=scrolls_done,
                blocked_reason=blocked_reason,
                error=(
                    f"Error HTTP {http_status}"
                    if status == PageStatus.HTTP_ERROR and not blocked_reason
                    else None
                ),
                needs_visual_analysis=needs_visual,
            )

        except PlaywrightTimeoutError as exc:
            canonical_fallback = canonicalize_url(cleaned_url)
            return FetchedPage(
                requested_url=cleaned_url,
                final_url=cleaned_url,
                canonical_url=canonical_fallback,
                domain=extract_domain(canonical_fallback),
                status=PageStatus.TIMEOUT,
                source_tier=classify_source_tier(canonical_fallback, intent),
                error=f"Tiempo de espera agotado al abrir la página: {exc}",
            )
        except PlaywrightError as exc:
            canonical_fallback = canonicalize_url(cleaned_url)
            return FetchedPage(
                requested_url=cleaned_url,
                final_url=cleaned_url,
                canonical_url=canonical_fallback,
                domain=extract_domain(canonical_fallback),
                status=PageStatus.NAVIGATION_ERROR,
                source_tier=classify_source_tier(canonical_fallback, intent),
                error=f"Error al navegar hacia la página: {exc}",
            )
        finally:
            if page is not None:
                try:
                    await page.close()
                except PlaywrightError:
                    pass
            if context is not None:
                try:
                    await context.close()
                except PlaywrightError:
                    pass

    async def open_many(
        self,
        urls: Sequence[str],
        *,
        intent: IntentType = IntentType.GENERAL,
        max_concurrency: int = 3,
        capture_screenshot: bool | None = None,
        scroll_steps: int | None = None,
    ) -> list[FetchedPage]:
        """Abre y lee varias URLs en paralelo con concurrencia limitada."""
        if not urls:
            return []

        await self.start()
        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _visit(target_url: str) -> FetchedPage:
            async with semaphore:
                return await self.open_page(
                    target_url,
                    intent=intent,
                    capture_screenshot=capture_screenshot,
                    scroll_steps=scroll_steps,
                )

        return list(await asyncio.gather(*(_visit(item) for item in urls)))
