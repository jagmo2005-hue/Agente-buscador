"""Módulo de navegación web real con Playwright y extracción estructurada."""

from agente_buscador.browser.extractor import detect_block_or_captcha, extract_page_content
from agente_buscador.browser.navigator import WebNavigator

__all__ = [
    "WebNavigator",
    "detect_block_or_captcha",
    "extract_page_content",
]
