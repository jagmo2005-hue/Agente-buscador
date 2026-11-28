"""Registro inmutable de URLs realmente abiertas y leídas por el navegador."""

from __future__ import annotations

from collections.abc import Sequence

from agente_buscador.models import FetchedPage, IntentType, SearchResult, SourceTier
from agente_buscador.utils.urls import canonicalize_url, is_valid_http_url

_TIER_RANK_BY_INTENT: dict[IntentType, dict[SourceTier, int]] = {
    IntentType.RESEARCH: {
        SourceTier.PRIMARY: 0,
        SourceTier.OFFICIAL: 1,
        SourceTier.UNKNOWN: 2,
        SourceTier.SECONDARY: 3,
        SourceTier.AGGREGATOR: 4,
    },
    IntentType.LOCATE: {
        SourceTier.OFFICIAL: 0,
        SourceTier.PRIMARY: 1,
        SourceTier.UNKNOWN: 2,
        SourceTier.SECONDARY: 3,
        SourceTier.AGGREGATOR: 4,
    },
    IntentType.JOBS: {
        SourceTier.OFFICIAL: 0,
        SourceTier.PRIMARY: 1,
        SourceTier.UNKNOWN: 2,
        SourceTier.AGGREGATOR: 3,
        SourceTier.SECONDARY: 4,
    },
    IntentType.OFFERS: {
        SourceTier.OFFICIAL: 0,
        SourceTier.PRIMARY: 1,
        SourceTier.UNKNOWN: 2,
        SourceTier.SECONDARY: 3,
        SourceTier.AGGREGATOR: 4,
    },
}


class EvidenceLedger:
    """Almacén estricto de páginas abiertas y leídas realmente en esta sesión."""

    def __init__(self) -> None:
        self._pages_by_canonical: dict[str, FetchedPage] = {}
        self._alias_to_canonical: dict[str, str] = {}

    def record_page(self, page: FetchedPage) -> None:
        """Registra una página tras haber sido abierta por Playwright."""
        final_key = (
            canonicalize_url(page.final_url)
            if is_valid_http_url(page.final_url)
            else page.final_url
        )
        existing = self._pages_by_canonical.get(final_key)
        if existing is None or (page.is_readable and not existing.is_readable):
            self._pages_by_canonical[final_key] = page

        self._alias_to_canonical[final_key] = final_key
        if is_valid_http_url(page.requested_url):
            req_key = canonicalize_url(page.requested_url)
            self._alias_to_canonical.setdefault(req_key, final_key)
        if page.metadata.canonical_url and is_valid_http_url(page.metadata.canonical_url):
            # Si la página definió rel=canonical y se abrió con éxito la página actual,
            # mantenemos siempre final_url como enlace real abierto.
            self._alias_to_canonical.setdefault(final_key, final_key)

    def record_pages(self, pages: Sequence[FetchedPage]) -> None:
        """Registra múltiples páginas leídas."""
        for page in pages:
            self.record_page(page)

    def has_attempted(self, url: str) -> bool:
        """Indica si ya se intentó abrir la URL (con éxito o con error)."""
        if not is_valid_http_url(url):
            return False
        key = canonicalize_url(url)
        return key in self._alias_to_canonical or key in self._pages_by_canonical

    def get_page(self, url: str) -> FetchedPage | None:
        """Recupera el FetchedPage correspondiente a una URL visitada."""
        if not is_valid_http_url(url):
            return None
        key = canonicalize_url(url)
        canonical_key = self._alias_to_canonical.get(key, key)
        return self._pages_by_canonical.get(canonical_key)

    def resolve_verified_url(self, url: str) -> str | None:
        """Devuelve la URL real leída si fue abierta con éxito, o None si no es verificable."""
        page = self.get_page(url)
        if page is None or not page.is_readable:
            return None
        return page.final_url

    def is_verified_url(self, url: str) -> bool:
        """Devuelve True solo si la URL fue abierta, leída y tuvo contenido útil."""
        return self.resolve_verified_url(url) is not None

    def get_verified_pages(self, intent: IntentType = IntentType.GENERAL) -> list[FetchedPage]:
        """Devuelve todas las páginas legibles ordenadas por fiabilidad, frescura y detalle."""
        rank_map = _TIER_RANK_BY_INTENT.get(
            intent,
            {
                SourceTier.PRIMARY: 0,
                SourceTier.OFFICIAL: 1,
                SourceTier.UNKNOWN: 2,
                SourceTier.SECONDARY: 3,
                SourceTier.AGGREGATOR: 4,
            },
        )
        readable = [page for page in self._pages_by_canonical.values() if page.is_readable]
        readable.sort(
            key=lambda p: (
                rank_map.get(p.source_tier, 99),
                -(p.metadata.published_at.timestamp() if p.metadata.published_at else 0.0),
                -p.text_length,
            )
        )
        return readable

    def get_failed_or_blocked(self) -> list[FetchedPage]:
        """Devuelve todas las páginas intentadas que fallaron o fueron bloqueadas."""
        return [page for page in self._pages_by_canonical.values() if not page.is_readable]

    def get_unvisited_candidates(self, results: Sequence[SearchResult]) -> list[SearchResult]:
        """Devuelve resultados de búsqueda que aún no han sido abiertos por el navegador."""
        return [item for item in results if not self.has_attempted(item.url)]
