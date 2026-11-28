"""Interfaz base de proveedores de búsqueda y utilidades comunes."""

from __future__ import annotations

import asyncio
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from types import TracebackType

import httpx

from agente_buscador.models import SearchQuery, SearchResponse, SearchResult
from agente_buscador.utils.urls import deduplicate_search_results

_RELATIVE_TIME_RE = re.compile(
    r"^(?:hace\s+)?(\d+)\s+"
    r"(second|seconds|segundo|segundos|minute|minutes|minuto|minutos|"
    r"hour|hours|hora|horas|day|days|día|días|dia|dias|"
    r"week|weeks|semana|semanas|month|months|mes|meses|year|years|año|años|ano|anos)"
    r"(?:\s+ago)?$",
    re.IGNORECASE,
)


_SPANISH_MONTHS: dict[str, int] = {
    "enero": 1,
    "ene": 1,
    "febrero": 2,
    "feb": 2,
    "marzo": 3,
    "mar": 3,
    "abril": 4,
    "abr": 4,
    "mayo": 5,
    "may": 5,
    "junio": 6,
    "jun": 6,
    "julio": 7,
    "jul": 7,
    "agosto": 8,
    "ago": 8,
    "septiembre": 9,
    "setiembre": 9,
    "sep": 9,
    "sept": 9,
    "octubre": 10,
    "oct": 10,
    "noviembre": 11,
    "nov": 11,
    "diciembre": 12,
    "dic": 12,
}

_SPANISH_DATE_RE = re.compile(
    r"^(\d{1,2})\s+(?:de\s+)?([a-záéíóú]+)\.?\s+(?:de\s+|del\s+)?(\d{4})$",
    re.IGNORECASE,
)


def parse_published_datetime(
    raw: str | None,
    *,
    reference_now: datetime | None = None,
) -> datetime | None:
    """Convierte fechas ISO, RFC-2822, españolas o relativas habituales a datetime UTC."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None

    now = reference_now or datetime.now(UTC)

    # 1. ISO 8601 (ej. 2026-10-25, 2026-10-25T14:20:00Z)
    iso_candidate = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(iso_candidate)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except ValueError:
        pass

    # 2. RFC-2822 (ej. Wed, 02 Oct 2026 13:00:00 GMT)
    try:
        parsed = parsedate_to_datetime(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)
    except (TypeError, ValueError):
        pass

    # 3. Formatos de fecha frecuentes (EN / ES numéricos)
    for fmt in (
        "%B %d, %Y",
        "%b %d, %Y",
        "%B %d %Y",
        "%b %d %Y",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
    ):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=UTC)
        except ValueError:
            continue

    # 4. Fechas textuales en español (ej. "28 de noviembre de 2026" o "28 nov. 2026")
    es_match = _SPANISH_DATE_RE.match(text)
    if es_match:
        day_val = int(es_match.group(1))
        month_val = _SPANISH_MONTHS.get(es_match.group(2).lower())
        year_val = int(es_match.group(3))
        if month_val is not None:
            try:
                return datetime(year_val, month_val, day_val, tzinfo=UTC)
            except ValueError:
                pass

    # 4. Expresiones relativas
    lowered = text.lower()
    if lowered in {"today", "hoy"}:
        return now
    if lowered in {"yesterday", "ayer"}:
        return now - timedelta(days=1)

    match = _RELATIVE_TIME_RE.match(lowered)
    if match:
        amount = int(match.group(1))
        unit = match.group(2)
        if unit.startswith(("second", "segundo")):
            return now - timedelta(seconds=amount)
        if unit.startswith(("minute", "minuto")):
            return now - timedelta(minutes=amount)
        if unit.startswith(("hour", "hora")):
            return now - timedelta(hours=amount)
        if unit.startswith(("day", "día", "dia")):
            return now - timedelta(days=amount)
        if unit.startswith(("week", "semana")):
            return now - timedelta(weeks=amount)
        if unit.startswith(("month", "mes")):
            return now - timedelta(days=30 * amount)
        if unit.startswith(("year", "año", "ano")):
            return now - timedelta(days=365 * amount)

    return None


class SearchProvider(ABC):
    """Contrato común para todos los proveedores de búsqueda web."""

    provider_name: str

    def __init__(
        self,
        *,
        timeout_seconds: float = 20.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
        )

    async def __aenter__(self) -> SearchProvider:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Cierra el cliente HTTP si fue creado por el proveedor."""
        if self._owns_client:
            await self._client.aclose()

    @abstractmethod
    async def search(self, query: SearchQuery) -> SearchResponse:
        """Ejecuta una consulta individual y devuelve resultados normalizados."""

    async def search_many(
        self,
        queries: Sequence[SearchQuery],
        *,
        max_concurrency: int = 4,
    ) -> list[SearchResponse]:
        """Ejecuta múltiples consultas en paralelo con concurrencia acotada."""
        if not queries:
            return []

        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _run_one(item: SearchQuery) -> SearchResponse:
            async with semaphore:
                return await self.search(item)

        return list(await asyncio.gather(*(_run_one(item) for item in queries)))

    async def search_and_merge(
        self,
        queries: Sequence[SearchQuery],
        *,
        max_concurrency: int = 4,
    ) -> tuple[list[SearchResponse], list[SearchResult]]:
        """Ejecuta un lote de consultas y devuelve respuestas más resultados deduplicados."""
        responses = await self.search_many(queries, max_concurrency=max_concurrency)
        all_results = [result for response in responses for result in response.results]
        return responses, deduplicate_search_results(all_results)
