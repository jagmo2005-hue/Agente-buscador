"""Modelos de dominio y excepciones base del agente buscador."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class AgenteBuscadorError(Exception):
    """Excepción base del paquete agente_buscador."""


class ConfigurationError(AgenteBuscadorError):
    """Error de configuración o credenciales faltantes."""


class SearchProviderError(AgenteBuscadorError):
    """Error al consultar una API de búsqueda web."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


class IntentType(StrEnum):
    """Categoría de búsqueda solicitada o detectada."""

    AUTO = "auto"
    OFFERS = "offers"
    JOBS = "jobs"
    RESEARCH = "research"
    COMPARISON = "comparison"
    LOCATE = "locate"
    GENERAL = "general"


class SourceTier(StrEnum):
    """Clasificación heurística de fiabilidad/origen de la fuente."""

    PRIMARY = "primary"
    OFFICIAL = "official"
    SECONDARY = "secondary"
    AGGREGATOR = "aggregator"
    UNKNOWN = "unknown"


class SearchQuery(BaseModel):
    """Consulta estructurada enviada a un proveedor de búsqueda."""

    query: str
    language: str | None = None
    country: str | None = None
    include_domains: list[str] = Field(default_factory=list)
    exclude_domains: list[str] = Field(default_factory=list)
    days: int | None = Field(default=None, ge=1)
    max_results: int = Field(default=10, ge=1, le=20)
    topic: Literal["general", "news", "finance"] = "general"
    rationale: str | None = None

    @field_validator("query")
    @classmethod
    def _validate_non_empty_query(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("La consulta de búsqueda no puede estar vacía.")
        return cleaned


class SearchResult(BaseModel):
    """Resultado normalizado procedente de cualquier proveedor de búsqueda."""

    title: str
    url: str
    canonical_url: str
    domain: str
    snippet: str = ""
    published_at: datetime | None = None
    published_at_raw: str | None = None
    score: float | None = None
    provider: str
    source_tier: SourceTier = SourceTier.UNKNOWN
    query: str = ""
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Respuesta completa de una llamada a un proveedor de búsqueda."""

    query: SearchQuery
    provider: str
    results: list[SearchResult] = Field(default_factory=list)
    executed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    warnings: list[str] = Field(default_factory=list)


class QueryBatch(BaseModel):
    """Lote planificado de variantes de búsqueda para una intención."""

    intent: IntentType
    queries: list[SearchQuery] = Field(default_factory=list)
