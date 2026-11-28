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


class BrowserNavigationError(AgenteBuscadorError):
    """Error crítico al inicializar o controlar el navegador Playwright."""


class PageStatus(StrEnum):
    """Estado de lectura real de una página web."""

    OK = "ok"
    BLOCKED = "blocked"
    HTTP_ERROR = "http_error"
    TIMEOUT = "timeout"
    NAVIGATION_ERROR = "navigation_error"
    EMPTY = "empty"


class StructuredOfferData(BaseModel):
    """Datos estructurados de oferta extraídos de la página (Schema.org / DOM)."""

    product_name: str | None = None
    price: str | None = None
    currency: str | None = None
    store: str | None = None
    availability: str | None = None
    direct_url: str | None = None


class StructuredJobData(BaseModel):
    """Datos estructurados de empleo extraídos de la página (Schema.org / DOM)."""

    title: str | None = None
    company: str | None = None
    location: str | None = None
    modality: str | None = None
    published_at: datetime | None = None
    published_at_raw: str | None = None
    salary: str | None = None
    original_url: str | None = None


class ExtractedMetadata(BaseModel):
    """Metadatos extraídos de HTML, cabeceras semánticas y JSON-LD."""

    title: str = ""
    canonical_url: str | None = None
    description: str = ""
    author: str | None = None
    site_name: str | None = None
    language: str | None = None
    published_at: datetime | None = None
    published_at_raw: str | None = None
    modified_at: datetime | None = None
    json_ld_types: list[str] = Field(default_factory=list)
    offers: list[StructuredOfferData] = Field(default_factory=list)
    jobs: list[StructuredJobData] = Field(default_factory=list)
    links_found: list[str] = Field(default_factory=list)


class VisionAnalysisError(AgenteBuscadorError):
    """Error al analizar una imagen o captura con un modelo multimodal."""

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


class VisualFinding(BaseModel):
    """Hallazgos estructurados extraídos visualmente de una captura o imagen."""

    summary: str = ""
    extracted_facts: list[str] = Field(default_factory=list)
    detected_offers: list[StructuredOfferData] = Field(default_factory=list)
    detected_jobs: list[StructuredJobData] = Field(default_factory=list)
    detected_dates: list[str] = Field(default_factory=list)
    visible_text_snippets: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    limitations: list[str] = Field(default_factory=list)


class VisionAnalysisResult(BaseModel):
    """Resultado completo de analizar una captura vinculada a una URL leída."""

    source_url: str
    image_path: str
    provider: str
    model: str
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    finding: VisualFinding
    raw_response: str = ""


class FetchedPage(BaseModel):
    """Resultado completo de abrir y leer una URL real con Playwright."""

    requested_url: str
    final_url: str
    canonical_url: str
    domain: str
    status: PageStatus
    http_status: int | None = None
    title: str = ""
    text: str = ""
    text_length: int = 0
    metadata: ExtractedMetadata = Field(default_factory=ExtractedMetadata)
    source_tier: SourceTier = SourceTier.UNKNOWN
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    screenshot_path: str | None = None
    cookies_accepted: bool = False
    scroll_steps_performed: int = 0
    blocked_reason: str | None = None
    error: str | None = None
    needs_visual_analysis: bool = False
    visual_analysis: VisionAnalysisResult | None = None

    @property
    def is_readable(self) -> bool:
        """Indica si la página se abrió correctamente y contiene texto útil."""
        return self.status == PageStatus.OK and bool(self.text.strip())
