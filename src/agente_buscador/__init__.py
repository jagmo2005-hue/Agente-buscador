"""Agente de búsqueda web de propósito general con verificación de fuentes."""

from agente_buscador.browser import WebNavigator
from agente_buscador.config import Settings, get_settings
from agente_buscador.models import (
    AgenteBuscadorError,
    BrowserNavigationError,
    ConfigurationError,
    ExtractedMetadata,
    FetchedPage,
    IntentType,
    PageStatus,
    QueryBatch,
    SearchProviderError,
    SearchQuery,
    SearchResponse,
    SearchResult,
    SourceTier,
    StructuredJobData,
    StructuredOfferData,
    VisionAnalysisError,
    VisionAnalysisResult,
    VisualFinding,
)
from agente_buscador.vision import VisionAnalyzer, create_vision_analyzer

__all__ = [
    "AgenteBuscadorError",
    "BrowserNavigationError",
    "ConfigurationError",
    "ExtractedMetadata",
    "FetchedPage",
    "IntentType",
    "PageStatus",
    "QueryBatch",
    "SearchProviderError",
    "SearchQuery",
    "SearchResponse",
    "SearchResult",
    "Settings",
    "SourceTier",
    "StructuredJobData",
    "StructuredOfferData",
    "VisionAnalysisError",
    "VisionAnalysisResult",
    "VisionAnalyzer",
    "VisualFinding",
    "WebNavigator",
    "create_vision_analyzer",
    "get_settings",
]
