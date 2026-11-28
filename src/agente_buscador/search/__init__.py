"""Módulo de búsqueda web multi-proveedor y planificación inicial de variantes."""

from agente_buscador.search.base import SearchProvider, parse_published_datetime
from agente_buscador.search.brave import BraveSearchProvider
from agente_buscador.search.factory import create_search_provider
from agente_buscador.search.tavily import TavilySearchProvider
from agente_buscador.search.variants import detect_intent, generate_query_variants

__all__ = [
    "BraveSearchProvider",
    "SearchProvider",
    "TavilySearchProvider",
    "create_search_provider",
    "detect_intent",
    "generate_query_variants",
    "parse_published_datetime",
]
