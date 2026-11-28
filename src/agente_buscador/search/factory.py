"""Fábrica de proveedores de búsqueda configurable desde Settings."""

from __future__ import annotations

import httpx

from agente_buscador.config import SearchProviderName, Settings
from agente_buscador.models import ConfigurationError
from agente_buscador.search.base import SearchProvider
from agente_buscador.search.brave import BraveSearchProvider
from agente_buscador.search.tavily import TavilySearchProvider


def create_search_provider(
    settings: Settings,
    *,
    provider_name: SearchProviderName | None = None,
    client: httpx.AsyncClient | None = None,
) -> SearchProvider:
    """Instancia el proveedor de búsqueda configurado (tavily o brave)."""
    selected: SearchProviderName = provider_name or settings.search_provider
    api_key = settings.get_search_api_key(selected)

    if selected == "tavily":
        return TavilySearchProvider(
            api_key=api_key,
            search_depth=settings.tavily_search_depth,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    if selected == "brave":
        return BraveSearchProvider(
            api_key=api_key,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    raise ConfigurationError(f"Proveedor de búsqueda no soportado: {selected}")
