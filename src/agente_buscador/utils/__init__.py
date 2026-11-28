"""Utilidades compartidas del paquete agente_buscador."""

from agente_buscador.utils.urls import (
    canonicalize_url,
    classify_source_tier,
    deduplicate_search_results,
    extract_domain,
    is_valid_http_url,
)

__all__ = [
    "canonicalize_url",
    "classify_source_tier",
    "deduplicate_search_results",
    "extract_domain",
    "is_valid_http_url",
]
