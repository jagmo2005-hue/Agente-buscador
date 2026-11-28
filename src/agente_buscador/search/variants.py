"""Detección heurística de intención y generación de variantes de búsqueda."""

from __future__ import annotations

import re

from agente_buscador.models import IntentType, QueryBatch, SearchQuery

_OFFER_KEYWORDS = (
    "oferta",
    "ofertas",
    "precio",
    "precios",
    "descuento",
    "chollo",
    "barato",
    "barata",
    "comprar",
    "deal",
    "deals",
    "discount",
    "price",
    "buy",
)

_JOB_KEYWORDS = (
    "empleo",
    "empleos",
    "trabajo",
    "trabajos",
    "vacante",
    "vacantes",
    "puesto",
    "puestos",
    "oferta de trabajo",
    "ofertas de trabajo",
    "sueldo",
    "salario",
    "teletrabajo",
    "currículum",
    "curriculum",
    "hiring",
    "job",
    "jobs",
    "career",
    "careers",
    "remote role",
    "remote position",
    "full-time",
)

_ROLE_WORDS = (
    "ingeniero",
    "ingeniera",
    "desarrollador",
    "desarrolladora",
    "programador",
    "programadora",
    "analista",
    "arquitecto",
    "diseñador",
    "engineer",
    "developer",
    "programmer",
    "analyst",
)

_WORK_MODALITY_WORDS = (
    "remoto",
    "remota",
    "remote",
    "híbrido",
    "hibrido",
    "hybrid",
    "presencial",
    "junior",
    "senior",
)

_COMPARISON_KEYWORDS = (
    "comparativa",
    "comparar",
    "compara",
    "comparación",
    "comparacion",
    "diferencia",
    "diferencias",
    "alternativa",
    "alternativas",
    "mejor",
    "mejores",
    "vs",
    "versus",
    "compare",
    "comparison",
)

_LOCATE_KEYWORDS = (
    "web oficial",
    "página oficial",
    "pagina oficial",
    "sitio oficial",
    "sitio web",
    "enlace oficial",
    "url de",
    "dónde está",
    "donde esta",
    "localizar",
    "encontrar página",
    "encontrar pagina",
    "official website",
    "official docs",
    "homepage",
)

_RESEARCH_KEYWORDS = (
    "investigar",
    "investigación",
    "investigacion",
    "estudio",
    "estudios",
    "paper",
    "papers",
    "evidencia",
    "estadística",
    "estadisticas",
    "informe",
    "documentación",
    "documentacion",
    "normativa",
    "ley",
    "por qué",
    "por que",
    "cómo funciona",
    "como funciona",
    "research",
    "benchmark",
    "specification",
)

_PRIMARY_RESEARCH_DOMAINS = [
    "arxiv.org",
    "doi.org",
    "europa.eu",
    "who.int",
    "oecd.org",
    "github.com",
]


def detect_intent(user_query: str) -> IntentType:
    """Clasifica la intención principal de una consulta en español o inglés."""
    lowered = user_query.lower().strip()
    tokens = set(re.findall(r"\b\w+\b", lowered))

    def _matches(keywords: tuple[str, ...]) -> bool:
        for kw in keywords:
            if " " in kw or "-" in kw:
                if re.search(rf"\b{re.escape(kw)}\b", lowered):
                    return True
            elif kw in tokens:
                return True
        return False

    if _matches(_JOB_KEYWORDS) or (_matches(_ROLE_WORDS) and _matches(_WORK_MODALITY_WORDS)):
        return IntentType.JOBS
    if _matches(_OFFER_KEYWORDS):
        return IntentType.OFFERS
    if _matches(_COMPARISON_KEYWORDS):
        return IntentType.COMPARISON
    if _matches(_LOCATE_KEYWORDS):
        return IntentType.LOCATE
    if _matches(_RESEARCH_KEYWORDS):
        return IntentType.RESEARCH
    return IntentType.GENERAL


def generate_query_variants(
    user_query: str,
    intent: IntentType = IntentType.AUTO,
    *,
    language: str = "es",
    country: str = "es",
    max_results: int = 10,
    max_variants: int = 4,
) -> QueryBatch:
    """Genera variantes de búsqueda adaptadas a la intención detectada."""
    cleaned = " ".join(user_query.split())
    if not cleaned:
        raise ValueError("La consulta del usuario no puede estar vacía.")

    resolved_intent = detect_intent(cleaned) if intent == IntentType.AUTO else intent
    candidates: list[SearchQuery] = [
        SearchQuery(
            query=cleaned,
            language=language,
            country=country,
            max_results=max_results,
            rationale="Consulta principal literal",
        )
    ]

    if resolved_intent == IntentType.OFFERS:
        candidates.extend(
            [
                SearchQuery(
                    query=f"{cleaned} precio tienda oficial comprar",
                    language=language,
                    country=country,
                    days=14,
                    max_results=max_results,
                    rationale="Búsqueda orientada a tiendas directas y precio actualizado",
                ),
                SearchQuery(
                    query=f"{cleaned} price official store deal",
                    language="en",
                    country=country,
                    days=14,
                    max_results=max_results,
                    rationale="Variante en inglés para ampliar cobertura de ofertas",
                ),
            ]
        )
    elif resolved_intent == IntentType.JOBS:
        candidates.extend(
            [
                SearchQuery(
                    query=f"{cleaned} oferta empleo aplicar",
                    language=language,
                    country=country,
                    days=30,
                    max_results=max_results,
                    rationale="Variante enfocada en vacantes recientes en español",
                ),
                SearchQuery(
                    query=f"{cleaned} careers job opening",
                    language="en",
                    country=country,
                    days=30,
                    max_results=max_results,
                    include_domains=[
                        "boards.greenhouse.io",
                        "jobs.lever.co",
                        "jobs.ashbyhq.com",
                    ],
                    rationale="Búsqueda directa en portales ATS oficiales de empresas",
                ),
            ]
        )
    elif resolved_intent == IntentType.RESEARCH:
        candidates.extend(
            [
                SearchQuery(
                    query=f"{cleaned} documentación oficial informe estudio",
                    language=language,
                    country=country,
                    max_results=max_results,
                    rationale="Priorizar documentación oficial e informes",
                ),
                SearchQuery(
                    query=f"{cleaned} primary source specification paper",
                    language="en",
                    country=None,
                    max_results=max_results,
                    include_domains=_PRIMARY_RESEARCH_DOMAINS,
                    rationale="Fuentes primarias académicas, institucionales o técnicas",
                ),
            ]
        )
    elif resolved_intent == IntentType.COMPARISON:
        candidates.extend(
            [
                SearchQuery(
                    query=f"{cleaned} características especificaciones precios",
                    language=language,
                    country=country,
                    max_results=max_results,
                    rationale="Datos objetivos comparables de cada opción",
                ),
                SearchQuery(
                    query=f"{cleaned} official specs benchmark comparison",
                    language="en",
                    country=None,
                    max_results=max_results,
                    rationale="Especificaciones técnicas y comparativas en inglés",
                ),
            ]
        )
    elif resolved_intent == IntentType.LOCATE:
        candidates.extend(
            [
                SearchQuery(
                    query=f"{cleaned} sitio web oficial",
                    language=language,
                    country=country,
                    max_results=max_results,
                    rationale="Localizar dominio oficial principal",
                ),
                SearchQuery(
                    query=f"{cleaned} official website documentation",
                    language="en",
                    country=None,
                    max_results=max_results,
                    rationale="Localizar sitio o documentación oficial en inglés",
                ),
            ]
        )
    else:
        candidates.extend(
            [
                SearchQuery(
                    query=f"{cleaned} fuente oficial guía actualizada",
                    language=language,
                    country=country,
                    max_results=max_results,
                    rationale="Ampliar con fuentes oficiales o actualizadas",
                ),
                SearchQuery(
                    query=cleaned,
                    language="en",
                    country=None,
                    max_results=max_results,
                    rationale="Búsqueda internacional en inglés sin sesgo geográfico",
                ),
            ]
        )

    deduplicated: list[SearchQuery] = []
    seen_keys: set[tuple[str, str | None, tuple[str, ...]]] = set()
    for item in candidates:
        key = (item.query.lower(), item.language, tuple(item.include_domains))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        deduplicated.append(item)
        if len(deduplicated) >= max(1, max_variants):
            break

    return QueryBatch(intent=resolved_intent, queries=deduplicated)
