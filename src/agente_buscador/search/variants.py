"""Detección heurística de intención, extracción de presupuesto y variantes de búsqueda."""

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
    "black friday",
    "cyber monday",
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

_NON_SHOP_EXCLUDE_DOMAINS = [
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "youtube.com",
    "pinterest.com",
    "pinterest.es",
    "x.com",
    "twitter.com",
    "reddit.com",
    "mundodeportivo.com",
    "computerhoy.20minutos.es",
    "20minutos.es",
]

_ES_TECH_RETAIL_DOMAINS = [
    "amazon.es",
    "coolmod.com",
    "ldlc.com",
    "neobyte.com",
    "aussar.es",
    "lifeinformatica.com",
    "lenovo.com",
    "asus.com",
]

_TECH_HARDWARE_HINTS = (
    "portátil",
    "portatil",
    "ordenador",
    "laptop",
    "pc",
    "monitor",
    "gráfica",
    "grafica",
    "gpu",
    "rtx",
    "ssd",
    "ram",
    "solidworks",
    "cad",
    "thinkpad",
    "ideapad",
    "macbook",
    "ryzen",
    "intel",
)

_BUDGET_RE = re.compile(
    r"(?:por|hasta|menos\s+de|máximo|maximo|bajo|under|below|max|<=?)\s*"
    r"(?P<curr_pre>€|\$|EUR|USD)?\s*(?P<amount>\d{2,5}(?:[.,]\d{1,2})?)\s*"
    r"(?P<curr_post>€|euros?|eur|\$|usd|dolares|dólares)?|"
    r"(?P<amount2>\d{2,5}(?:[.,]\d{1,2})?)\s*(?P<curr2>€|euros?|eur|\$|usd)\s*"
    r"(?:o\s+menos|como\s+máximo|max|or\s+less)|"
    r"\b(?P<amount3>\d{2,5}(?:[.,]\d{1,2})?)\s*(?P<curr3>€|euros?|eur|\$|usd)\b|"
    r"(?P<curr4>€|\$)\s*(?P<amount4>\d{2,5}(?:[.,]\d{1,2})?)\b",
    re.IGNORECASE,
)

_SPANISH_STOP_PHRASES = (
    "quiero buscar",
    "busco",
    "una buena oferta",
    "en este",
    "que me sirva para",
    "que tenga",
    "que pueda",
    "funcionar sin necesidad de",
    "estar conectado siempre",
    "buen almacenamiento",
    "buenas prestaciones",
    "para la",
    "o menos",
    "programas pesados",
    "etc",
)


def extract_budget_constraint(user_query: str) -> tuple[float | None, str | None]:
    """Extrae el presupuesto máximo indicado en la consulta (ej. 700.0, 'EUR')."""
    match = _BUDGET_RE.search(user_query)
    if not match:
        return None, None
    raw_num = (
        match.group("amount")
        or match.group("amount2")
        or match.group("amount3")
        or match.group("amount4")
    )
    raw_curr = (
        match.group("curr_pre")
        or match.group("curr_post")
        or match.group("curr2")
        or match.group("curr3")
        or match.group("curr4")
        or "EUR"
    )
    if not raw_num:
        return None, None
    try:
        amount = float(raw_num.replace(",", "."))
    except ValueError:
        return None, None
    norm_curr = "USD" if raw_curr.lower().startswith(("$", "usd", "dol", "dól")) else "EUR"
    return amount, norm_curr


def _is_tech_hardware_query(user_query: str) -> bool:
    lowered = user_query.lower()
    return any(hint in lowered for hint in _TECH_HARDWARE_HINTS)


def _compact_offer_query(user_query: str) -> str:
    cleaned = re.sub(r"[(),.;:!?]", " ", user_query.lower())
    for phrase in _SPANISH_STOP_PHRASES:
        cleaned = cleaned.replace(phrase, " ")
    tokens = [tok for tok in cleaned.split() if len(tok) > 1 or tok.isdigit()]
    return " ".join(tokens[:10]) or user_query.strip()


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
    candidates: list[SearchQuery] = []

    if resolved_intent == IntentType.OFFERS:
        compact = _compact_offer_query(cleaned)
        max_budget, curr = extract_budget_constraint(cleaned)
        budget_tag = f"{int(max_budget)} {curr}" if max_budget else ""
        is_tech = _is_tech_hardware_query(cleaned)

        if is_tech and (
            "portatil" in compact
            or "portátil" in compact
            or "ordenador" in compact
            or "laptop" in compact
        ):
            candidates.extend(
                [
                    SearchQuery(
                        query=(f"portátil 16GB 512GB SSD RTX 3050 OR Ryzen 7 {budget_tag}").strip(),
                        language=language,
                        country=country,
                        include_domains=["amazon.es", "coolmod.com", "ldlc.com"]
                        if country == "es"
                        else [],
                        exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                        max_results=max_results,
                        rationale="Fichas directas de portátiles con GPU dedicada o Ryzen 7",
                    ),
                    SearchQuery(
                        query=(
                            f"portátil Lenovo IdeaPad OR HP Victus OR Acer Aspire 16GB SSD "
                            f"{budget_tag}"
                        ).strip(),
                        language=language,
                        country=country,
                        include_domains=["mediamarkt.es", "elcorteingles.es", "neobyte.com"]
                        if country == "es"
                        else [],
                        exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                        max_results=max_results,
                        rationale="Modelos concretos en tiendas españolas dentro de presupuesto",
                    ),
                    SearchQuery(
                        query=(
                            f"portátil Ryzen 7 OR Core Ultra 5 16GB 1TB SSD oferta {budget_tag}"
                        ).strip(),
                        language=language,
                        country=country,
                        days=30,
                        include_domains=_ES_TECH_RETAIL_DOMAINS if country == "es" else [],
                        exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                        max_results=max_results,
                        rationale="Ofertas recientes con buena batería y capacidades IA",
                    ),
                ]
            )
        else:
            candidates.extend(
                [
                    SearchQuery(
                        query=compact,
                        language=language,
                        country=country,
                        days=30,
                        include_domains=_ES_TECH_RETAIL_DOMAINS
                        if (is_tech and country == "es")
                        else [],
                        exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                        max_results=max_results,
                        rationale="Consulta principal limpia enfocada a producto y oferta vigente",
                    ),
                    SearchQuery(
                        query=f"{compact} comprar precio stock",
                        language=language,
                        country=country,
                        days=30,
                        include_domains=_ES_TECH_RETAIL_DOMAINS
                        if (is_tech and country == "es")
                        else [],
                        exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                        max_results=max_results,
                        rationale="Búsqueda orientada a tiendas directas y precio actualizado",
                    ),
                    SearchQuery(
                        query=f"{compact} deal price buy",
                        language="en",
                        country=country,
                        days=30,
                        exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                        max_results=max_results,
                        rationale="Variante en inglés para ampliar cobertura de ofertas",
                    ),
                ]
            )
    else:
        candidates.append(
            SearchQuery(
                query=cleaned,
                language=language,
                country=country,
                max_results=max_results,
                rationale="Consulta principal literal",
            )
        )

    if resolved_intent == IntentType.JOBS:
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
    elif resolved_intent == IntentType.GENERAL:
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
