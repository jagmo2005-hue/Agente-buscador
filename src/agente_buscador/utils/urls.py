"""Normalización, validación, deduplicación y clasificación de URLs."""

from __future__ import annotations

from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from agente_buscador.models import IntentType, SearchResult, SourceTier

TRACKING_QUERY_PARAMS = frozenset(
    {
        "fbclid",
        "gclid",
        "dclid",
        "msclkid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "si",
        "_hsenc",
        "_hsmi",
        "ref_src",
        "ref_url",
        "spm",
        "yclid",
    }
)

PRIMARY_EXACT_DOMAINS = frozenset(
    {
        "arxiv.org",
        "doi.org",
        "pubmed.ncbi.nlm.nih.gov",
        "ncbi.nlm.nih.gov",
        "ietf.org",
        "rfc-editor.org",
        "w3.org",
        "who.int",
        "oecd.org",
        "worldbank.org",
        "europa.eu",
        "boe.es",
        "ine.es",
        "github.com",
        "gitlab.com",
        "pypi.org",
        "npmjs.com",
        "crates.io",
        "ai.google.dev",
        "cloud.google.com",
        "learn.microsoft.com",
    }
)

PRIMARY_TLDS = (".gov", ".edu")
PRIMARY_SECOND_LEVEL_PREFIXES = (".gob.", ".gov.", ".edu.", ".ac.")

OFFICIAL_SUBDOMAIN_PREFIXES = (
    "docs.",
    "developer.",
    "developers.",
    "support.",
    "careers.",
    "jobs.",
)

OFFICIAL_ATS_DOMAINS = frozenset(
    {
        "boards.greenhouse.io",
        "job-boards.greenhouse.io",
        "jobs.lever.co",
        "jobs.ashbyhq.com",
        "apply.workable.com",
    }
)

AGGREGATOR_DOMAINS_OR_PREFIXES = (
    "indeed.",
    "jooble.",
    "adzuna.",
    "infojobs.",
    "glassdoor.",
    "talent.com",
    "simplyhired.",
    "opcionempleo.",
    "chollometro.com",
    "idealo.",
    "kelkoo.",
    "kimovil.com",
    "camelcamelcamel.com",
    "keepa.com",
    "slickdeals.net",
    "mydealz.de",
    "hotukdeals.com",
)

SOCIAL_AND_NOISE_DOMAINS = frozenset(
    {
        "instagram.com",
        "facebook.com",
        "fb.com",
        "tiktok.com",
        "youtube.com",
        "youtu.be",
        "x.com",
        "twitter.com",
        "pinterest.com",
        "pinterest.es",
        "threads.net",
    }
)

EDITORIAL_MEDIA_DOMAINS = frozenset(
    {
        "mundodeportivo.com",
        "computerhoy.20minutos.es",
        "20minutos.es",
        "xataka.com",
        "applesfera.com",
        "genbeta.com",
        "elchapuzasinformatico.com",
        "profesionalreview.com",
        "hardzone.es",
        "elespanol.com",
        "elconfidencial.com",
        "elpais.com",
        "elmundo.es",
        "abc.es",
        "lavanguardia.com",
        "as.com",
        "marca.com",
        "techradar.com",
        "tomsguide.com",
        "tomshardware.com",
        "theverge.com",
        "wired.com",
        "forbes.com",
        "businessinsider.com",
        "businessinsider.es",
    }
)

RETAIL_STORE_DOMAINS = frozenset(
    {
        "pccomponentes.com",
        "amazon.es",
        "amazon.com",
        "amazon.de",
        "amazon.fr",
        "amazon.co.uk",
        "mediamarkt.es",
        "mediamarkt.de",
        "elcorteingles.es",
        "coolmod.com",
        "ldlc.com",
        "fnac.es",
        "carrefour.es",
        "neobyte.com",
        "aussar.es",
        "lifeinformatica.com",
        "pcbox.com",
        "appinformatica.com",
        "lenovo.com",
        "hp.com",
        "dell.com",
        "asus.com",
        "acer.com",
        "msi.com",
        "apple.com",
        "samsung.com",
    }
)

SECONDARY_DOMAINS = (
    frozenset(
        {
            "medium.com",
            "substack.com",
            "dev.to",
            "hashnode.dev",
            "reddit.com",
            "quora.com",
            "stackoverflow.com",
            "wikipedia.org",
            "es.wikipedia.org",
            "en.wikipedia.org",
        }
    )
    | SOCIAL_AND_NOISE_DOMAINS
    | EDITORIAL_MEDIA_DOMAINS
)


def _domain_matches(domain: str, candidates: frozenset[str]) -> bool:
    return domain in candidates or any(domain.endswith(f".{item}") for item in candidates)


def is_valid_http_url(url: str) -> bool:
    """Comprueba si una cadena es una URL HTTP/HTTPS bien formada."""
    if not url or not isinstance(url, str):
        return False
    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        return False
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return False
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.hostname)


def extract_domain(url: str) -> str:
    """Extrae el dominio normalizado en minúsculas y sin prefijo www."""
    parsed = urlsplit(url.strip())
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def is_social_or_editorial(url: str) -> bool:
    """Indica si una URL pertenece a redes sociales o medios/blogs editoriales."""
    domain = extract_domain(url)
    return bool(domain) and (
        _domain_matches(domain, SOCIAL_AND_NOISE_DOMAINS)
        or _domain_matches(domain, EDITORIAL_MEDIA_DOMAINS)
    )


def is_retail_store(url: str) -> bool:
    """Indica si una URL pertenece a una tienda de comercio electrónico o fabricante."""
    domain = extract_domain(url)
    return bool(domain) and _domain_matches(domain, RETAIL_STORE_DOMAINS)


_LISTING_PATH_MARKERS = (
    "/search",
    "/buscar",
    "/busqueda",
    "/resultados",
    "/categorias/",
    "/categoria/",
    "/category/",
    "/allmodels",
    "/all-series",
    "/filter",
    "/vwa/",
    "/our-best-",
    "/nuestras-mejores-ofertas",
)

_LISTING_ENDINGS = (
    "/portatiles",
    "/portátiles",
    "/ordenadores",
    "/laptops",
    "/electronica",
)

_PRODUCT_PATH_MARKERS = (
    "/dp/",
    "/gp/product",
    "/ficha/",
    "/p/",
    "/pd/",
    "/producto/",
    "/product/",
)


def is_listing_or_search_url(url: str) -> bool:
    """Detecta páginas de resultados de búsqueda o listados de categoría, no fichas directas."""
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    path = parsed.path.lower().rstrip("/")
    query = parsed.query.lower()
    if path == "/s" or path.endswith("/s") or "/s/" in path:
        return True
    if "/buy/" in path and not any(marker in path for marker in _PRODUCT_PATH_MARKERS):
        return True
    if "k=" in query and ("/s" in path or "search" in path):
        return True
    if "spec=" in query or "items=" in query:
        return True
    if path.endswith(_LISTING_ENDINGS):
        return True
    return any(marker in path for marker in _LISTING_PATH_MARKERS)


def is_direct_product_url(url: str) -> bool:
    """Detecta URLs que probablemente corresponden a una ficha individual de producto."""
    if is_listing_or_search_url(url):
        return False
    lowered = url.lower()
    if any(marker in lowered for marker in _PRODUCT_PATH_MARKERS):
        return True
    parsed_path = urlsplit(lowered).path
    return parsed_path.endswith(".html") and len(parsed_path.rsplit("/", 1)[-1]) > 12


def canonicalize_url(url: str) -> str:
    """Normaliza una URL HTTP/HTTPS eliminando tracking y fragmentos."""
    cleaned = url.strip()
    if not is_valid_http_url(cleaned):
        raise ValueError(f"URL inválida: {url!r}")

    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()

    port = parsed.port
    if port is None or (scheme == "http" and port == 80) or (scheme == "https" and port == 443):
        netloc = host
    else:
        netloc = f"{host}:{port}"

    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/") or "/"

    query_items = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in TRACKING_QUERY_PARAMS
    ]
    query_items.sort(key=lambda pair: (pair[0], pair[1]))
    query = urlencode(query_items, doseq=True)

    return urlunsplit((scheme, netloc, path, query, ""))


def classify_source_tier(url: str, intent: IntentType = IntentType.GENERAL) -> SourceTier:
    """Clasifica el tipo de fuente a partir de su dominio y la intención."""
    domain = extract_domain(url)
    if not domain:
        return SourceTier.UNKNOWN

    if _domain_matches(domain, PRIMARY_EXACT_DOMAINS):
        return SourceTier.PRIMARY

    if domain.endswith(PRIMARY_TLDS) or any(
        marker in domain for marker in PRIMARY_SECOND_LEVEL_PREFIXES
    ):
        return SourceTier.PRIMARY

    if domain in OFFICIAL_ATS_DOMAINS or domain.startswith(OFFICIAL_SUBDOMAIN_PREFIXES):
        return SourceTier.OFFICIAL

    if intent == IntentType.OFFERS and _domain_matches(domain, RETAIL_STORE_DOMAINS):
        return SourceTier.OFFICIAL

    if any(
        domain == pattern.rstrip(".") or domain.startswith(pattern) or f".{pattern}" in domain
        for pattern in AGGREGATOR_DOMAINS_OR_PREFIXES
    ):
        return SourceTier.AGGREGATOR

    if _domain_matches(domain, SECONDARY_DOMAINS):
        return SourceTier.SECONDARY

    return SourceTier.UNKNOWN


def deduplicate_search_results(results: Iterable[SearchResult]) -> list[SearchResult]:
    """Deduplica resultados por URL canónica conservando la información más completa."""
    by_canonical: dict[str, SearchResult] = {}

    for item in results:
        existing = by_canonical.get(item.canonical_url)
        if existing is None:
            by_canonical[item.canonical_url] = item
            continue

        existing_score = existing.score if existing.score is not None else -1.0
        new_score = item.score if item.score is not None else -1.0

        primary, secondary = (item, existing) if new_score > existing_score else (existing, item)

        merged = primary.model_copy(
            update={
                "snippet": primary.snippet
                if len(primary.snippet) >= len(secondary.snippet)
                else secondary.snippet,
                "published_at": primary.published_at or secondary.published_at,
                "published_at_raw": primary.published_at_raw or secondary.published_at_raw,
                "score": max(existing_score, new_score)
                if max(existing_score, new_score) >= 0
                else None,
            }
        )
        by_canonical[item.canonical_url] = merged

    return list(by_canonical.values())
