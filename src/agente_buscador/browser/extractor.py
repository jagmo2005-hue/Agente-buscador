"""Extracción de texto limpio, metadatos semánticos, JSON-LD y detección de bloqueos."""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any
from urllib.parse import urljoin

import trafilatura
from bs4 import BeautifulSoup, Tag

from agente_buscador.models import (
    ExtractedMetadata,
    StructuredJobData,
    StructuredOfferData,
)
from agente_buscador.search.base import parse_published_datetime
from agente_buscador.utils.urls import (
    canonicalize_url,
    is_direct_product_url,
    is_listing_or_search_url,
    is_valid_http_url,
)

_CHALLENGE_TITLES = (
    "just a moment",
    "attention required!",
    "access denied",
    "verify you are human",
    "robot or human",
    "are you a robot",
    "ddos-guard",
)

_CHALLENGE_MARKERS = (
    "cf-turnstile",
    "/cdn-cgi/challenge-platform",
    "verify you are human",
    "unusual traffic from your computer network",
    "please enable javascript and cookies to continue",
    "pardon our interruption",
)


def _clean_text(text: str, *, max_chars: int = 30_000) -> str:
    lines = [line.strip() for line in text.splitlines()]
    collapsed: list[str] = []
    previous_blank = False
    for line in lines:
        if not line:
            if not previous_blank and collapsed:
                collapsed.append("")
            previous_blank = True
        else:
            collapsed.append(re.sub(r"[ \t]{2,}", " ", line))
            previous_blank = False
    result = "\n".join(collapsed).strip()
    if len(result) > max_chars:
        return result[:max_chars].rstrip() + "\n..."
    return result


def _first_meta_content(soup: BeautifulSoup, *selectors: tuple[str, str]) -> str | None:
    for attr_name, attr_value in selectors:
        tag = soup.find("meta", attrs={attr_name: attr_value})
        if isinstance(tag, Tag):
            content = tag.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return None


def _iter_json_ld_objects(soup: BeautifulSoup) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw = script.string or script.get_text()
        if not raw or not raw.strip():
            continue
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            continue

        stack: list[Any] = [parsed]
        while stack:
            current = stack.pop(0)
            if isinstance(current, list):
                stack.extend(current)
            elif isinstance(current, dict):
                graph = current.get("@graph")
                if isinstance(graph, list):
                    stack.extend(graph)
                objects.append(current)
    return objects


def _extract_offer_list(
    node: dict[str, Any],
    *,
    base_url: str,
    default_name: str | None = None,
    default_store: str | None = None,
) -> list[StructuredOfferData]:
    offers_raw = node.get("offers")
    offer_items: list[dict[str, Any]] = []
    if isinstance(offers_raw, dict):
        offer_items = [offers_raw]
    elif isinstance(offers_raw, list):
        offer_items = [item for item in offers_raw if isinstance(item, dict)]
    elif _has_type(node, {"Offer", "AggregateOffer"}):
        offer_items = [node]

    results: list[StructuredOfferData] = []
    for offer in offer_items:
        price_val = offer.get("price")
        if price_val is None and offer.get("lowPrice") is not None:
            low = str(offer["lowPrice"]).strip()
            high = str(offer.get("highPrice", "")).strip()
            price_val = f"{low}-{high}" if high and high != low else low

        currency = offer.get("priceCurrency")
        seller = offer.get("seller")
        store_name = default_store
        if isinstance(seller, dict) and isinstance(seller.get("name"), str):
            store_name = seller["name"].strip()
        elif isinstance(seller, str) and seller.strip():
            store_name = seller.strip()

        availability = offer.get("availability")
        if isinstance(availability, str):
            availability = availability.rsplit("/", 1)[-1].strip()

        direct_url = offer.get("url") or node.get("url")
        if isinstance(direct_url, str) and direct_url.strip():
            resolved = urljoin(base_url, direct_url.strip())
            direct_url = resolved if is_valid_http_url(resolved) else None
        else:
            direct_url = base_url if is_valid_http_url(base_url) else None

        if price_val is not None or store_name or direct_url:
            results.append(
                StructuredOfferData(
                    product_name=(
                        str(node.get("name")).strip() if node.get("name") else default_name
                    ),
                    price=str(price_val).strip() if price_val is not None else None,
                    currency=str(currency).strip() if currency else None,
                    store=store_name,
                    availability=str(availability) if availability else None,
                    direct_url=direct_url,
                )
            )
    return results


def _has_type(node: dict[str, Any], targets: set[str]) -> bool:
    raw_type = node.get("@type")
    if isinstance(raw_type, str):
        return raw_type in targets
    if isinstance(raw_type, list):
        return any(isinstance(t, str) and t in targets for t in raw_type)
    return False


def _extract_job_location(job: dict[str, Any]) -> tuple[str | None, str | None]:
    modality: str | None = None
    job_location_type = job.get("jobLocationType")
    if isinstance(job_location_type, str) and "telecommute" in job_location_type.lower():
        modality = "remote"

    raw_loc = job.get("jobLocation")
    locations = raw_loc if isinstance(raw_loc, list) else ([raw_loc] if raw_loc else [])
    parts: list[str] = []
    for loc in locations:
        if isinstance(loc, str) and loc.strip():
            parts.append(loc.strip())
        elif isinstance(loc, dict):
            address = loc.get("address")
            if isinstance(address, str) and address.strip():
                parts.append(address.strip())
            elif isinstance(address, dict):
                locality = [
                    str(address[k]).strip()
                    for k in ("addressLocality", "addressRegion", "addressCountry")
                    if address.get(k)
                ]
                if locality:
                    parts.append(", ".join(locality))
    loc_str = " | ".join(dict.fromkeys(parts)) if parts else None
    if modality == "remote" and not loc_str:
        loc_str = "Remote"
    return loc_str, modality


def _extract_salary(job: dict[str, Any]) -> str | None:
    base_salary = job.get("baseSalary")
    if isinstance(base_salary, (int, float, str)):
        return str(base_salary).strip() or None
    if not isinstance(base_salary, dict):
        return None
    currency = str(base_salary.get("currency") or "").strip()
    value = base_salary.get("value")
    if isinstance(value, dict):
        unit = str(value.get("unitText") or "").strip()
        if value.get("value") is not None:
            core = str(value["value"]).strip()
        elif value.get("minValue") is not None:
            low = str(value["minValue"]).strip()
            high = str(value.get("maxValue") or "").strip()
            core = f"{low}-{high}" if high else low
        else:
            return None
        return " ".join(part for part in (core, currency, unit) if part)
    if value is not None:
        return " ".join(part for part in (str(value).strip(), currency) if part)
    return None


def _extract_job(node: dict[str, Any], *, base_url: str) -> StructuredJobData:
    org = node.get("hiringOrganization")
    company: str | None = None
    if isinstance(org, dict) and isinstance(org.get("name"), str):
        company = org["name"].strip()
    elif isinstance(org, str) and org.strip():
        company = org.strip()

    location, modality = _extract_job_location(node)
    date_raw = node.get("datePosted")
    date_raw_str = str(date_raw).strip() if date_raw else None

    raw_url = node.get("url")
    if isinstance(raw_url, str) and raw_url.strip():
        resolved = urljoin(base_url, raw_url.strip())
        original_url = resolved if is_valid_http_url(resolved) else None
    else:
        original_url = base_url if is_valid_http_url(base_url) else None

    return StructuredJobData(
        title=str(node.get("title")).strip() if node.get("title") else None,
        company=company,
        location=location,
        modality=modality,
        published_at=parse_published_datetime(date_raw_str),
        published_at_raw=date_raw_str,
        salary=_extract_salary(node),
        original_url=original_url,
    )


def detect_block_or_captcha(
    *,
    http_status: int | None,
    title: str,
    text: str,
    html: str,
) -> str | None:
    """Detecta bloqueos HTTP, muros anti-bot o CAPTCHAs sin intentar evadirlos."""
    if http_status in {401, 403, 429, 451}:
        return f"HTTP {http_status} (acceso restringido o límite de peticiones)"

    lowered_title = title.lower()
    if any(marker in lowered_title for marker in _CHALLENGE_TITLES):
        return f"Página bloqueada por verificación anti-bot ({title.strip()})"

    lowered_html = html.lower()
    if len(text.strip()) < 1500:
        for marker in _CHALLENGE_MARKERS:
            if marker in lowered_html:
                return f"Desafío anti-bot o CAPTCHA detectado ({marker})"
        if ("g-recaptcha" in lowered_html or "h-captcha" in lowered_html) and len(
            text.strip()
        ) < 500:
            return "Página protegida por CAPTCHA sin contenido legible"

    return None


def extract_page_content(
    html: str,
    *,
    base_url: str,
    visible_text_fallback: str = "",
    max_chars: int = 30_000,
) -> tuple[str, ExtractedMetadata]:
    """Extrae texto limpio y metadatos estructurados de HTML renderizado."""
    soup = BeautifulSoup(html, "lxml")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    if not title:
        title = _first_meta_content(soup, ("property", "og:title"), ("name", "twitter:title")) or ""

    canonical_raw: str | None = None
    canonical_tag = soup.find("link", attrs={"rel": lambda v: v and "canonical" in v})
    if isinstance(canonical_tag, Tag):
        href = canonical_tag.get("href")
        if isinstance(href, str) and href.strip():
            joined = urljoin(base_url, href.strip())
            if is_valid_http_url(joined):
                canonical_raw = canonicalize_url(joined)

    site_name = _first_meta_content(soup, ("property", "og:site_name"))
    description = (
        _first_meta_content(
            soup,
            ("name", "description"),
            ("property", "og:description"),
        )
        or ""
    )
    author = _first_meta_content(soup, ("name", "author"), ("property", "article:author"))
    language: str | None = None
    if isinstance(soup.html, Tag):
        lang_attr = soup.html.get("lang")
        if isinstance(lang_attr, str) and lang_attr.strip():
            language = lang_attr.strip()

    published_raw = _first_meta_content(
        soup,
        ("property", "article:published_time"),
        ("name", "datePublished"),
        ("itemprop", "datePublished"),
        ("name", "publish_date"),
        ("name", "pubdate"),
        ("name", "DC.date.issued"),
        ("name", "date"),
    )
    if not published_raw:
        time_tag = soup.find("time", attrs={"datetime": True})
        if isinstance(time_tag, Tag):
            dt_attr = time_tag.get("datetime")
            if isinstance(dt_attr, str) and dt_attr.strip():
                published_raw = dt_attr.strip()

    modified_raw = _first_meta_content(
        soup,
        ("property", "article:modified_time"),
        ("name", "dateModified"),
        ("itemprop", "dateModified"),
    )

    published_at: datetime | None = parse_published_datetime(published_raw)
    modified_at: datetime | None = parse_published_datetime(modified_raw)

    json_ld_types: list[str] = []
    offers: list[StructuredOfferData] = []
    jobs: list[StructuredJobData] = []

    for node in _iter_json_ld_objects(soup):
        raw_type = node.get("@type")
        if isinstance(raw_type, str):
            json_ld_types.append(raw_type)
        elif isinstance(raw_type, list):
            json_ld_types.extend(str(item) for item in raw_type)

        if not published_at and isinstance(node.get("datePublished"), str):
            published_raw = node["datePublished"].strip()
            published_at = parse_published_datetime(published_raw)
        if not modified_at and isinstance(node.get("dateModified"), str):
            modified_at = parse_published_datetime(node["dateModified"].strip())

        if _has_type(node, {"Product", "Offer", "AggregateOffer"}):
            offers.extend(
                _extract_offer_list(
                    node,
                    base_url=base_url,
                    default_name=title or None,
                    default_store=site_name,
                )
            )
        if _has_type(node, {"JobPosting"}):
            job = _extract_job(node, base_url=base_url)
            jobs.append(job)
            if not published_at and job.published_at:
                published_at = job.published_at
                published_raw = job.published_at_raw

    if not offers and not is_listing_or_search_url(base_url):
        meta_price = _first_meta_content(
            soup,
            ("property", "product:price:amount"),
            ("property", "og:price:amount"),
            ("itemprop", "price"),
            ("name", "twitter:data1"),
        )
        meta_curr = _first_meta_content(
            soup,
            ("property", "product:price:currency"),
            ("property", "og:price:currency"),
            ("itemprop", "priceCurrency"),
        )
        dom_price_text = meta_price
        if not dom_price_text:
            for selector in (
                "#corePriceDisplay_desktop_feature_div .a-price .a-offscreen",
                "#corePrice_feature_div .a-price .a-offscreen",
                ".a-price .a-offscreen",
                "[itemprop='price']",
            ):
                el = soup.select_one(selector)
                if el is not None:
                    candidate = str(el.get("content") or el.get_text() or "").strip()
                    if candidate and any(ch.isdigit() for ch in candidate):
                        dom_price_text = candidate
                        break
        if dom_price_text:
            num_match = re.search(r"\d[\d.,]*", dom_price_text)
            if num_match:
                curr_guess = meta_curr
                if not curr_guess:
                    if "€" in dom_price_text or "EUR" in dom_price_text.upper():
                        curr_guess = "EUR"
                    elif "$" in dom_price_text or "USD" in dom_price_text.upper():
                        curr_guess = "USD"
                offers.append(
                    StructuredOfferData(
                        product_name=title or None,
                        price=num_match.group(0),
                        currency=curr_guess,
                        store=site_name,
                        direct_url=base_url if is_valid_http_url(base_url) else None,
                    )
                )

    _ignored_link_parts = (
        "/login",
        "/signin",
        "/register",
        "/cart",
        "/carrito",
        "/checkout",
        "/privacy",
        "/privacidad",
        "/cookies",
        "/terms",
        "/legal",
        "/aviso-legal",
        "/ayuda",
        "/contacto",
        "/wishlist",
        "/account",
        "/mi-cuenta",
        "/sspa/",
        "/gp/help",
        "/customer-reviews",
    )

    main_container = (
        soup.find("main")
        or soup.find(id="search")
        or soup.find("article")
        or soup.find(attrs={"role": "main"})
    )
    anchor_pool = (
        list(main_container.find_all("a", href=True)) if isinstance(main_container, Tag) else []
    )
    if len(anchor_pool) < 10:
        anchor_pool.extend(soup.find_all("a", href=True))

    base_canonical = canonicalize_url(base_url) if is_valid_http_url(base_url) else base_url
    prioritized_links: list[str] = []
    regular_links: list[str] = []
    seen_links: set[str] = set()
    for anchor in anchor_pool[:400]:
        href = anchor.get("href")
        if not isinstance(href, str) or not href.strip():
            continue
        joined = urljoin(base_url, href.strip())
        if not is_valid_http_url(joined):
            continue
        norm = canonicalize_url(joined)
        if "/dp/" in norm:
            norm = norm.split("/ref=", 1)[0].split("?", 1)[0]
        if norm in seen_links or norm == base_canonical:
            continue
        lowered_norm = norm.lower()
        if any(part in lowered_norm for part in _ignored_link_parts):
            continue
        seen_links.add(norm)
        if is_direct_product_url(norm) or "/jobs/" in lowered_norm or "/careers/" in lowered_norm:
            prioritized_links.append(norm)
        elif not is_listing_or_search_url(norm):
            regular_links.append(norm)
        if len(prioritized_links) >= 40:
            break

    links_found = (prioritized_links + regular_links)[:50]

    # Extracción principal de texto limpio
    trafilatura_text = (
        trafilatura.extract(
            html,
            url=base_url,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
        )
        or ""
    ).strip()

    for tag in soup(["script", "style", "noscript", "svg", "template"]):
        tag.decompose()
    bs_text = soup.get_text(separator="\n")

    visible_cleaned = _clean_text(visible_text_fallback, max_chars=max_chars)
    bs_cleaned = _clean_text(bs_text, max_chars=max_chars)
    traf_cleaned = _clean_text(trafilatura_text, max_chars=max_chars)

    # En páginas de producto, empleo o SPAs cortas, trafilatura puede omitir tarjetas o precios:
    # preferimos el texto visible renderizado si trafilatura quedó vacío o por debajo de 250 chars.
    fallback_best = visible_cleaned if visible_cleaned else bs_cleaned
    if len(traf_cleaned) >= 250 and (
        not fallback_best or len(traf_cleaned) >= int(len(fallback_best) * 0.4)
    ):
        final_text = traf_cleaned
    elif len(traf_cleaned) > len(fallback_best):
        final_text = traf_cleaned
    else:
        final_text = fallback_best or traf_cleaned

    metadata = ExtractedMetadata(
        title=title,
        canonical_url=canonical_raw,
        description=description,
        author=author,
        site_name=site_name,
        language=language,
        published_at=published_at,
        published_at_raw=published_raw,
        modified_at=modified_at,
        json_ld_types=list(dict.fromkeys(json_ld_types)),
        offers=offers,
        jobs=jobs,
        links_found=links_found,
    )
    return final_text, metadata
