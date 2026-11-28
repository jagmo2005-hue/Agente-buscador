"""Planificación iterativa de consultas y detección de lagunas/contradicciones."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from agente_buscador.agent.llm import TextLLMClient
from agente_buscador.config import Settings
from agente_buscador.models import (
    ContradictionNote,
    FetchedPage,
    GapAssessment,
    IntentType,
    LLMProviderError,
    QueryBatch,
    SearchQuery,
    SourceTier,
)
from agente_buscador.search.variants import (
    _ES_TECH_RETAIL_DOMAINS,
    _NON_SHOP_EXCLUDE_DOMAINS,
    _is_tech_hardware_query,
    detect_intent,
    extract_budget_constraint,
    generate_query_variants,
)
from agente_buscador.utils.urls import (
    extract_domain,
    is_direct_product_url,
    is_listing_or_search_url,
    is_retail_store,
    is_social_or_editorial,
    is_valid_http_url,
)
from agente_buscador.verification.ledger import EvidenceLedger

_PRICE_TEXT_RE = re.compile(
    r"(?:€|\$|EUR|USD|GBP)\s?\d[\d.,]*|\d[\d.,]*\s?(?:€|\$|EUR|USD|GBP)",
    re.IGNORECASE,
)

_PRODUCT_PATH_HINTS = (
    "/dp/",
    "/gp/product",
    "/p/",
    "/pd/",
    "/producto",
    "/product",
    "/oferta",
)


def parse_price_amount(price_str: str | None) -> float | None:
    """Convierte un texto de precio ('649,99', '1.449.01', '599.00') a float."""
    if not price_str:
        return None
    cleaned = re.sub(r"[^\d.,]", "", price_str.strip())
    if not cleaned:
        return None
    if "," in cleaned and "." in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        parts = cleaned.split(",")
        if len(parts[-1]) == 2:
            cleaned = cleaned.replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(".") > 1:
        cleaned = cleaned.replace(".", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def page_has_offer_price(page: FetchedPage) -> bool:
    """Comprueba si una página leída aporta algún precio identificable."""
    if any(offer.price for offer in page.metadata.offers):
        return True
    if page.visual_analysis and any(
        offer.price for offer in page.visual_analysis.finding.detected_offers
    ):
        return True
    return not is_listing_or_search_url(page.final_url) and bool(_PRICE_TEXT_RE.search(page.text))


def extract_page_price_info(page: FetchedPage) -> tuple[float | None, str | None]:
    """Extrae (precio, moneda) principal de una página si está disponible."""
    for offer in page.metadata.offers:
        parsed = parse_price_amount(offer.price)
        if parsed is not None:
            return parsed, (offer.currency.upper() if offer.currency else None)
    if page.visual_analysis:
        for offer in page.visual_analysis.finding.detected_offers:
            parsed = parse_price_amount(offer.price)
            if parsed is not None:
                return parsed, (offer.currency.upper() if offer.currency else None)
    if not is_listing_or_search_url(page.final_url):
        match = _PRICE_TEXT_RE.search(page.text)
        if match:
            raw_m = match.group(0)
            curr = "USD" if ("$" in raw_m or "USD" in raw_m.upper()) else "EUR"
            return parse_price_amount(raw_m), curr
    return None, None


def extract_page_price_amount(page: FetchedPage) -> float | None:
    """Extrae el precio numérico principal de una página si está disponible."""
    amount, _ = extract_page_price_info(page)
    return amount


def is_stale_offer_page(page: FetchedPage, *, max_age_days: int = 120) -> bool:
    """Detecta si una página de oferta tiene fecha de publicación antigua."""
    if page.metadata.published_at is None:
        return False
    age = (datetime.now(UTC) - page.metadata.published_at).days
    return age > max_age_days


def is_valid_offer_candidate(
    page: FetchedPage,
    *,
    max_budget: float | None = None,
    expected_currency: str | None = None,
) -> bool:
    """Comprueba si una página representa una ficha real de oferta vigente y en presupuesto."""
    if is_social_or_editorial(page.final_url) or page.source_tier == SourceTier.SECONDARY:
        return False
    if is_listing_or_search_url(page.final_url):
        return False
    if is_stale_offer_page(page):
        return False
    if not page_has_offer_price(page):
        return False

    amount, currency = extract_page_price_info(page)
    if expected_currency and currency and currency != expected_currency.upper():
        return False
    if max_budget is not None and amount is not None:
        if amount > max_budget:
            return False
        if max_budget >= 100 and amount < max(20.0, max_budget * 0.12):
            return False
    return True


def _looks_like_product_detail_url(url: str) -> bool:
    return is_direct_product_url(url) or any(hint in url.lower() for hint in _PRODUCT_PATH_HINTS)


def _discover_direct_follow_up_urls(
    pages: list[FetchedPage],
    ledger: EvidenceLedger,
    *,
    intent: IntentType,
) -> list[str]:
    direct_candidates: list[str] = []
    other_candidates: list[str] = []
    seen: set[str] = set()

    for page in pages:
        allow_same_domain_products = intent == IntentType.OFFERS and (
            is_retail_store(page.final_url)
            or page.source_tier == SourceTier.OFFICIAL
            or is_listing_or_search_url(page.final_url)
        )
        if (
            page.source_tier != SourceTier.AGGREGATOR
            and not allow_same_domain_products
            and intent not in {IntentType.OFFERS, IntentType.JOBS}
        ):
            continue

        for link in page.metadata.links_found:
            if not is_valid_http_url(link) or ledger.has_attempted(link) or link in seen:
                continue
            if is_social_or_editorial(link) or is_listing_or_search_url(link):
                continue
            same_domain = extract_domain(link) == page.domain
            is_product = _looks_like_product_detail_url(link)
            if same_domain and not (allow_same_domain_products and is_product):
                continue
            seen.add(link)
            if is_product:
                direct_candidates.append(link)
            else:
                other_candidates.append(link)
            if len(direct_candidates) >= 8:
                return direct_candidates[:8]

    return (direct_candidates + other_candidates)[:8]


class QueryPlanner:
    """Planificador de consultas iniciales, detección de lagunas y refinamiento."""

    def __init__(self, settings: Settings, llm_client: TextLLMClient | None = None) -> None:
        self._settings = settings
        self._llm = llm_client
        self.warnings: list[str] = []

    def _record_llm_warning(self, exc: Exception) -> None:
        summary_err = " ".join(str(exc).split())[:160]
        msg = (
            f"Modelo LLM ({self._llm.provider_name if self._llm else 'llm'}/"
            f"{self._llm.model_name if self._llm else ''}) no disponible: {summary_err}"
        )
        if msg not in self.warnings:
            self.warnings.append(msg)

    async def plan_initial(
        self,
        question: str,
        *,
        intent: IntentType = IntentType.AUTO,
    ) -> QueryBatch:
        """Planifica el lote inicial de variantes combinando heurísticas y LLM opcional."""
        base_batch = generate_query_variants(
            question,
            intent=intent,
            language=self._settings.search_language,
            country=self._settings.search_country,
            max_results=self._settings.max_search_results,
            max_variants=4,
        )

        if self._llm is None:
            return base_batch

        prompt = (
            f"Consulta del usuario: {question}\n"
            f"Intención sugerida: {base_batch.intent.value}\n"
            "Genera hasta 3 variantes complementarias de búsqueda web (en español y/o inglés, "
            "sinónimos, términos específicos o dominios oficiales/tiendas si ayudan) para "
            "encontrar ofertas directas o fuentes primarias recientes.\n"
            "Devuelve JSON con formato:\n"
            '{"intent": "offers|jobs|research|comparison|locate|general", '
            '"queries": [{"query": "...", "language": "es|en", "days": null, '
            '"include_domains": [], "rationale": "..."}]}'
        )
        try:
            data = await self._llm.generate_json(
                prompt,
                system_prompt="Eres un planificador experto de consultas de búsqueda web.",
            )
            raw_intent = str(data.get("intent") or base_batch.intent.value).lower()
            resolved_intent = (
                IntentType(raw_intent)
                if raw_intent in {item.value for item in IntentType} and raw_intent != "auto"
                else base_batch.intent
            )
            if intent != IntentType.AUTO:
                resolved_intent = intent

            extra_queries: list[SearchQuery] = []
            seen = {q.query.lower() for q in base_batch.queries}
            for item in data.get("queries", []):
                if not isinstance(item, dict):
                    continue
                q_text = str(item.get("query") or "").strip()
                if not q_text or q_text.lower() in seen:
                    continue
                seen.add(q_text.lower())
                days_val = item.get("days")
                days = int(days_val) if isinstance(days_val, int) and days_val >= 1 else None
                domains = [
                    str(d).strip()
                    for d in item.get("include_domains", [])
                    if isinstance(d, str) and d.strip()
                ]
                lang = str(item.get("language") or self._settings.search_language).lower()
                extra_queries.append(
                    SearchQuery(
                        query=q_text,
                        language=lang,
                        country=self._settings.search_country if lang == "es" else None,
                        days=days,
                        include_domains=domains,
                        exclude_domains=(
                            _NON_SHOP_EXCLUDE_DOMAINS
                            if resolved_intent == IntentType.OFFERS
                            else []
                        ),
                        max_results=self._settings.max_search_results,
                        rationale=str(item.get("rationale") or "Variante sugerida por LLM"),
                    )
                )

            combined = [base_batch.queries[0], *extra_queries, *base_batch.queries[1:]]
            return QueryBatch(intent=resolved_intent, queries=combined[:4])
        except (LLMProviderError, ValueError) as exc:
            self._record_llm_warning(exc)
            return base_batch

    async def assess_gaps(
        self,
        *,
        question: str,
        intent: IntentType,
        ledger: EvidenceLedger,
        executed_queries: list[str],
        iteration: int,
        max_iterations: int,
    ) -> GapAssessment:
        """Evalúa si la pregunta está cubierta o requiere nuevas iteraciones."""
        resolved_intent = detect_intent(question) if intent == IntentType.AUTO else intent
        verified = ledger.get_verified_pages(resolved_intent)
        gaps: list[str] = []
        follow_up_queries: list[SearchQuery] = []
        follow_up_urls = _discover_direct_follow_up_urls(verified, ledger, intent=resolved_intent)

        if not verified:
            gaps.append("Aún no se ha podido leer ninguna fuente web con contenido útil.")
        elif resolved_intent == IntentType.OFFERS:
            max_budget, currency = extract_budget_constraint(question)
            expected_currency = currency or (
                "EUR" if self._settings.search_country == "es" else None
            )
            valid_offers = [
                p
                for p in verified
                if is_valid_offer_candidate(
                    p,
                    max_budget=max_budget,
                    expected_currency=expected_currency,
                )
            ]
            non_agg_valid = [p for p in valid_offers if p.source_tier != SourceTier.AGGREGATOR]
            if not valid_offers:
                if max_budget is not None:
                    gaps.append(
                        f"No se encontraron ofertas vigentes en tiendas dentro del presupuesto "
                        f"de {int(max_budget)} {currency or 'EUR'}."
                    )
                else:
                    gaps.append(
                        "No se encontraron ofertas vigentes con precio confirmado en tiendas."
                    )
            elif not non_agg_valid:
                gaps.append(
                    "Solo se leyeron agregadores de ofertas; faltan enlaces directos a tiendas."
                )
        elif resolved_intent == IntentType.JOBS:
            structured_jobs = [
                p for p in verified if p.metadata.jobs or p.source_tier != SourceTier.AGGREGATOR
            ]
            if not structured_jobs:
                gaps.append("Faltan ofertas de empleo originales con empresa, ubicación y fecha.")
        elif resolved_intent == IntentType.RESEARCH:
            primary_or_official = [
                p for p in verified if p.source_tier in {SourceTier.PRIMARY, SourceTier.OFFICIAL}
            ]
            if not primary_or_official:
                gaps.append(
                    "Faltan fuentes primarias u oficiales (documentación, papers o instituciones)."
                )
            elif len(verified) < 2:
                gaps.append("Conviene contrastar con al menos una segunda fuente independiente.")
        elif resolved_intent == IntentType.COMPARISON:
            if len({p.domain for p in verified}) < 2:
                gaps.append("Faltan fuentes independientes adicionales para comparar alternativas.")
        elif resolved_intent == IntentType.LOCATE:
            official = [
                p for p in verified if p.source_tier in {SourceTier.PRIMARY, SourceTier.OFFICIAL}
            ]
            if not official and len(verified) < 2:
                gaps.append("No se ha confirmado todavía el sitio web oficial principal.")

        contradictions: list[ContradictionNote] = []

        if self._llm is not None and verified:
            llm_assessment = await self._assess_with_llm(
                question=question,
                intent=resolved_intent,
                verified=verified,
                executed_queries=executed_queries,
                can_iterate=iteration < max_iterations,
            )
            if llm_assessment is not None:
                contradictions.extend(llm_assessment.contradictions)
                for gap in llm_assessment.gaps:
                    if gap not in gaps:
                        gaps.append(gap)
                if iteration < max_iterations:
                    follow_up_queries.extend(llm_assessment.follow_up_queries)
                if not llm_assessment.is_covered and not gaps:
                    gaps.append("El análisis detectó cobertura parcial de la consulta.")

        if iteration < max_iterations and gaps and not follow_up_queries:
            follow_up_queries = self._build_fallback_followups(
                question=question,
                intent=resolved_intent,
                gaps=gaps,
                executed_queries=executed_queries,
                iteration=iteration,
            )

        is_covered = not gaps and (iteration >= 1 and bool(verified))
        return GapAssessment(
            is_covered=is_covered,
            gaps=gaps,
            follow_up_queries=follow_up_queries[:3],
            follow_up_urls=follow_up_urls[:6],
            contradictions=contradictions,
        )

    async def _assess_with_llm(
        self,
        *,
        question: str,
        intent: IntentType,
        verified: list[FetchedPage],
        executed_queries: list[str],
        can_iterate: bool,
    ) -> GapAssessment | None:
        source_blocks = []
        valid_urls = {p.final_url for p in verified}
        for idx, page in enumerate(verified[:6], start=1):
            pub = page.metadata.published_at_raw or (
                page.metadata.published_at.strftime("%Y-%m-%d")
                if page.metadata.published_at
                else "desconocida"
            )
            visual_note = ""
            if page.visual_analysis:
                visual_note = f"\nResumen visual: {page.visual_analysis.finding.summary}"
            source_blocks.append(
                f"[S{idx}] URL: {page.final_url} | Tipo: {page.source_tier.value} | "
                f"Fecha: {pub}\nTítulo: {page.title}\n"
                f"Extracto: {page.text[:1400]}{visual_note}"
            )

        prompt = (
            f"Pregunta: {question}\nIntención: {intent.value}\n"
            f"Consultas ya ejecutadas: {executed_queries}\n"
            "Fuentes abiertas y leídas hasta ahora:\n\n"
            + "\n---\n".join(source_blocks)
            + "\n\nEvalúa si la pregunta queda cubierta según las reglas (precios/tienda para "
            "ofertas; puesto/empresa/ubicación/fecha para empleo; fuentes primarias y "
            "contradicciones para investigación). "
            f"{'Sugiere hasta 2 consultas de seguimiento si hay lagunas.' if can_iterate else ''}\n"
            "Devuelve JSON exacto:\n"
            '{"is_covered": true, "gaps": ["..."], '
            '"follow_up_queries": [{"query": "...", "language": "es|en", "include_domains": []}], '
            '"contradictions": [{"topic": "...", '
            '"positions": ["fuente A dice X", "fuente B dice Y"], '
            '"source_urls": ["https://..."]}]}'
        )
        try:
            data = await self._llm.generate_json(
                prompt,
                system_prompt="Eres un auditor de investigación web estricto.",
            )
            seen_queries = {q.lower() for q in executed_queries}
            follow_ups: list[SearchQuery] = []
            for raw_q in data.get("follow_up_queries", []):
                if not isinstance(raw_q, dict):
                    continue
                q_str = str(raw_q.get("query") or "").strip()
                if not q_str or q_str.lower() in seen_queries:
                    continue
                seen_queries.add(q_str.lower())
                lang = str(raw_q.get("language") or self._settings.search_language).lower()
                domains = [
                    str(d).strip()
                    for d in raw_q.get("include_domains", [])
                    if isinstance(d, str) and d.strip()
                ]
                follow_ups.append(
                    SearchQuery(
                        query=q_str,
                        language=lang,
                        country=self._settings.search_country if lang == "es" else None,
                        include_domains=domains,
                        max_results=self._settings.max_search_results,
                        rationale="Consulta de seguimiento para cubrir lagunas",
                    )
                )

            contradictions: list[ContradictionNote] = []
            for raw_c in data.get("contradictions", []):
                if not isinstance(raw_c, dict):
                    continue
                urls = [
                    str(u)
                    for u in raw_c.get("source_urls", [])
                    if isinstance(u, str) and u in valid_urls
                ]
                positions = [
                    str(p).strip()
                    for p in raw_c.get("positions", [])
                    if isinstance(p, str) and p.strip()
                ]
                topic = str(raw_c.get("topic") or "").strip()
                if topic and len(positions) >= 2 and urls:
                    contradictions.append(
                        ContradictionNote(topic=topic, positions=positions, source_urls=urls)
                    )

            return GapAssessment(
                is_covered=bool(data.get("is_covered", False)),
                gaps=[str(g).strip() for g in data.get("gaps", []) if str(g).strip()],
                follow_up_queries=follow_ups,
                contradictions=contradictions,
            )
        except (LLMProviderError, ValueError) as exc:
            self._record_llm_warning(exc)
            return None

    def _build_fallback_followups(
        self,
        *,
        question: str,
        intent: IntentType,
        gaps: list[str],
        executed_queries: list[str],
        iteration: int = 1,
    ) -> list[SearchQuery]:
        seen = {q.lower() for q in executed_queries}
        clean_q = " ".join(question.split())
        candidates: list[SearchQuery] = []

        if intent == IntentType.OFFERS:
            max_budget, curr = extract_budget_constraint(clean_q)
            budget_str = f"{int(max_budget)} {curr}" if max_budget else ""
            if _is_tech_hardware_query(clean_q):
                if iteration == 1:
                    candidates.extend(
                        [
                            SearchQuery(
                                query=f"portátil 16GB 512GB SSD oferta {budget_str}".strip(),
                                language=self._settings.search_language,
                                country=self._settings.search_country,
                                days=None,
                                include_domains=["coolmod.com", "ldlc.com", "neobyte.com"],
                                exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                                max_results=self._settings.max_search_results,
                                rationale="Búsqueda directa de fichas de producto en tiendas PC",
                            ),
                            SearchQuery(
                                query=(
                                    f"portátil Ryzen 7 OR Core i5 RTX oferta {budget_str}"
                                ).strip(),
                                language=self._settings.search_language,
                                country=self._settings.search_country,
                                days=None,
                                include_domains=["amazon.es", "aussar.es", "lifeinformatica.com"],
                                exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                                max_results=self._settings.max_search_results,
                                rationale="Alternativas en tiendas accesibles de España",
                            ),
                        ]
                    )
                else:
                    candidates.append(
                        SearchQuery(
                            query=(
                                f"Lenovo IdeaPad OR HP Victus OR Acer Nitro oferta {budget_str}"
                            ).strip(),
                            language=self._settings.search_language,
                            country=self._settings.search_country,
                            days=None,
                            include_domains=_ES_TECH_RETAIL_DOMAINS,
                            exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                            max_results=self._settings.max_search_results,
                            rationale="Búsqueda por gamas concretas dentro de presupuesto",
                        )
                    )
            else:
                candidates.append(
                    SearchQuery(
                        query=f"{clean_q} comprar tienda oficial precio EUR",
                        language=self._settings.search_language,
                        country=self._settings.search_country,
                        days=14,
                        exclude_domains=_NON_SHOP_EXCLUDE_DOMAINS,
                        max_results=self._settings.max_search_results,
                        rationale="Seguimiento por falta de precios o tiendas directas",
                    )
                )
        elif intent == IntentType.JOBS:
            candidates.append(
                SearchQuery(
                    query=f"{clean_q} apply careers location posted",
                    language="en",
                    days=30,
                    include_domains=["boards.greenhouse.io", "jobs.lever.co", "jobs.ashbyhq.com"],
                    max_results=self._settings.max_search_results,
                    rationale="Seguimiento hacia ofertas originales en portales ATS",
                )
            )
        elif intent == IntentType.RESEARCH:
            candidates.append(
                SearchQuery(
                    query=f"{clean_q} official report paper primary source",
                    language="en",
                    max_results=self._settings.max_search_results,
                    rationale="Seguimiento para localizar fuentes primarias",
                )
            )
        else:
            candidates.append(
                SearchQuery(
                    query=f"{clean_q} detalles completos fuente oficial",
                    language=self._settings.search_language,
                    country=self._settings.search_country,
                    max_results=self._settings.max_search_results,
                    rationale=f"Seguimiento para cubrir laguna: {gaps[0][:80]}",
                )
            )

        return [item for item in candidates if item.query.lower() not in seen]
