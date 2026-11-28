"""Síntesis de informes verificados a partir de páginas realmente leídas."""

from __future__ import annotations

import re

from agente_buscador.agent.llm import TextLLMClient
from agente_buscador.agent.planner import is_stale_offer_page, parse_price_amount
from agente_buscador.models import (
    AgentReport,
    ContradictionNote,
    FetchedPage,
    IntentType,
    LLMProviderError,
    ResultItem,
    SourceTier,
    StructuredJobData,
    StructuredOfferData,
    VerificationNote,
    VerifiedClaim,
)
from agente_buscador.search.variants import extract_budget_constraint
from agente_buscador.utils.urls import is_listing_or_search_url, is_social_or_editorial
from agente_buscador.verification.checker import CitationVerifier
from agente_buscador.verification.ledger import EvidenceLedger

_INLINE_PRICE_RE = re.compile(
    r"(?P<num>\d{1,5}(?:[.,]\d{3})*(?:[.,]\d{2})?)\s?(?P<curr>€|EUR|\$|USD|GBP)|"
    r"(?P<curr2>€|\$|EUR|USD|GBP)\s?(?P<num2>\d{1,5}(?:[.,]\d{3})*(?:[.,]\d{2})?)",
    re.IGNORECASE,
)

_NON_PRODUCT_PRICE_CONTEXT = (
    "envío",
    "envio",
    "gratis",
    "/mes",
    "al mes",
    "cuota",
    "ahorra",
    "descuento",
    "vale",
    "desde ",
)

_SPEC_HINTS = (
    "ryzen",
    "intel",
    "core ",
    "ultra",
    "rtx",
    "gtx",
    "radeon",
    "ram",
    "gb",
    "ssd",
    "tb",
    "npu",
    "batería",
    "bateria",
    "wh",
    "pulgadas",
    '"',
    "hz",
    "fhd",
    "oled",
    "ips",
)


def _extract_best_offer(page: FetchedPage) -> StructuredOfferData | None:
    if page.metadata.offers:
        priced_offers = [o for o in page.metadata.offers if o.price]
        first = priced_offers[0] if priced_offers else page.metadata.offers[0]
        return first.model_copy(
            update={
                "store": first.store or page.metadata.site_name or page.domain,
                "direct_url": page.final_url,
            }
        )
    if page.visual_analysis and page.visual_analysis.finding.detected_offers:
        first = page.visual_analysis.finding.detected_offers[0]
        return first.model_copy(
            update={
                "store": first.store or page.metadata.site_name or page.domain,
                "direct_url": page.final_url,
            }
        )

    if not is_listing_or_search_url(page.final_url):
        for match in _INLINE_PRICE_RE.finditer(page.text):
            start = max(0, match.start() - 35)
            end = min(len(page.text), match.end() + 25)
            context = page.text[start:end].lower()
            if any(marker in context for marker in _NON_PRODUCT_PRICE_CONTEXT):
                continue
            price = match.group("num") or match.group("num2")
            curr = match.group("curr") or match.group("curr2")
            if curr == "€":
                curr = "EUR"
            elif curr == "$":
                curr = "USD"
            num_val = parse_price_amount(price)
            if num_val is not None and num_val < 20.0:
                continue
            return StructuredOfferData(
                product_name=page.title or None,
                price=price,
                currency=curr.upper() if curr else None,
                store=page.metadata.site_name or page.domain,
                direct_url=page.final_url,
            )

    return StructuredOfferData(
        product_name=page.title or None,
        store=page.metadata.site_name or page.domain,
        direct_url=page.final_url,
    )


def _extract_best_job(page: FetchedPage) -> StructuredJobData | None:
    if page.metadata.jobs:
        first = page.metadata.jobs[0]
        return first.model_copy(
            update={
                "title": first.title or page.title or None,
                "original_url": page.final_url,
            }
        )
    if page.visual_analysis and page.visual_analysis.finding.detected_jobs:
        first = page.visual_analysis.finding.detected_jobs[0]
        return first.model_copy(
            update={
                "title": first.title or page.title or None,
                "original_url": page.final_url,
            }
        )

    lowered = page.text.lower()
    modality: str | None = None
    location: str | None = None
    if "remoto" in lowered or "remote" in lowered:
        modality = "remote"
        location = "Remoto"
    elif "híbrido" in lowered or "hybrid" in lowered:
        modality = "hybrid"
        location = "Híbrido"

    return StructuredJobData(
        title=page.title or None,
        company=page.metadata.site_name or None,
        location=location,
        modality=modality,
        published_at=page.metadata.published_at,
        published_at_raw=page.metadata.published_at_raw,
        original_url=page.final_url,
    )


def _build_page_snippet(
    page: FetchedPage,
    *,
    intent: IntentType = IntentType.GENERAL,
    max_len: int = 300,
) -> str:
    if page.visual_analysis and page.visual_analysis.finding.summary:
        return page.visual_analysis.finding.summary.strip()

    if intent == IntentType.OFFERS:
        spec_lines: list[str] = []
        for raw_line in page.text.splitlines():
            line = " ".join(raw_line.split())
            if len(line) < 12 or len(line) > 180:
                continue
            lowered = line.lower()
            if any(hint in lowered for hint in _SPEC_HINTS):
                if line not in spec_lines:
                    spec_lines.append(line)
                if sum(len(s) for s in spec_lines) >= max_len:
                    break
        if spec_lines:
            joined = " | ".join(spec_lines)
            return joined[:max_len].rstrip() + ("..." if len(joined) > max_len else "")

    if page.metadata.description and len(page.metadata.description) >= 40:
        return page.metadata.description.strip()[:max_len]
    compact = " ".join(page.text.split())
    if len(compact) <= max_len:
        return compact
    return compact[:max_len].rstrip() + "..."


def _source_date_label(page: FetchedPage) -> str:
    if page.metadata.published_at:
        return page.metadata.published_at.strftime("%Y-%m-%d")
    if page.metadata.published_at_raw:
        return page.metadata.published_at_raw
    return f"consultada {page.fetched_at.strftime('%Y-%m-%d')}"


class ReportSynthesizer:
    """Sintetiza el informe final combinando LLM opcional y verificación estricta."""

    def __init__(
        self,
        llm_client: TextLLMClient | None = None,
        verifier: CitationVerifier | None = None,
    ) -> None:
        self._llm = llm_client
        self._verifier = verifier or CitationVerifier()
        self.warnings: list[str] = []

    async def synthesize(
        self,
        *,
        question: str,
        intent: IntentType,
        search_provider_name: str,
        iterations_run: int,
        executed_queries: list[str],
        ledger: EvidenceLedger,
        gaps: list[str],
        contradictions: list[ContradictionNote],
        runtime_warnings: list[str] | None = None,
    ) -> AgentReport:
        """Genera un AgentReport verificado exclusivamente con páginas del EvidenceLedger."""
        all_verified = ledger.get_verified_pages(intent)
        filtered_notes: list[str] = list(runtime_warnings or [])

        candidate_pages = all_verified
        if intent == IntentType.OFFERS:
            usable_offers: list[FetchedPage] = []
            for page in all_verified:
                if (
                    is_social_or_editorial(page.final_url)
                    or page.source_tier == SourceTier.SECONDARY
                ):
                    filtered_notes.append(
                        f"{page.final_url} (descartada: red social o medio editorial, "
                        "no tienda directa)"
                    )
                    continue
                if is_listing_or_search_url(page.final_url):
                    filtered_notes.append(
                        f"{page.final_url} (descartada: página de listado/búsqueda, "
                        "no ficha directa de producto)"
                    )
                    continue
                if is_stale_offer_page(page):
                    pub_label = _source_date_label(page)
                    filtered_notes.append(
                        f"{page.final_url} (descartada: publicación antigua [{pub_label}], "
                        "no vigente)"
                    )
                    continue
                usable_offers.append(page)
            candidate_pages = usable_offers

        draft: AgentReport | None = None
        if self._llm is not None and candidate_pages:
            draft = await self._synthesize_with_llm(
                question=question,
                intent=intent,
                search_provider_name=search_provider_name,
                iterations_run=iterations_run,
                executed_queries=executed_queries,
                verified_pages=candidate_pages,
                gaps=gaps,
                contradictions=contradictions,
                extra_unverified=filtered_notes,
            )

        if draft is None:
            draft = self._synthesize_extractive(
                question=question,
                intent=intent,
                search_provider_name=search_provider_name,
                iterations_run=iterations_run,
                executed_queries=executed_queries,
                verified_pages=candidate_pages,
                gaps=gaps,
                contradictions=contradictions,
                extra_unverified=filtered_notes,
            )

        return self._verifier.verify_and_sanitize(draft, ledger)

    async def _synthesize_with_llm(
        self,
        *,
        question: str,
        intent: IntentType,
        search_provider_name: str,
        iterations_run: int,
        executed_queries: list[str],
        verified_pages: list[FetchedPage],
        gaps: list[str],
        contradictions: list[ContradictionNote],
        extra_unverified: list[str],
    ) -> AgentReport | None:
        id_to_page: dict[str, FetchedPage] = {}
        sources_text: list[str] = []

        for idx, page in enumerate(verified_pages[:10], start=1):
            source_id = f"S{idx}"
            id_to_page[source_id] = page
            pub_label = _source_date_label(page)
            extra_struct = ""
            if page.metadata.offers:
                o = page.metadata.offers[0]
                extra_struct += f"\nOferta JSON-LD: precio={o.price} {o.currency}, tienda={o.store}"
            if page.metadata.jobs:
                j = page.metadata.jobs[0]
                extra_struct += (
                    f"\nEmpleo JSON-LD: puesto={j.title}, empresa={j.company}, "
                    f"ubicación={j.location}, fecha={j.published_at_raw}"
                )
            if page.visual_analysis:
                extra_struct += (
                    f"\nAnálisis visual: {page.visual_analysis.finding.summary} | "
                    f"hechos={page.visual_analysis.finding.extracted_facts}"
                )
            sources_text.append(
                f"[{source_id}] URL={page.final_url}\n"
                f"Título={page.title} | Dominio={page.domain} | Tipo={page.source_tier.value} | "
                f"Fecha={pub_label}{extra_struct}\nContenido:\n{page.text[:2200]}"
            )

        prompt = (
            f"Consulta: {question}\nModo: {intent.value}\n\n"
            "Fuentes verificadas disponibles (usa EXCLUSIVAMENTE sus IDs [S1], [S2]...):\n\n"
            + "\n\n---\n\n".join(sources_text)
            + "\n\nREGLAS ESTRICTAS:\n"
            "1. Cada afirmación debe referenciar los IDs exactos de fuente (ej. 'S1').\n"
            "2. Prohibido inventar URLs, precios, fechas o datos ausentes.\n"
            "3. Si dos fuentes se contradicen, inclúyelo en 'contradictions'.\n"
            "Devuelve JSON exacto:\n"
            "{\n"
            '  "brief_summary": "resumen breve y directo",\n'
            '  "summary_claims": [{"statement": "...", "source_ids": ["S1"]}],\n'
            '  "items": [{"source_id": "S1", "summary": "...", '
            '"claims": [{"statement": "...", "source_ids": ["S1"]}], '
            '"comparison_attributes": {"clave": "valor"}}],\n'
            '  "contradictions": [{"topic": "...", "positions": ["...", "..."], '
            '"source_ids": ["S1", "S2"]}]\n'
            "}"
        )

        try:
            data = await self._llm.generate_json(
                prompt,
                system_prompt=(
                    "Eres un asistente de investigación riguroso que cita cada dato con fuentes "
                    "reales abiertas."
                ),
            )
        except (LLMProviderError, ValueError) as exc:
            summary_err = " ".join(str(exc).split())[:160]
            msg = (
                f"Síntesis LLM ({self._llm.provider_name}/{self._llm.model_name}) "
                f"no disponible ({summary_err}); se aplicó síntesis extractiva."
            )
            if msg not in self.warnings:
                self.warnings.append(msg)
            return None

        def _resolve_ids(raw_ids: object) -> list[str]:
            if not isinstance(raw_ids, list):
                return []
            resolved: list[str] = []
            for item in raw_ids:
                sid = str(item).strip()
                if sid in id_to_page:
                    resolved.append(id_to_page[sid].final_url)
                elif sid.startswith(("http://", "https://")):
                    resolved.append(sid)
            return resolved

        max_budget, budget_curr = (
            extract_budget_constraint(question) if intent == IntentType.OFFERS else (None, None)
        )

        summary_claims: list[VerifiedClaim] = []
        for raw_claim in data.get("summary_claims", []):
            if not isinstance(raw_claim, dict):
                continue
            stmt = str(raw_claim.get("statement") or "").strip()
            urls = _resolve_ids(raw_claim.get("source_ids"))
            if stmt and urls:
                summary_claims.append(VerifiedClaim(statement=stmt, source_urls=urls))

        results: list[ResultItem] = []
        used_pages: set[str] = set()
        for raw_item in data.get("items", []):
            if not isinstance(raw_item, dict):
                continue
            sid = str(raw_item.get("source_id") or "").strip()
            page = id_to_page.get(sid)
            if page is None:
                continue
            used_pages.add(page.final_url)
            claims: list[VerifiedClaim] = []
            for raw_c in raw_item.get("claims", []):
                if not isinstance(raw_c, dict):
                    continue
                stmt = str(raw_c.get("statement") or "").strip()
                urls = _resolve_ids(raw_c.get("source_ids")) or [page.final_url]
                if stmt:
                    claims.append(
                        VerifiedClaim(
                            statement=stmt,
                            source_urls=urls,
                            source_dates=[_source_date_label(page)],
                        )
                    )

            attrs = (
                {
                    str(k): str(v)
                    for k, v in (raw_item.get("comparison_attributes") or {}).items()
                    if str(k).strip() and str(v).strip()
                }
                if isinstance(raw_item.get("comparison_attributes"), dict)
                else {}
            )

            offer = _extract_best_offer(page) if intent == IntentType.OFFERS else None
            missing_fields = self._check_budget_missing(offer, max_budget, budget_curr)

            results.append(
                ResultItem(
                    title=page.title or page.domain,
                    url=page.final_url,
                    domain=page.domain,
                    source_tier=page.source_tier,
                    published_at=page.metadata.published_at,
                    published_at_raw=page.metadata.published_at_raw,
                    fetched_at=page.fetched_at,
                    summary=str(
                        raw_item.get("summary") or _build_page_snippet(page, intent=intent)
                    ).strip(),
                    claims=claims,
                    offer=offer,
                    job=_extract_best_job(page) if intent == IntentType.JOBS else None,
                    comparison_attributes=attrs,
                    used_vision=page.visual_analysis is not None,
                    missing_fields=missing_fields,
                )
            )

        for page in verified_pages:
            if page.final_url in used_pages:
                continue
            results.append(
                self._page_to_result_item(
                    page,
                    intent=intent,
                    max_budget=max_budget,
                    budget_curr=budget_curr,
                )
            )

        if intent == IntentType.OFFERS and max_budget is not None:
            results = self._sort_offers_by_budget(results, max_budget=max_budget)

        merged_contradictions = list(contradictions)
        for raw_con in data.get("contradictions", []):
            if not isinstance(raw_con, dict):
                continue
            topic = str(raw_con.get("topic") or "").strip()
            positions = [
                str(p).strip()
                for p in raw_con.get("positions", [])
                if isinstance(p, str) and p.strip()
            ]
            urls = _resolve_ids(raw_con.get("source_ids"))
            if topic and len(positions) >= 2 and urls:
                merged_contradictions.append(
                    ContradictionNote(topic=topic, positions=positions, source_urls=urls)
                )

        brief_summary = str(data.get("brief_summary") or "").strip()
        if not brief_summary:
            brief_summary = (
                f"Se analizaron {len(verified_pages)} página(s) verificada(s) para '{question}'."
            )

        return AgentReport(
            question=question,
            intent=intent,
            search_provider=search_provider_name,
            iterations_run=iterations_run,
            executed_queries=executed_queries,
            brief_summary=brief_summary,
            summary_claims=summary_claims,
            results=results,
            verification=VerificationNote(
                unverified_or_blocked=list(dict.fromkeys([*extra_unverified, *self.warnings])),
                gaps_remaining=gaps,
                contradictions=merged_contradictions,
            ),
        )

    def _check_budget_missing(
        self,
        offer: StructuredOfferData | None,
        max_budget: float | None,
        budget_curr: str | None,
    ) -> list[str]:
        if offer is None or max_budget is None or not offer.price:
            return []
        expected_curr = (budget_curr or "EUR").upper()
        if offer.currency and offer.currency.upper() != expected_curr:
            return [f"moneda distinta al presupuesto ({offer.currency} frente a {expected_curr})"]
        amount = parse_price_amount(offer.price)
        if amount is not None and amount > max_budget:
            return [f"supera el presupuesto indicado de {int(max_budget)} {expected_curr}"]
        return []

    def _sort_offers_by_budget(
        self,
        results: list[ResultItem],
        *,
        max_budget: float,
    ) -> list[ResultItem]:
        def _rank(item: ResultItem) -> tuple[int, float]:
            price_val = parse_price_amount(item.offer.price) if item.offer else None
            if price_val is None:
                return (2, 0.0)
            if price_val <= max_budget:
                return (0, price_val)
            return (1, price_val)

        return sorted(results, key=_rank)

    def _page_to_result_item(
        self,
        page: FetchedPage,
        *,
        intent: IntentType,
        max_budget: float | None = None,
        budget_curr: str | None = None,
    ) -> ResultItem:
        snippet = _build_page_snippet(page, intent=intent)
        date_label = _source_date_label(page)
        claims: list[VerifiedClaim] = []
        if snippet:
            claims.append(
                VerifiedClaim(
                    statement=snippet,
                    source_urls=[page.final_url],
                    source_dates=[date_label],
                )
            )
        if page.visual_analysis:
            for fact in page.visual_analysis.finding.extracted_facts[:3]:
                if fact.strip():
                    claims.append(
                        VerifiedClaim(
                            statement=f"[Visión] {fact.strip()}",
                            source_urls=[page.final_url],
                            source_dates=[date_label],
                        )
                    )

        offer = _extract_best_offer(page) if intent == IntentType.OFFERS else None
        missing_fields = self._check_budget_missing(offer, max_budget, budget_curr)

        return ResultItem(
            title=page.title or page.domain,
            url=page.final_url,
            domain=page.domain,
            source_tier=page.source_tier,
            published_at=page.metadata.published_at,
            published_at_raw=page.metadata.published_at_raw,
            fetched_at=page.fetched_at,
            summary=snippet or f"Página leída en {page.domain}.",
            claims=claims,
            offer=offer,
            job=_extract_best_job(page) if intent == IntentType.JOBS else None,
            used_vision=page.visual_analysis is not None,
            missing_fields=missing_fields,
        )

    def _synthesize_extractive(
        self,
        *,
        question: str,
        intent: IntentType,
        search_provider_name: str,
        iterations_run: int,
        executed_queries: list[str],
        verified_pages: list[FetchedPage],
        gaps: list[str],
        contradictions: list[ContradictionNote],
        extra_unverified: list[str],
    ) -> AgentReport:
        max_budget, budget_curr = (
            extract_budget_constraint(question) if intent == IntentType.OFFERS else (None, None)
        )
        results = [
            self._page_to_result_item(
                page,
                intent=intent,
                max_budget=max_budget,
                budget_curr=budget_curr,
            )
            for page in verified_pages
        ]
        if intent == IntentType.OFFERS and max_budget is not None:
            results = self._sort_offers_by_budget(results, max_budget=max_budget)

        summary_claims = [
            VerifiedClaim(
                statement=item.summary,
                source_urls=[item.url],
                source_dates=[
                    item.published_at_raw or f"consultada {item.fetched_at.strftime('%Y-%m-%d')}"
                ],
            )
            for item in results[:3]
            if item.summary.strip()
        ]
        if not results:
            brief = (
                "No se encontraron ofertas o fuentes válidas vigentes que cumplan los requisitos "
                "en las páginas abiertas."
            )
        elif intent == IntentType.OFFERS and max_budget is not None:
            within = [
                r
                for r in results
                if r.offer
                and r.offer.price
                and (parse_price_amount(r.offer.price) or float("inf")) <= max_budget
            ]
            if within:
                brief = (
                    f"Se verificaron {len(within)} oferta(s) dentro del presupuesto de "
                    f"{int(max_budget)} {budget_curr or 'EUR'} "
                    f"(de {len(results)} tienda(s) leída(s))."
                )
            else:
                brief = (
                    f"Se leyeron {len(results)} página(s) de tienda, pero ninguna mostró un precio "
                    f"verificado dentro de {int(max_budget)} {budget_curr or 'EUR'}."
                )
        else:
            brief = (
                f"Se consultaron y verificaron {len(results)} fuente(s) web reales para "
                f"'{question}'."
            )

        return AgentReport(
            question=question,
            intent=intent,
            search_provider=search_provider_name,
            iterations_run=iterations_run,
            executed_queries=executed_queries,
            brief_summary=brief,
            summary_claims=summary_claims,
            results=results,
            verification=VerificationNote(
                unverified_or_blocked=list(dict.fromkeys([*extra_unverified, *self.warnings])),
                gaps_remaining=gaps,
                contradictions=contradictions,
            ),
        )
