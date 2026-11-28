"""Síntesis de informes verificados a partir de páginas realmente leídas."""

from __future__ import annotations

import re

from agente_buscador.agent.llm import TextLLMClient
from agente_buscador.models import (
    AgentReport,
    ContradictionNote,
    FetchedPage,
    IntentType,
    LLMProviderError,
    ResultItem,
    StructuredJobData,
    StructuredOfferData,
    VerificationNote,
    VerifiedClaim,
)
from agente_buscador.verification.checker import CitationVerifier
from agente_buscador.verification.ledger import EvidenceLedger

_INLINE_PRICE_RE = re.compile(
    r"(?P<num>\d{1,5}(?:[.,]\d{2})?)\s?(?P<curr>€|EUR|\$|USD|GBP)|"
    r"(?P<curr2>€|\$|EUR|USD|GBP)\s?(?P<num2>\d{1,5}(?:[.,]\d{2})?)",
    re.IGNORECASE,
)


def _extract_best_offer(page: FetchedPage) -> StructuredOfferData | None:
    if page.metadata.offers:
        first = page.metadata.offers[0]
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

    match = _INLINE_PRICE_RE.search(page.text)
    if match:
        price = match.group("num") or match.group("num2")
        curr = match.group("curr") or match.group("curr2")
        if curr == "€":
            curr = "EUR"
        elif curr == "$":
            curr = "USD"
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


def _build_page_snippet(page: FetchedPage, max_len: int = 260) -> str:
    if page.visual_analysis and page.visual_analysis.finding.summary:
        return page.visual_analysis.finding.summary.strip()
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
    ) -> AgentReport:
        """Genera un AgentReport verificado exclusivamente con páginas del EvidenceLedger."""
        verified_pages = ledger.get_verified_pages(intent)
        draft: AgentReport | None = None

        if self._llm is not None and verified_pages:
            draft = await self._synthesize_with_llm(
                question=question,
                intent=intent,
                search_provider_name=search_provider_name,
                iterations_run=iterations_run,
                executed_queries=executed_queries,
                verified_pages=verified_pages,
                gaps=gaps,
                contradictions=contradictions,
            )

        if draft is None:
            draft = self._synthesize_extractive(
                question=question,
                intent=intent,
                search_provider_name=search_provider_name,
                iterations_run=iterations_run,
                executed_queries=executed_queries,
                verified_pages=verified_pages,
                gaps=gaps,
                contradictions=contradictions,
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
        except (LLMProviderError, ValueError):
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
                    # Permitimos pasar URLs para que CitationVerifier las audite explícitamente
                    resolved.append(sid)
            return resolved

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

            results.append(
                ResultItem(
                    title=page.title or page.domain,
                    url=page.final_url,
                    domain=page.domain,
                    source_tier=page.source_tier,
                    published_at=page.metadata.published_at,
                    published_at_raw=page.metadata.published_at_raw,
                    fetched_at=page.fetched_at,
                    summary=str(raw_item.get("summary") or _build_page_snippet(page)).strip(),
                    claims=claims,
                    offer=_extract_best_offer(page) if intent == IntentType.OFFERS else None,
                    job=_extract_best_job(page) if intent == IntentType.JOBS else None,
                    comparison_attributes=attrs,
                    used_vision=page.visual_analysis is not None,
                )
            )

        # Asegura que páginas verificadas relevantes no se pierdan si el LLM omitió alguna
        for page in verified_pages:
            if page.final_url in used_pages:
                continue
            results.append(self._page_to_result_item(page, intent=intent))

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
                gaps_remaining=gaps,
                contradictions=merged_contradictions,
            ),
        )

    def _page_to_result_item(self, page: FetchedPage, *, intent: IntentType) -> ResultItem:
        snippet = _build_page_snippet(page)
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
            offer=_extract_best_offer(page) if intent == IntentType.OFFERS else None,
            job=_extract_best_job(page) if intent == IntentType.JOBS else None,
            used_vision=page.visual_analysis is not None,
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
    ) -> AgentReport:
        results = [self._page_to_result_item(page, intent=intent) for page in verified_pages]
        summary_claims = [
            VerifiedClaim(
                statement=item.summary,
                source_urls=[item.url],
                source_dates=[_source_date_label(verified_pages[idx])],
            )
            for idx, item in enumerate(results[:3])
            if item.summary.strip()
        ]
        brief = (
            f"Se consultaron y verificaron {len(results)} fuente(s) web reales para '{question}'."
            if results
            else "No se encontraron fuentes legibles verificadas."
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
                gaps_remaining=gaps,
                contradictions=contradictions,
            ),
        )
