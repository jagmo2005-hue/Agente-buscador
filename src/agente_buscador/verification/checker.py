"""Verificador estricto de citas, enlaces reales y reglas obligatorias por dominio."""

from __future__ import annotations

import re

from agente_buscador.models import (
    AgentReport,
    IntentType,
    ResultItem,
    SourceTier,
    VerifiedClaim,
)
from agente_buscador.utils.urls import canonicalize_url, is_valid_http_url
from agente_buscador.verification.ledger import EvidenceLedger

_INLINE_URL_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
_TRAILING_PUNCT = ".,;:!?)]}>'\""


def _extract_inline_urls(text: str) -> list[str]:
    return [match.group(0).rstrip(_TRAILING_PUNCT) for match in _INLINE_URL_RE.finditer(text)]


def _format_source_date(item: ResultItem) -> str:
    if item.published_at is not None:
        return item.published_at.strftime("%Y-%m-%d")
    if item.published_at_raw:
        return item.published_at_raw
    return f"consultada {item.fetched_at.strftime('%Y-%m-%d')}"


class CitationVerifier:
    """Valida y sanea un informe garantizando enlaces reales y reglas por intención."""

    def verify_and_sanitize(
        self,
        report: AgentReport,
        ledger: EvidenceLedger,
    ) -> AgentReport:
        """Filtra URLs no verificadas, valida campos por modo y genera VerificationNote."""
        rejected_urls: list[str] = list(report.verification.rejected_unvisited_urls)

        def _record_rejected(url: str) -> None:
            if url and url not in rejected_urls:
                rejected_urls.append(url)

        def _sanitize_inline_text(text: str) -> str:
            if not text:
                return text

            def _replace(match: re.Match[str]) -> str:
                raw_token = match.group(0)
                cleaned = raw_token.rstrip(_TRAILING_PUNCT)
                suffix = raw_token[len(cleaned) :]
                resolved = ledger.resolve_verified_url(cleaned)
                if resolved is not None:
                    return f"{resolved}{suffix}"
                _record_rejected(cleaned)
                return f"[enlace no verificado eliminado]{suffix}"

            return _INLINE_URL_RE.sub(_replace, text)

        def _filter_urls(urls: list[str]) -> list[str]:
            valid: list[str] = []
            seen: set[str] = set()
            for raw_url in urls:
                resolved = ledger.resolve_verified_url(raw_url)
                if resolved is None:
                    _record_rejected(raw_url)
                    continue
                canon = canonicalize_url(resolved)
                if canon not in seen:
                    seen.add(canon)
                    valid.append(resolved)
            return valid

        verified_results: list[ResultItem] = []
        gaps: list[str] = list(report.verification.gaps_remaining)

        for item in report.results:
            resolved_primary = ledger.resolve_verified_url(item.url)
            if resolved_primary is None:
                _record_rejected(item.url)
                continue

            page = ledger.get_page(resolved_primary)
            assert page is not None

            clean_summary = _sanitize_inline_text(item.summary.strip())

            sanitized_claims: list[VerifiedClaim] = []
            for claim in item.claims:
                valid_sources = _filter_urls(claim.source_urls)
                if not valid_sources:
                    continue
                dates = claim.source_dates or [_format_source_date(item)]
                sanitized_claims.append(
                    claim.model_copy(
                        update={
                            "statement": _sanitize_inline_text(claim.statement),
                            "source_urls": valid_sources,
                            "source_dates": dates,
                        }
                    )
                )

            if not sanitized_claims and clean_summary:
                sanitized_claims = [
                    VerifiedClaim(
                        statement=clean_summary,
                        source_urls=[resolved_primary],
                        source_dates=[_format_source_date(item)],
                    )
                ]

            offer = item.offer
            if offer and offer.direct_url:
                resolved_offer_url = ledger.resolve_verified_url(offer.direct_url)
                if resolved_offer_url is None:
                    _record_rejected(offer.direct_url)
                    offer = offer.model_copy(update={"direct_url": resolved_primary})
                else:
                    offer = offer.model_copy(update={"direct_url": resolved_offer_url})

            job = item.job
            if job and job.original_url:
                resolved_job_url = ledger.resolve_verified_url(job.original_url)
                if resolved_job_url is None:
                    _record_rejected(job.original_url)
                    job = job.model_copy(update={"original_url": resolved_primary})
                else:
                    job = job.model_copy(update={"original_url": resolved_job_url})

            missing = list(item.missing_fields)
            if report.intent == IntentType.OFFERS:
                if offer is None or not offer.price:
                    msg = "precio no encontrado en la página leída"
                    if msg not in missing:
                        missing.append(msg)
                if offer is None or not offer.store:
                    msg = "tienda/vendedor no especificado explícitamente"
                    if msg not in missing:
                        missing.append(msg)
            elif report.intent == IntentType.JOBS:
                if job is None or not job.title:
                    msg = "título del puesto no estructurado"
                    if msg not in missing:
                        missing.append(msg)
                if job is None or not job.company:
                    msg = "empresa no identificada claramente"
                    if msg not in missing:
                        missing.append(msg)
                if job is None or not job.location:
                    msg = "ubicación no indicada en la oferta"
                    if msg not in missing:
                        missing.append(msg)
                if (
                    item.published_at is None
                    and not item.published_at_raw
                    and (job is None or (job.published_at is None and not job.published_at_raw))
                ):
                    msg = "fecha de publicación no indicada en la fuente"
                    if msg not in missing:
                        missing.append(msg)

            verified_results.append(
                item.model_copy(
                    update={
                        "url": resolved_primary,
                        "summary": clean_summary,
                        "claims": sanitized_claims,
                        "offer": offer,
                        "job": job,
                        "missing_fields": missing,
                        "used_vision": page.visual_analysis is not None,
                    }
                )
            )

        # Priorizar fuentes primarias/directas frente a agregadores o blogs según intención.
        tier_order_by_intent: dict[IntentType, dict[SourceTier, int]] = {
            IntentType.RESEARCH: {
                SourceTier.PRIMARY: 0,
                SourceTier.OFFICIAL: 1,
                SourceTier.UNKNOWN: 2,
                SourceTier.SECONDARY: 3,
                SourceTier.AGGREGATOR: 4,
            },
            IntentType.OFFERS: {
                SourceTier.OFFICIAL: 0,
                SourceTier.PRIMARY: 1,
                SourceTier.UNKNOWN: 2,
                SourceTier.SECONDARY: 3,
                SourceTier.AGGREGATOR: 4,
            },
            IntentType.JOBS: {
                SourceTier.OFFICIAL: 0,
                SourceTier.PRIMARY: 1,
                SourceTier.UNKNOWN: 2,
                SourceTier.AGGREGATOR: 3,
                SourceTier.SECONDARY: 4,
            },
        }
        if report.intent in tier_order_by_intent:
            order = tier_order_by_intent[report.intent]
            verified_results.sort(
                key=lambda it: (
                    order.get(it.source_tier, 99),
                    -(it.published_at.timestamp() if it.published_at else 0.0),
                )
            )

        sanitized_summary_claims: list[VerifiedClaim] = []
        for claim in report.summary_claims:
            valid_sources = _filter_urls(claim.source_urls)
            if valid_sources:
                sanitized_summary_claims.append(
                    claim.model_copy(
                        update={
                            "statement": _sanitize_inline_text(claim.statement),
                            "source_urls": valid_sources,
                        }
                    )
                )

        if not sanitized_summary_claims and verified_results:
            sanitized_summary_claims = [
                VerifiedClaim(
                    statement=res.summary,
                    source_urls=[res.url],
                    source_dates=[_format_source_date(res)],
                )
                for res in verified_results[:3]
                if res.summary.strip()
            ]

        verified_pages = ledger.get_verified_pages(report.intent)
        verified_urls = [page.final_url for page in verified_pages]
        vision_urls = [
            page.final_url for page in verified_pages if page.visual_analysis is not None
        ]

        unverified_notes = list(report.verification.unverified_or_blocked)
        for failed in ledger.get_failed_or_blocked():
            reason = failed.blocked_reason or failed.error or f"estado={failed.status.value}"
            entry = f"{failed.requested_url} ({reason})"
            if entry not in unverified_notes:
                unverified_notes.append(entry)

        brief_summary = _sanitize_inline_text(report.brief_summary.strip())
        if not verified_results:
            brief_summary = (
                "No se pudieron verificar fuentes web legibles que respondan a la consulta. "
                "No se han inventado ni completado datos sin respaldo directo."
            )
            no_sources_gap = "Ninguna URL candidateada pudo abrirse y leerse con contenido útil."
            if no_sources_gap not in gaps:
                gaps.append(no_sources_gap)

        for res in verified_results:
            for missing_field in res.missing_fields:
                gap_entry = f"{res.url}: {missing_field}"
                if gap_entry not in gaps:
                    gaps.append(gap_entry)

        return report.model_copy(
            update={
                "brief_summary": brief_summary,
                "summary_claims": sanitized_summary_claims,
                "results": verified_results,
                "verification": report.verification.model_copy(
                    update={
                        "verified_urls": verified_urls,
                        "verified_count": len(verified_urls),
                        "vision_analyzed_urls": vision_urls,
                        "unverified_or_blocked": unverified_notes,
                        "rejected_unvisited_urls": rejected_urls,
                        "gaps_remaining": gaps,
                    }
                ),
            }
        )


def validate_report_links(report: AgentReport, ledger: EvidenceLedger) -> list[str]:
    """Audita un AgentReport y devuelve una lista de infracciones (vacía si es válido)."""
    violations: list[str] = []

    for inline_url in _extract_inline_urls(report.brief_summary):
        if not is_valid_http_url(inline_url) or not ledger.is_verified_url(inline_url):
            violations.append(f"URL inline no verificada en brief_summary: {inline_url!r}")

    for claim in report.summary_claims:
        if not claim.source_urls:
            violations.append(f"Afirmación en resumen sin enlaces: {claim.statement!r}")
        for url in claim.source_urls:
            if not is_valid_http_url(url) or not ledger.is_verified_url(url):
                violations.append(f"URL no verificada en resumen: {url!r}")
        for inline_url in _extract_inline_urls(claim.statement):
            if not is_valid_http_url(inline_url) or not ledger.is_verified_url(inline_url):
                violations.append(f"URL inline no verificada en summary_claim: {inline_url!r}")

    for item in report.results:
        if not is_valid_http_url(item.url) or not ledger.is_verified_url(item.url):
            violations.append(f"URL principal de resultado no verificada: {item.url!r}")
        for inline_url in _extract_inline_urls(item.summary):
            if not is_valid_http_url(inline_url) or not ledger.is_verified_url(inline_url):
                violations.append(f"URL inline no verificada en resumen de ítem: {inline_url!r}")
        if not item.claims:
            violations.append(f"Resultado sin afirmaciones citadas: {item.url!r}")
        for claim in item.claims:
            if not claim.source_urls:
                violations.append(f"Afirmación sin enlace en resultado {item.url!r}")
            for url in claim.source_urls:
                if not is_valid_http_url(url) or not ledger.is_verified_url(url):
                    violations.append(f"URL no verificada en afirmación: {url!r}")
            for inline_url in _extract_inline_urls(claim.statement):
                if not is_valid_http_url(inline_url) or not ledger.is_verified_url(inline_url):
                    violations.append(f"URL inline no verificada en afirmación: {inline_url!r}")

        if (
            item.offer
            and item.offer.direct_url
            and not ledger.is_verified_url(item.offer.direct_url)
        ):
            violations.append(f"URL de oferta no verificada: {item.offer.direct_url!r}")
        if item.job and item.job.original_url and not ledger.is_verified_url(item.job.original_url):
            violations.append(f"URL de empleo no verificada: {item.job.original_url!r}")

    return violations
