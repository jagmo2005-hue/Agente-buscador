"""Tests de la Fase 4: citas obligatorias, bloqueo de URLs inventadas y formatos."""

from __future__ import annotations

from datetime import UTC, datetime

import httpx

from agente_buscador.agent.llm import GeminiLLMClient
from agente_buscador.agent.synthesizer import ReportSynthesizer
from agente_buscador.models import (
    AgentReport,
    ContradictionNote,
    ExtractedMetadata,
    FetchedPage,
    IntentType,
    PageStatus,
    ResultItem,
    SourceTier,
    StructuredJobData,
    StructuredOfferData,
    VerificationNote,
    VerifiedClaim,
)
from agente_buscador.verification.checker import CitationVerifier, validate_report_links
from agente_buscador.verification.formatter import format_report_json, format_report_markdown
from agente_buscador.verification.ledger import EvidenceLedger


def _make_readable_page(
    url: str,
    *,
    title: str = "Página verificada",
    text: str = "Contenido suficientemente largo leído en la web.",
    tier: SourceTier = SourceTier.UNKNOWN,
    published_at: datetime | None = None,
    offers: list[StructuredOfferData] | None = None,
    jobs: list[StructuredJobData] | None = None,
) -> FetchedPage:
    return FetchedPage(
        requested_url=url,
        final_url=url,
        canonical_url=url,
        domain=url.split("/")[2],
        status=PageStatus.OK,
        http_status=200,
        title=title,
        text=text,
        text_length=len(text),
        source_tier=tier,
        metadata=ExtractedMetadata(
            title=title,
            published_at=published_at,
            offers=offers or [],
            jobs=jobs or [],
        ),
    )


def test_ledger_only_verifies_readable_opened_pages() -> None:
    ledger = EvidenceLedger()
    ok_page = _make_readable_page("https://oficial.example/docs")
    blocked_page = FetchedPage(
        requested_url="https://bloqueado.example/item",
        final_url="https://bloqueado.example/item",
        canonical_url="https://bloqueado.example/item",
        domain="bloqueado.example",
        status=PageStatus.BLOCKED,
        http_status=403,
        blocked_reason="HTTP 403",
    )
    empty_page = FetchedPage(
        requested_url="https://vacio.example",
        final_url="https://vacio.example",
        canonical_url="https://vacio.example",
        domain="vacio.example",
        status=PageStatus.EMPTY,
        http_status=200,
        text="",
    )

    ledger.record_pages([ok_page, blocked_page, empty_page])

    assert ledger.is_verified_url("https://oficial.example/docs")
    assert not ledger.is_verified_url("https://bloqueado.example/item")
    assert not ledger.is_verified_url("https://vacio.example")
    assert not ledger.is_verified_url("https://inventado.example/nunca-abierto")
    assert len(ledger.get_failed_or_blocked()) == 2


def test_citation_verifier_strips_invented_and_unvisited_urls() -> None:
    ledger = EvidenceLedger()
    real_url = "https://tienda.example/monitor-oled"
    ledger.record_page(
        _make_readable_page(
            real_url,
            title="Monitor OLED 27",
            offers=[
                StructuredOfferData(
                    product_name="Monitor OLED 27",
                    price="599.00",
                    currency="EUR",
                    store="Tienda Directa",
                    direct_url=real_url,
                )
            ],
        )
    )
    ledger.record_page(
        FetchedPage(
            requested_url="https://blocked.example/oferta",
            final_url="https://blocked.example/oferta",
            canonical_url="https://blocked.example/oferta",
            domain="blocked.example",
            status=PageStatus.BLOCKED,
            blocked_reason="CAPTCHA",
        )
    )

    draft = AgentReport(
        question="Mejor oferta monitor OLED",
        intent=IntentType.OFFERS,
        search_provider="tavily",
        brief_summary="Monitor OLED por 599 EUR.",
        summary_claims=[
            VerifiedClaim(
                statement="Precio 599 EUR en Tienda Directa.",
                source_urls=[real_url, "https://inventado.example/alucinacion"],
            ),
            VerifiedClaim(
                statement="Afirmación falsa sin fuente real.",
                source_urls=["https://no-abierta.example/snippet"],
            ),
        ],
        results=[
            ResultItem(
                title="Monitor OLED 27",
                url=real_url,
                domain="tienda.example",
                summary="Oferta en Tienda Directa a 599.00 EUR.",
                claims=[
                    VerifiedClaim(
                        statement="Precio verificado 599.00 EUR",
                        source_urls=[real_url],
                    ),
                    VerifiedClaim(
                        statement="Dato inventado",
                        source_urls=["https://inventado-2.example/falso"],
                    ),
                ],
                offer=StructuredOfferData(
                    product_name="Monitor OLED 27",
                    price="599.00",
                    currency="EUR",
                    store="Tienda Directa",
                    direct_url="https://inventado-tienda.example/fake",
                ),
            ),
            ResultItem(
                title="Resultado inventado",
                url="https://alucinacion-total.example/x",
                domain="alucinacion-total.example",
                summary="Este resultado no fue abierto.",
            ),
        ],
    )

    verified = CitationVerifier().verify_and_sanitize(draft, ledger)

    assert validate_report_links(verified, ledger) == []
    assert len(verified.results) == 1
    assert verified.results[0].url == real_url
    assert verified.results[0].offer is not None
    assert verified.results[0].offer.direct_url == real_url
    assert len(verified.results[0].claims) == 1
    assert len(verified.summary_claims) == 1
    assert verified.summary_claims[0].source_urls == [real_url]

    rejected = set(verified.verification.rejected_unvisited_urls)
    assert "https://inventado.example/alucinacion" in rejected
    assert "https://no-abierta.example/snippet" in rejected
    assert "https://alucinacion-total.example/x" in rejected
    assert "https://inventado-tienda.example/fake" in rejected
    assert any(
        "https://blocked.example/oferta" in note
        for note in verified.verification.unverified_or_blocked
    )


def test_research_prioritizes_primary_sources_and_formats_contradictions() -> None:
    ledger = EvidenceLedger()
    blog_url = "https://medium.com/opinion/baterias"
    arxiv_url = "https://arxiv.org/abs/2601.12345"

    ledger.record_pages(
        [
            _make_readable_page(
                blog_url,
                title="Blog opinión sobre baterías",
                tier=SourceTier.SECONDARY,
                published_at=datetime(2026, 10, 1, tzinfo=UTC),
            ),
            _make_readable_page(
                arxiv_url,
                title="Estudio primario sobre baterías",
                tier=SourceTier.PRIMARY,
                published_at=datetime(2026, 11, 15, tzinfo=UTC),
            ),
        ]
    )

    draft = AgentReport(
        question="Investigación sobre densidad energética",
        intent=IntentType.RESEARCH,
        search_provider="brave",
        brief_summary="Comparación de fuentes sobre densidad energética.",
        results=[
            ResultItem(
                title="Blog opinión sobre baterías",
                url=blog_url,
                domain="medium.com",
                source_tier=SourceTier.SECONDARY,
                published_at=datetime(2026, 10, 1, tzinfo=UTC),
                summary="El blog indica 350 Wh/kg.",
                claims=[VerifiedClaim(statement="350 Wh/kg según blog", source_urls=[blog_url])],
            ),
            ResultItem(
                title="Estudio primario sobre baterías",
                url=arxiv_url,
                domain="arxiv.org",
                source_tier=SourceTier.PRIMARY,
                published_at=datetime(2026, 11, 15, tzinfo=UTC),
                summary="El paper reporta 420 Wh/kg en laboratorio.",
                claims=[VerifiedClaim(statement="420 Wh/kg en paper", source_urls=[arxiv_url])],
            ),
        ],
        verification=VerificationNote(
            contradictions=[
                ContradictionNote(
                    topic="Densidad energética reportada",
                    positions=["420 Wh/kg (arxiv.org)", "350 Wh/kg (medium.com)"],
                    source_urls=[arxiv_url, blog_url],
                )
            ]
        ),
    )

    verified = CitationVerifier().verify_and_sanitize(draft, ledger)
    assert validate_report_links(verified, ledger) == []
    # Fuente primaria primero en investigación
    assert verified.results[0].url == arxiv_url
    assert verified.results[0].source_tier == SourceTier.PRIMARY

    markdown = format_report_markdown(verified)
    assert "## Resumen breve" in markdown
    assert "## Resultados verificados" in markdown
    assert "## Nota de verificación" in markdown
    assert "Contradicciones detectadas entre fuentes" in markdown
    assert arxiv_url in markdown

    json_out = format_report_json(verified)
    assert arxiv_url in json_out


def test_jobs_and_empty_evidence_report_missing_fields_honestly() -> None:
    ledger = EvidenceLedger()
    job_url = "https://boards.greenhouse.io/acme/jobs/10"
    ledger.record_page(
        _make_readable_page(
            job_url,
            title="Python Engineer",
            tier=SourceTier.OFFICIAL,
            jobs=[
                StructuredJobData(
                    title="Python Engineer",
                    company="Acme",
                    location=None,
                    original_url=job_url,
                )
            ],
        )
    )

    job_report = CitationVerifier().verify_and_sanitize(
        AgentReport(
            question="Empleo Python",
            intent=IntentType.JOBS,
            search_provider="tavily",
            brief_summary="Vacante encontrada en Acme.",
            results=[
                ResultItem(
                    title="Python Engineer",
                    url=job_url,
                    domain="boards.greenhouse.io",
                    source_tier=SourceTier.OFFICIAL,
                    summary="Puesto en Acme.",
                    job=StructuredJobData(
                        title="Python Engineer",
                        company="Acme",
                        location=None,
                        original_url=job_url,
                    ),
                )
            ],
        ),
        ledger,
    )
    assert validate_report_links(job_report, ledger) == []
    missing = job_report.results[0].missing_fields
    assert any("ubicación" in m for m in missing)
    assert any("fecha de publicación" in m for m in missing)

    empty_report = CitationVerifier().verify_and_sanitize(
        AgentReport(
            question="Dato inexistente",
            intent=IntentType.GENERAL,
            search_provider="tavily",
            brief_summary="Texto que debería sustituirse",
            results=[],
        ),
        EvidenceLedger(),
    )
    assert empty_report.verification.verified_count == 0
    assert "No se pudieron verificar fuentes web legibles" in empty_report.brief_summary


def test_inline_url_redaction_and_comparison_table() -> None:
    ledger = EvidenceLedger()
    pg_url = "https://www.postgresql.org/about/"
    duck_url = "https://duckdb.org/why_duckdb"
    ledger.record_pages(
        [
            _make_readable_page(pg_url, title="PostgreSQL", tier=SourceTier.OFFICIAL),
            _make_readable_page(duck_url, title="DuckDB", tier=SourceTier.OFFICIAL),
        ]
    )

    draft = AgentReport(
        question="PostgreSQL vs DuckDB",
        intent=IntentType.COMPARISON,
        search_provider="tavily",
        brief_summary=(
            "Comparamos PostgreSQL frente a DuckDB; ver también https://inventado.example/blog."
        ),
        results=[
            ResultItem(
                title="PostgreSQL",
                url=pg_url,
                domain="postgresql.org",
                source_tier=SourceTier.OFFICIAL,
                summary="Motor OLTP robusto (más en https://falso.example/pg).",
                claims=[
                    VerifiedClaim(
                        statement="Soporta concurrencia transaccional.",
                        source_urls=[pg_url],
                    )
                ],
                comparison_attributes={"Enfoque": "OLTP", "Licencia": "PostgreSQL"},
            ),
            ResultItem(
                title="DuckDB",
                url=duck_url,
                domain="duckdb.org",
                source_tier=SourceTier.OFFICIAL,
                summary="Motor OLAP embebido.",
                claims=[
                    VerifiedClaim(
                        statement="Ejecución columnar en proceso.",
                        source_urls=[duck_url],
                    )
                ],
                comparison_attributes={"Enfoque": "OLAP embebido", "Licencia": "MIT"},
            ),
        ],
    )

    verified = CitationVerifier().verify_and_sanitize(draft, ledger)
    assert validate_report_links(verified, ledger) == []
    assert "https://inventado.example/blog" not in verified.brief_summary
    assert "[enlace no verificado eliminado]" in verified.brief_summary
    assert "https://falso.example/pg" not in verified.results[0].summary
    assert "https://inventado.example/blog" in verified.verification.rejected_unvisited_urls
    assert "https://falso.example/pg" in verified.verification.rejected_unvisited_urls

    markdown = format_report_markdown(verified)
    assert "| Fuente | Enfoque | Licencia | Enlace |" in markdown
    assert (
        "| PostgreSQL | OLTP | PostgreSQL | [ver fuente](https://www.postgresql.org/about/) |"
        in markdown
    )


async def test_offers_filtering_budget_sorting_and_llm_error_visibility() -> None:
    ledger = EvidenceLedger()
    insta_url = "https://www.instagram.com/p/Df1WWE-lRs9"
    old_url = "https://computerhoy.20minutos.es/recomendados/oferta-2016"
    expensive_url = "https://www.lenovo.com/es/es/p/workstation-1449"
    cheap_url = "https://www.pccomponentes.com/lenovo-ideapad-649"

    ledger.record_pages(
        [
            _make_readable_page(
                insta_url,
                title="Instagram",
                tier=SourceTier.SECONDARY,
                published_at=datetime(2026, 11, 20, tzinfo=UTC),
            ),
            _make_readable_page(
                old_url,
                title="Oferta vieja 2016",
                tier=SourceTier.SECONDARY,
                published_at=datetime(2016, 11, 25, tzinfo=UTC),
            ),
            _make_readable_page(
                expensive_url,
                title="Workstation Pro",
                tier=SourceTier.OFFICIAL,
                text="Intel Core Ultra 7 | 32GB RAM | 1TB SSD | 1449.00 EUR",
                offers=[
                    StructuredOfferData(
                        product_name="Workstation Pro",
                        price="1449.00",
                        currency="EUR",
                        store="Lenovo",
                        direct_url=expensive_url,
                    )
                ],
            ),
            _make_readable_page(
                cheap_url,
                title="Lenovo IdeaPad Slim",
                tier=SourceTier.OFFICIAL,
                text="AMD Ryzen 7 7735HS | 16GB RAM | 512GB SSD | Batería 65Wh | 649.00 EUR",
                offers=[
                    StructuredOfferData(
                        product_name="Lenovo IdeaPad Slim",
                        price="649.00",
                        currency="EUR",
                        store="PcComponentes",
                        direct_url=cheap_url,
                    )
                ],
            ),
        ]
    )

    def failing_gemini(request: httpx.Request) -> httpx.Response:
        return httpx.Response(402, json={"error": {"code": 402, "message": "credits depleted"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_gemini)) as client:
        llm = GeminiLLMClient("gem-key", client=client)
        synth = ReportSynthesizer(llm_client=llm)
        report = await synth.synthesize(
            question="Oferta portátil SolidWorks por 700€ o menos",
            intent=IntentType.OFFERS,
            search_provider_name="tavily",
            iterations_run=2,
            executed_queries=["portátil 16GB SSD oferta 700 EUR"],
            ledger=ledger,
            gaps=[],
            contradictions=[],
        )

    assert validate_report_links(report, ledger) == []
    # Social y artículos de 2016 quedan descartados de results
    result_urls = [item.url for item in report.results]
    assert result_urls == [cheap_url, expensive_url]
    assert report.results[0].offer is not None
    assert report.results[0].offer.price == "649.00"
    assert "supera el presupuesto" in " ".join(report.results[1].missing_fields)
    assert any("HTTP 402" in note for note in report.verification.unverified_or_blocked)
    assert any(insta_url in note for note in report.verification.unverified_or_blocked)
    assert any(old_url in note for note in report.verification.unverified_or_blocked)
