"""Orquestador iterativo completo: búsqueda -> lectura Playwright -> visión -> lagunas -> citas."""

from __future__ import annotations

from collections.abc import Sequence
from types import TracebackType

from agente_buscador.agent.llm import TextLLMClient, create_optional_llm_client
from agente_buscador.agent.planner import QueryPlanner, page_has_offer_price
from agente_buscador.agent.synthesizer import ReportSynthesizer
from agente_buscador.browser.navigator import WebNavigator
from agente_buscador.config import SearchProviderName, Settings
from agente_buscador.models import (
    AgentReport,
    ContradictionNote,
    FetchedPage,
    IntentType,
    SearchResult,
    SourceTier,
    VisionAnalysisError,
)
from agente_buscador.search.base import SearchProvider
from agente_buscador.search.factory import create_search_provider
from agente_buscador.utils.urls import (
    classify_source_tier,
    is_direct_product_url,
    is_listing_or_search_url,
)
from agente_buscador.verification.checker import CitationVerifier
from agente_buscador.verification.ledger import EvidenceLedger
from agente_buscador.vision.base import VisionAnalyzer
from agente_buscador.vision.providers import create_optional_vision_analyzer

_PRIORITY_BY_INTENT: dict[IntentType, dict[SourceTier, int]] = {
    IntentType.RESEARCH: {
        SourceTier.PRIMARY: 0,
        SourceTier.OFFICIAL: 1,
        SourceTier.UNKNOWN: 2,
        SourceTier.SECONDARY: 3,
        SourceTier.AGGREGATOR: 4,
    },
    IntentType.LOCATE: {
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
    IntentType.OFFERS: {
        SourceTier.OFFICIAL: 0,
        SourceTier.PRIMARY: 1,
        SourceTier.UNKNOWN: 2,
        SourceTier.AGGREGATOR: 3,
        SourceTier.SECONDARY: 4,
    },
}


def select_candidate_urls(
    candidates: Sequence[SearchResult],
    *,
    intent: IntentType,
    limit: int,
    extra_urls: Sequence[str] = (),
) -> list[str]:
    """Prioriza URLs no visitadas por fiabilidad, ficha directa, frescura y diversidad."""
    tier_ranks = _PRIORITY_BY_INTENT.get(
        intent,
        {
            SourceTier.PRIMARY: 0,
            SourceTier.OFFICIAL: 1,
            SourceTier.UNKNOWN: 2,
            SourceTier.SECONDARY: 3,
            SourceTier.AGGREGATOR: 4,
        },
    )

    def _offer_page_rank(url: str) -> int:
        if intent != IntentType.OFFERS:
            return 0
        if is_direct_product_url(url):
            return 0
        if is_listing_or_search_url(url):
            return 2
        return 1

    ordered = sorted(
        candidates,
        key=lambda item: (
            tier_ranks.get(classify_source_tier(item.canonical_url, intent), 99),
            _offer_page_rank(item.url),
            -(item.published_at.timestamp() if item.published_at else 0.0),
            -(item.score if item.score is not None else 0.0),
        ),
    )

    ordered_extra = sorted(extra_urls, key=_offer_page_rank)

    selected: list[str] = []
    seen_urls: set[str] = set()
    domain_counts: dict[str, int] = {}

    for raw_url in ordered_extra:
        if raw_url not in seen_urls and len(selected) < limit:
            seen_urls.add(raw_url)
            selected.append(raw_url)

    for item in ordered:
        if len(selected) >= limit:
            break
        if item.url in seen_urls or domain_counts.get(item.domain, 0) >= 1:
            continue
        seen_urls.add(item.url)
        domain_counts[item.domain] = 1
        selected.append(item.url)

    for item in ordered:
        if len(selected) >= limit:
            break
        if item.url in seen_urls:
            continue
        seen_urls.add(item.url)
        selected.append(item.url)

    return selected


class SearchAgent:
    """Agente iterativo de búsqueda web, navegación, visión y citas verificadas."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        search_provider: SearchProvider | None = None,
        search_provider_name: SearchProviderName | None = None,
        navigator: WebNavigator | None = None,
        vision_analyzer: VisionAnalyzer | None = None,
        llm_client: TextLLMClient | None = None,
        enable_optional_models: bool = True,
    ) -> None:
        self._settings = settings or Settings()
        self._owns_search = search_provider is None
        self._search_provider = search_provider or create_search_provider(
            self._settings,
            provider_name=search_provider_name,
        )
        self._owns_navigator = navigator is None
        self._navigator = navigator or WebNavigator(self._settings)

        if vision_analyzer is not None:
            self._owns_vision = False
            self._vision: VisionAnalyzer | None = vision_analyzer
        elif enable_optional_models:
            self._owns_vision = True
            self._vision = create_optional_vision_analyzer(self._settings)
        else:
            self._owns_vision = False
            self._vision = None

        if llm_client is not None:
            self._owns_llm = False
            self._llm: TextLLMClient | None = llm_client
        elif enable_optional_models:
            self._owns_llm = True
            self._llm = create_optional_llm_client(self._settings)
        else:
            self._owns_llm = False
            self._llm = None

        self._planner = QueryPlanner(self._settings, llm_client=self._llm)
        self._synthesizer = ReportSynthesizer(
            llm_client=self._llm,
            verifier=CitationVerifier(),
        )

    async def __aenter__(self) -> SearchAgent:
        await self._navigator.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Libera recursos propios (navegador, clientes HTTP)."""
        if self._owns_navigator:
            await self._navigator.aclose()
        if self._owns_search:
            await self._search_provider.aclose()
        if self._owns_vision and self._vision is not None:
            await self._vision.aclose()
        if self._owns_llm and self._llm is not None:
            await self._llm.aclose()

    async def run(
        self,
        question: str,
        *,
        intent: IntentType = IntentType.AUTO,
        max_iterations: int | None = None,
        max_pages_per_iteration: int | None = None,
        use_vision: bool = True,
    ) -> AgentReport:
        """Ejecuta el ciclo iterativo completo hasta cubrir la pregunta o agotar presupuesto."""
        iterations_budget = max_iterations or self._settings.max_iterations
        pages_budget = max_pages_per_iteration or self._settings.max_pages_per_iteration

        ledger = EvidenceLedger()
        executed_queries: list[str] = []
        pending_pool: list[SearchResult] = []
        pending_direct_urls: list[str] = []
        all_contradictions: list[ContradictionNote] = []
        last_gaps: list[str] = []
        runtime_warnings: list[str] = []

        plan = await self._planner.plan_initial(question, intent=intent)
        resolved_intent = plan.intent
        current_queries = plan.queries
        iterations_run = 0

        for iteration in range(1, iterations_budget + 1):
            iterations_run = iteration
            if current_queries:
                executed_queries.extend(q.query for q in current_queries)
                _, merged_results = await self._search_provider.search_and_merge(current_queries)
                pending_pool.extend(merged_results)

            unvisited = ledger.get_unvisited_candidates(pending_pool)
            target_urls = select_candidate_urls(
                unvisited,
                intent=resolved_intent,
                limit=pages_budget,
                extra_urls=pending_direct_urls,
            )
            pending_direct_urls = []

            if target_urls:
                opened_pages = await self._navigator.open_many(
                    target_urls,
                    intent=resolved_intent,
                    max_concurrency=self._settings.browser_max_concurrency,
                )
                if use_vision and self._vision is not None:
                    analyzed_pages: list[FetchedPage] = []
                    for page in opened_pages:
                        force_visual = (
                            resolved_intent == IntentType.OFFERS
                            and page.is_readable
                            and not page_has_offer_price(page)
                        )
                        if page.screenshot_path and (page.needs_visual_analysis or force_visual):
                            try:
                                page = await self._vision.analyze_page(
                                    page,
                                    question=question,
                                    intent=resolved_intent,
                                    force=force_visual,
                                )
                            except VisionAnalysisError as exc:
                                summary_err = " ".join(str(exc).split())[:160]
                                warn = (
                                    f"Análisis visual ({exc.provider}) no disponible: {summary_err}"
                                )
                                if warn not in runtime_warnings:
                                    runtime_warnings.append(warn)
                        analyzed_pages.append(page)
                    opened_pages = analyzed_pages

                ledger.record_pages(opened_pages)

            assessment = await self._planner.assess_gaps(
                question=question,
                intent=resolved_intent,
                ledger=ledger,
                executed_queries=executed_queries,
                iteration=iteration,
                max_iterations=iterations_budget,
            )
            last_gaps = assessment.gaps
            for note in assessment.contradictions:
                if note not in all_contradictions:
                    all_contradictions.append(note)

            if assessment.is_covered:
                break

            current_queries = assessment.follow_up_queries
            pending_direct_urls = assessment.follow_up_urls
            remaining_unvisited = ledger.get_unvisited_candidates(pending_pool)
            if not current_queries and not pending_direct_urls and not remaining_unvisited:
                break

        for warn in self._planner.warnings:
            if warn not in runtime_warnings:
                runtime_warnings.append(warn)

        return await self._synthesizer.synthesize(
            question=question,
            intent=resolved_intent,
            search_provider_name=self._search_provider.provider_name,
            iterations_run=iterations_run,
            executed_queries=executed_queries,
            ledger=ledger,
            gaps=last_gaps,
            contradictions=all_contradictions,
            runtime_warnings=runtime_warnings,
        )
