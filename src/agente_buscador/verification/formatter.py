"""Formateo del informe final: resumen breve + resultados con enlaces + nota de verificación."""

from __future__ import annotations

from agente_buscador.models import AgentReport, IntentType, ResultItem


def _format_item_dates(item: ResultItem) -> str:
    pub = (
        item.published_at.strftime("%Y-%m-%d")
        if item.published_at is not None
        else (item.published_at_raw or "fecha de publicación no indicada")
    )
    fetched = item.fetched_at.strftime("%Y-%m-%d %H:%M UTC")
    return f"Publicación: {pub} | Consultada: {fetched}"


def format_report_markdown(report: AgentReport) -> str:
    """Renderiza el AgentReport en Markdown cumpliendo el formato obligatorio."""
    lines: list[str] = []

    lines.append(f"# Resultados de búsqueda: {report.question}")
    lines.append("")
    lines.append(
        f"- **Modo:** `{report.intent.value}` | **Proveedor:** `{report.search_provider}` | "
        f"**Iteraciones:** {report.iterations_run} | "
        f"**Generado:** {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}"
    )
    lines.append("")

    # 1. Resumen breve
    lines.append("## Resumen breve")
    lines.append("")
    lines.append(report.brief_summary)
    if report.summary_claims:
        lines.append("")
        for claim in report.summary_claims:
            links = ", ".join(f"[{idx + 1}]({url})" for idx, url in enumerate(claim.source_urls))
            dates = f" ({', '.join(claim.source_dates)})" if claim.source_dates else ""
            lines.append(f"- {claim.statement} — Fuente: {links}{dates}")
    lines.append("")

    # 2. Lista de resultados con enlaces
    lines.append("## Resultados verificados")
    lines.append("")
    if not report.results:
        lines.append("No se obtuvieron resultados legibles verificados.")
        lines.append("")
    else:
        if report.intent == IntentType.COMPARISON and any(
            item.comparison_attributes for item in report.results
        ):
            attr_keys = list(
                dict.fromkeys(key for item in report.results for key in item.comparison_attributes)
            )
            if attr_keys:
                headers = ["Fuente", *attr_keys, "Enlace"]
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| " + " | ".join("---" for _ in headers) + " |")
                for item in report.results:
                    row = [
                        item.title.replace("|", "/"),
                        *[
                            item.comparison_attributes.get(k, "No indicado").replace("|", "/")
                            for k in attr_keys
                        ],
                        f"[ver fuente]({item.url})",
                    ]
                    lines.append("| " + " | ".join(row) + " |")
                lines.append("")

        for idx, item in enumerate(report.results, start=1):
            lines.append(f"### {idx}. [{item.title}]({item.url})")
            lines.append(
                f"- **Enlace directo:** {item.url}  \n"
                f"- **Fuente:** `{item.domain}` (`{item.source_tier.value}`) | "
                f"{_format_item_dates(item)}"
            )
            if item.used_vision:
                lines.append("- **Análisis visual:** Captura inspeccionada con modelo multimodal")

            if report.intent == IntentType.OFFERS and item.offer is not None:
                price_str = (
                    f"{item.offer.price} {item.offer.currency or ''}".strip()
                    if item.offer.price
                    else "No especificado"
                )
                store_str = item.offer.store or item.domain
                avail_str = item.offer.availability or "No especificada"
                direct = item.offer.direct_url or item.url
                lines.append(
                    f"- **Oferta:** Precio: **{price_str}** | Tienda: **{store_str}** | "
                    f"Disponibilidad: {avail_str} | Fecha de consulta: "
                    f"{item.fetched_at.strftime('%Y-%m-%d')} | Enlace directo: {direct}"
                )

            if report.intent == IntentType.JOBS and item.job is not None:
                pub_job = (
                    item.job.published_at.strftime("%Y-%m-%d")
                    if item.job.published_at
                    else (item.job.published_at_raw or item.published_at_raw or "No indicada")
                )
                lines.append(
                    f"- **Oferta de empleo:** Puesto: **{item.job.title or item.title}** | "
                    f"Empresa: **{item.job.company or 'No especificada'}** | "
                    f"Ubicación: **{item.job.location or 'No indicada'}** | "
                    f"Publicación: {pub_job} | Enlace original: {item.job.original_url or item.url}"
                )
                if item.job.salary:
                    lines.append(f"- **Salario indicado:** {item.job.salary}")

            if item.comparison_attributes:
                attrs = " | ".join(f"{k}: {v}" for k, v in item.comparison_attributes.items())
                lines.append(f"- **Atributos comparados:** {attrs}")

            lines.append(f"- **Hallazgos:** {item.summary}")
            for claim in item.claims:
                refs = ", ".join(f"[fuente]({u})" for u in claim.source_urls)
                lines.append(f"  - {claim.statement} ({refs})")

            if item.missing_fields:
                lines.append(f"- **No disponible en la fuente:** {', '.join(item.missing_fields)}")
            lines.append("")

    # 3. Nota de verificación (qué se verificó y qué no)
    lines.append("## Nota de verificación")
    lines.append("")
    lines.append(
        f"- **Qué se verificó:** Se abrieron y leyeron con Playwright "
        f"**{report.verification.verified_count}** URL(s):"
    )
    if report.verification.verified_urls:
        for url in report.verification.verified_urls:
            vision_tag = (
                " *(con visión)*" if url in report.verification.vision_analyzed_urls else ""
            )
            lines.append(f"  - {url}{vision_tag}")
    else:
        lines.append("  - Ninguna URL pudo abrirse con contenido legible.")

    if report.verification.contradictions:
        lines.append("- **Contradicciones detectadas entre fuentes:**")
        for contradiction in report.verification.contradictions:
            positions = " vs ".join(contradiction.positions)
            refs = ", ".join(contradiction.source_urls)
            lines.append(f"  - **{contradiction.topic}:** {positions} (Fuentes: {refs})")

    lines.append("- **Qué no se verificó o quedó incompleto:**")
    has_unverified = False
    for blocked in report.verification.unverified_or_blocked:
        has_unverified = True
        lines.append(f"  - No accesible / bloqueado: {blocked}")
    for gap in report.verification.gaps_remaining:
        has_unverified = True
        lines.append(f"  - Laguna detectada: {gap}")
    for rejected in report.verification.rejected_unvisited_urls:
        has_unverified = True
        lines.append(f"  - URL descartada por no haberse abierto realmente: {rejected}")
    if not has_unverified:
        lines.append("  - Sin incidencias; todos los datos presentados proceden de URLs leídas.")

    return "\n".join(lines).rstrip() + "\n"


def format_report_json(report: AgentReport) -> str:
    """Serializa el AgentReport a JSON legible."""
    return report.model_dump_json(indent=2)
