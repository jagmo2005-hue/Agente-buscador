"""Interfaz de línea de comandos para Agente-buscador."""

from __future__ import annotations

import asyncio
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from agente_buscador.agent.orchestrator import SearchAgent
from agente_buscador.config import SearchProviderName, Settings
from agente_buscador.models import AgenteBuscadorError, IntentType
from agente_buscador.verification.formatter import format_report_json, format_report_markdown

app = typer.Typer(
    name="agente-buscador",
    help="Agente de búsqueda web con Playwright, visión multimodal y verificación de citas.",
    no_args_is_help=True,
)
console = Console()
err_console = Console(stderr=True)


class OutputFormat(StrEnum):
    """Formatos de salida soportados por el CLI."""

    MARKDOWN = "markdown"
    JSON = "json"


@app.command("buscar")
def search_command(
    question: Annotated[str, typer.Argument(help="Consulta o tema a investigar en la web.")],
    modo: Annotated[
        IntentType,
        typer.Option(
            "--modo",
            "-m",
            help="Intención: auto, offers, jobs, research, comparison, locate, general.",
        ),
    ] = IntentType.AUTO,
    proveedor: Annotated[
        str | None,
        typer.Option("--proveedor", "-p", help="Proveedor de búsqueda: tavily o brave."),
    ] = None,
    iteraciones: Annotated[
        int | None,
        typer.Option("--iteraciones", "-i", min=1, max=10, help="Máximo de rondas iterativas."),
    ] = None,
    paginas: Annotated[
        int | None,
        typer.Option("--paginas", "-n", min=1, max=20, help="Páginas a abrir por iteración."),
    ] = None,
    formato: Annotated[
        OutputFormat,
        typer.Option("--formato", "-f", help="Formato de salida: markdown o json."),
    ] = OutputFormat.MARKDOWN,
    sin_vision: Annotated[
        bool,
        typer.Option("--sin-vision", help="Desactiva el análisis visual de capturas."),
    ] = False,
    salida: Annotated[
        Path | None,
        typer.Option("--salida", "-o", help="Ruta opcional para guardar el informe."),
    ] = None,
) -> None:
    """Ejecuta una búsqueda iterativa con lectura real y verificación de enlaces."""
    selected_provider: SearchProviderName | None = None
    if proveedor is not None:
        normalized = proveedor.strip().lower()
        if normalized not in {"tavily", "brave"}:
            err_console.print(
                f"[red]Proveedor inválido: {proveedor!r}. Usa 'tavily' o 'brave'.[/red]"
            )
            raise typer.Exit(code=1)
        selected_provider = normalized  # type: ignore[assignment]

    settings = Settings()

    async def _execute() -> str:
        async with SearchAgent(
            settings,
            search_provider_name=selected_provider,
        ) as agent:
            report = await agent.run(
                question,
                intent=modo,
                max_iterations=iteraciones,
                max_pages_per_iteration=paginas,
                use_vision=not sin_vision,
            )
        if formato == OutputFormat.JSON:
            return format_report_json(report)
        return format_report_markdown(report)

    try:
        with err_console.status(
            f"[cyan]Buscando y verificando fuentes para '{question}'...[/cyan]",
            spinner="dots",
        ):
            rendered = asyncio.run(_execute())
    except AgenteBuscadorError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if salida is not None:
        salida.parent.mkdir(parents=True, exist_ok=True)
        salida.write_text(rendered, encoding="utf-8")
        console.print(f"[green]Informe guardado en:[/green] {salida}")
    else:
        typer.echo(rendered)


@app.command("config")
def config_command() -> None:
    """Muestra la configuración activa sin exponer claves secretas."""
    settings = Settings()
    table = Table(title="Configuración de Agente-buscador")
    table.add_column("Parámetro", style="cyan")
    table.add_column("Valor")

    table.add_row("SEARCH_PROVIDER", settings.search_provider)
    table.add_row("TAVILY_API_KEY", "configurada" if settings.tavily_api_key else "no configurada")
    table.add_row(
        "BRAVE_SEARCH_API_KEY",
        "configurada" if settings.brave_search_api_key else "no configurada",
    )
    table.add_row("LLM_PROVIDER / MODEL", f"{settings.llm_provider} / {settings.llm_model}")
    table.add_row(
        "VISION_PROVIDER / MODEL",
        f"{settings.vision_provider} / {settings.vision_model}",
    )
    table.add_row("GEMINI_API_KEY", "configurada" if settings.gemini_api_key else "no configurada")
    table.add_row("OPENAI_API_KEY", "configurada" if settings.openai_api_key else "no configurada")
    table.add_row(
        "ANTHROPIC_API_KEY",
        "configurada" if settings.anthropic_api_key else "no configurada",
    )
    table.add_row("MAX_ITERATIONS", str(settings.max_iterations))
    table.add_row("MAX_PAGES_PER_ITERATION", str(settings.max_pages_per_iteration))
    console.print(table)


if __name__ == "__main__":
    app()
