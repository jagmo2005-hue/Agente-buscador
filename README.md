# Agente-buscador

Agente de búsqueda web de propósito general diseñado para **ofertas, empleo, investigación, comparativas y localización de páginas web**, con lectura real mediante **Playwright**, análisis visual multimodal (**Google Gemini Pro** por defecto, intercambiable con OpenAI y Anthropic) y verificación estricta de citas.

## Reglas de fiabilidad y formato

1. **Toda afirmación incluye enlace de referencia** hacia una página realmente abierta y leída.
2. **Prohibido inventar URLs:** [`CitationVerifier`](src/agente_buscador/verification/checker.py) audita el informe frente a [`EvidenceLedger`](src/agente_buscador/verification/ledger.py) y descarta cualquier enlace que no haya sido abierto y leído con éxito.
3. **Transparencia ante ausencias o bloqueos:** si un dato no figura en la fuente o un sitio presenta CAPTCHA/HTTP 403, se reporta en la nota de verificación sin rellenar huecos.
4. **Reglas por dominio:**
   - **Ofertas:** precio, tienda, fecha de consulta y enlace directo.
   - **Empleo:** puesto, empresa, ubicación, fecha de publicación y enlace a la oferta original.
   - **Investigación:** prioriza fuentes primarias u oficiales frente a blogs o agregadores y alerta si las fuentes se contradicen.
5. **Formato de salida:** Resumen breve + lista de resultados verificados con enlaces y fechas + nota de qué se verificó y qué no.

## Instalación

Requiere Python `3.12+` y [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Instalar dependencias del proyecto y crear .venv
uv sync --frozen

# 2. Instalar el navegador Chromium para Playwright (si no está instalado)
uv run playwright install chromium
```

## Configuración (`.env`)

Copia [.env.example](.env.example) a `.env` y completa tus claves reales (nunca subas `.env` al repositorio):

```bash
cp .env.example .env
```

Variables principales:

- `SEARCH_PROVIDER`: `tavily` (por defecto) o `brave`.
- `TAVILY_API_KEY` / `BRAVE_SEARCH_API_KEY`: clave del proveedor de búsqueda elegido.
- `LLM_PROVIDER` y `VISION_PROVIDER`: `gemini` por defecto (también soporta `openai` y `anthropic`).
- `LLM_MODEL` y `VISION_MODEL`: `gemini-2.5-pro` por defecto.
- `GEMINI_API_KEY` (o `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`).

Comprueba tu configuración sin mostrar secretos:

```bash
uv run agente-buscador config
```

## Ejemplos de uso (CLI)

```bash
# Ofertas (usando Tavily por defecto)
uv run agente-buscador buscar "Mejor oferta monitor OLED 27 pulgadas 240Hz" --modo offers

# Empleo (cambiando proveedor a Brave Search)
uv run agente-buscador buscar "Ofertas empleo ingeniero Python remoto España" --modo jobs --proveedor brave

# Investigación (prioriza fuentes primarias y detecta contradicciones)
uv run agente-buscador buscar "Estudios sobre eficiencia energética de centros de datos 2026" --modo research

# Comparativa guardando salida en Markdown
uv run agente-buscador buscar "Comparativa PostgreSQL vs DuckDB para analítica local" --modo comparison --salida reporte.md

# Localizar página web oficial en formato JSON
uv run agente-buscador buscar "Documentación oficial Playwright Python" --modo locate --formato json
```

## Uso desde Python

```python
import asyncio

from agente_buscador import IntentType, SearchAgent, Settings, format_report_markdown


async def main() -> None:
    settings = Settings()
    async with SearchAgent(settings) as agent:
        report = await agent.run(
            "Documentación oficial de uv Python",
            intent=IntentType.LOCATE,
        )
    print(format_report_markdown(report))


asyncio.run(main())
```

## Desarrollo, lint y tests

```bash
# Linter y formato
uv run ruff check .
uv run ruff format --check .

# Suite completa de tests (búsqueda, Playwright real, visión y verificación de citas)
uv run pytest -v
```
