# Agente-buscador

## Environment Setup

This repository uses Python 3.12+ managed with [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies into .venv
uv sync --frozen

# Run linter & formatter checks
uv run ruff check .
uv run ruff format --check .

# Run tests
uv run pytest
```
