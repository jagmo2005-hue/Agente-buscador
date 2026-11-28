"""Configuración tipada del agente cargada desde variables de entorno y .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from agente_buscador.models import ConfigurationError

SearchProviderName = Literal["tavily", "brave"]
ModelProviderName = Literal["gemini", "openai", "anthropic"]
TavilySearchDepth = Literal["basic", "advanced"]


class Settings(BaseSettings):
    """Configuración principal de Agente-buscador."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    search_provider: SearchProviderName = "tavily"
    tavily_api_key: SecretStr | None = None
    brave_search_api_key: SecretStr | None = None

    llm_provider: ModelProviderName = "gemini"
    llm_model: str = "gemini-2.5-pro"
    vision_provider: ModelProviderName = "gemini"
    vision_model: str = "gemini-2.5-pro"

    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    search_language: str = "es"
    search_country: str = "es"
    tavily_search_depth: TavilySearchDepth = "advanced"
    max_search_results: int = Field(default=10, ge=1, le=20)
    max_iterations: int = Field(default=3, ge=1, le=10)
    max_pages_per_iteration: int = Field(default=5, ge=1, le=20)
    request_timeout_seconds: float = Field(default=20.0, gt=0.0)

    browser_headless: bool = True
    browser_timeout_ms: int = Field(default=20_000, ge=1_000)
    browser_wait_after_load_ms: int = Field(default=800, ge=0)
    browser_scroll_steps: int = Field(default=3, ge=0, le=20)
    browser_scroll_delay_ms: int = Field(default=350, ge=0)
    browser_max_concurrency: int = Field(default=3, ge=1, le=10)
    browser_capture_screenshots: bool = True
    screenshots_dir: str = ".agente_cache/screenshots"

    @field_validator(
        "tavily_api_key",
        "brave_search_api_key",
        "gemini_api_key",
        "openai_api_key",
        "anthropic_api_key",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: str | SecretStr | None) -> str | SecretStr | None:
        if isinstance(value, str) and not value.strip():
            return None
        if isinstance(value, SecretStr) and not value.get_secret_value().strip():
            return None
        return value

    @field_validator("search_language", "search_country")
    @classmethod
    def _normalize_locale(cls, value: str) -> str:
        return value.strip().lower()

    def get_search_api_key(self, provider: SearchProviderName | None = None) -> str:
        """Devuelve la clave API del proveedor de búsqueda o lanza ConfigurationError."""
        selected = provider or self.search_provider
        if selected == "tavily":
            secret = self.tavily_api_key
            env_var = "TAVILY_API_KEY"
        elif selected == "brave":
            secret = self.brave_search_api_key
            env_var = "BRAVE_SEARCH_API_KEY"
        else:
            raise ConfigurationError(f"Proveedor de búsqueda no soportado: {selected}")

        if secret is None or not secret.get_secret_value().strip():
            raise ConfigurationError(
                f"Falta la variable de entorno {env_var} para el proveedor '{selected}'."
            )
        return secret.get_secret_value().strip()

    def get_model_api_key(self, provider: ModelProviderName | None = None) -> str:
        """Devuelve la clave API del proveedor LLM/visión o lanza ConfigurationError."""
        selected = provider or self.llm_provider
        mapping: dict[ModelProviderName, tuple[SecretStr | None, str]] = {
            "gemini": (self.gemini_api_key, "GEMINI_API_KEY"),
            "openai": (self.openai_api_key, "OPENAI_API_KEY"),
            "anthropic": (self.anthropic_api_key, "ANTHROPIC_API_KEY"),
        }
        if selected not in mapping:
            raise ConfigurationError(f"Proveedor de modelo no soportado: {selected}")

        secret, env_var = mapping[selected]
        if secret is None or not secret.get_secret_value().strip():
            raise ConfigurationError(
                f"Falta la variable de entorno {env_var} para el proveedor '{selected}'."
            )
        return secret.get_secret_value().strip()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Devuelve la instancia cacheada de configuración."""
    return Settings()
