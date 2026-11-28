"""Cliente LLM ligero y configurable (Google Gemini Pro por defecto, OpenAI y Anthropic)."""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from types import TracebackType
from typing import Any

import httpx

from agente_buscador.config import ModelProviderName, Settings
from agente_buscador.models import ConfigurationError, LLMProviderError

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def parse_llm_json_object(raw_text: str) -> dict[str, Any]:
    """Extrae un objeto JSON desde la respuesta textual de un LLM."""
    cleaned = raw_text.strip()
    match = _JSON_FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    raise ValueError("La respuesta del LLM no contiene un objeto JSON válido.")


class TextLLMClient(ABC):
    """Contrato común para generación de texto JSON estructurado."""

    provider_name: str
    model_name: str

    def __init__(
        self,
        *,
        model_name: str,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model_name = model_name
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=True,
        )

    async def __aenter__(self) -> TextLLMClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Cierra el cliente HTTP si pertenece a esta instancia."""
        if self._owns_client:
            await self._client.aclose()

    @abstractmethod
    async def generate_json(self, prompt: str, *, system_prompt: str = "") -> dict[str, Any]:
        """Solicita al modelo una respuesta JSON estructurada."""


class GeminiLLMClient(TextLLMClient):
    """Cliente REST para Google Gemini (generateContent)."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        *,
        model_name: str = "gemini-2.5-pro",
        base_url: str = "https://generativelanguage.googleapis.com",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(model_name=model_name, timeout_seconds=timeout_seconds, client=client)
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/v1beta/models/{model_name}:generateContent"

    async def generate_json(self, prompt: str, *, system_prompt: str = "") -> dict[str, Any]:
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        if system_prompt.strip():
            payload["systemInstruction"] = {"parts": [{"text": system_prompt.strip()}]}

        try:
            response = await self._client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"Gemini LLM devolvió HTTP {exc.response.status_code}: {exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"Error de red al consultar Gemini LLM: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise LLMProviderError(
                "Gemini LLM no devolvió candidatos.", provider=self.provider_name
            )

        parts = candidates[0].get("content", {}).get("parts", [])
        text = "\n".join(
            str(part["text"])
            for part in parts
            if isinstance(part, dict)
            and isinstance(part.get("text"), str)
            and not part.get("thought")
        )
        try:
            return parse_llm_json_object(text)
        except ValueError as exc:
            raise LLMProviderError(str(exc), provider=self.provider_name) from exc


class OpenAILLMClient(TextLLMClient):
    """Cliente REST para OpenAI Chat Completions JSON."""

    provider_name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        model_name: str = "gpt-4o",
        base_url: str = "https://api.openai.com",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(model_name=model_name, timeout_seconds=timeout_seconds, client=client)
        self._api_key = api_key
        self._endpoint = f"{base_url.rstrip('/')}/v1/chat/completions"

    async def generate_json(self, prompt: str, *, system_prompt: str = "") -> dict[str, Any]:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        messages: list[dict[str, str]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": prompt})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }

        try:
            response = await self._client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"OpenAI LLM devolvió HTTP {exc.response.status_code}: {exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"Error de red al consultar OpenAI LLM: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            raise LLMProviderError("OpenAI LLM no devolvió choices.", provider=self.provider_name)
        text = str(choices[0].get("message", {}).get("content", ""))
        try:
            return parse_llm_json_object(text)
        except ValueError as exc:
            raise LLMProviderError(str(exc), provider=self.provider_name) from exc


class AnthropicLLMClient(TextLLMClient):
    """Cliente REST para Anthropic Messages API."""

    provider_name = "anthropic"

    def __init__(
        self,
        api_key: str,
        *,
        model_name: str = "claude-sonnet-4-5",
        base_url: str = "https://api.anthropic.com",
        anthropic_version: str = "2023-06-01",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(model_name=model_name, timeout_seconds=timeout_seconds, client=client)
        self._api_key = api_key
        self._anthropic_version = anthropic_version
        self._endpoint = f"{base_url.rstrip('/')}/v1/messages"

    async def generate_json(self, prompt: str, *, system_prompt: str = "") -> dict[str, Any]:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": 2000,
            "temperature": 0.1,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt.strip():
            payload["system"] = system_prompt.strip()

        try:
            response = await self._client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise LLMProviderError(
                f"Anthropic LLM devolvió HTTP {exc.response.status_code}: "
                f"{exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"Error de red al consultar Anthropic LLM: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        blocks = data.get("content", [])
        text = "\n".join(
            str(block["text"])
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        )
        try:
            return parse_llm_json_object(text)
        except ValueError as exc:
            raise LLMProviderError(str(exc), provider=self.provider_name) from exc


def create_llm_client(
    settings: Settings,
    *,
    provider_name: ModelProviderName | None = None,
    model_name: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> TextLLMClient:
    """Instancia el cliente LLM configurado (Gemini Pro por defecto)."""
    selected: ModelProviderName = provider_name or settings.llm_provider
    selected_model = model_name or settings.llm_model
    api_key = settings.get_model_api_key(selected)

    if selected == "gemini":
        return GeminiLLMClient(
            api_key=api_key,
            model_name=selected_model,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    if selected == "openai":
        return OpenAILLMClient(
            api_key=api_key,
            model_name=selected_model,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    if selected == "anthropic":
        return AnthropicLLMClient(
            api_key=api_key,
            model_name=selected_model,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    raise ConfigurationError(f"Proveedor LLM no soportado: {selected}")


def create_optional_llm_client(
    settings: Settings,
    *,
    provider_name: ModelProviderName | None = None,
    model_name: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> TextLLMClient | None:
    """Devuelve el cliente LLM configurado o None si no hay clave API."""
    try:
        return create_llm_client(
            settings,
            provider_name=provider_name,
            model_name=model_name,
            client=client,
        )
    except ConfigurationError:
        return None
