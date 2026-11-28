"""Adaptadores multimodales (Gemini Pro por defecto, OpenAI y Anthropic) y fábrica."""

from __future__ import annotations

from typing import Any

import httpx

from agente_buscador.config import ModelProviderName, Settings
from agente_buscador.models import ConfigurationError, VisionAnalysisError
from agente_buscador.vision.base import VisionAnalyzer


class GeminiVisionAnalyzer(VisionAnalyzer):
    """Analizador visual usando Google Gemini REST API (generateContent)."""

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

    async def _invoke_model(
        self,
        *,
        prompt: str,
        mime_type: str,
        image_base64: str,
    ) -> str:
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": mime_type, "data": image_base64}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }

        try:
            response = await self._client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise VisionAnalysisError(
                f"Gemini Vision devolvió HTTP {exc.response.status_code}: "
                f"{exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise VisionAnalysisError(
                f"Error de red al consultar Gemini Vision: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise VisionAnalysisError(
                "Gemini Vision no devolvió candidatos en la respuesta.",
                provider=self.provider_name,
            )

        parts = candidates[0].get("content", {}).get("parts", [])
        text_chunks = [
            str(part["text"])
            for part in parts
            if isinstance(part, dict)
            and isinstance(part.get("text"), str)
            and not part.get("thought")
        ]
        return "\n".join(text_chunks).strip()


class OpenAIVisionAnalyzer(VisionAnalyzer):
    """Analizador visual compatible con OpenAI Chat Completions multimodal."""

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

    async def _invoke_model(
        self,
        *,
        prompt: str,
        mime_type: str,
        image_base64: str,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{image_base64}"},
                        },
                    ],
                }
            ],
        }

        try:
            response = await self._client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise VisionAnalysisError(
                f"OpenAI Vision devolvió HTTP {exc.response.status_code}: "
                f"{exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise VisionAnalysisError(
                f"Error de red al consultar OpenAI Vision: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        choices = data.get("choices", [])
        if not choices:
            raise VisionAnalysisError(
                "OpenAI Vision no devolvió respuestas en choices.",
                provider=self.provider_name,
            )
        content = choices[0].get("message", {}).get("content", "")
        return str(content).strip()


class AnthropicVisionAnalyzer(VisionAnalyzer):
    """Analizador visual usando Anthropic Messages API."""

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

    async def _invoke_model(
        self,
        *,
        prompt: str,
        mime_type: str,
        image_base64: str,
    ) -> str:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": self._anthropic_version,
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.model_name,
            "max_tokens": 1200,
            "temperature": 0.1,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime_type,
                                "data": image_base64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }

        try:
            response = await self._client.post(self._endpoint, json=payload, headers=headers)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise VisionAnalysisError(
                f"Anthropic Vision devolvió HTTP {exc.response.status_code}: "
                f"{exc.response.text[:300]}",
                provider=self.provider_name,
                status_code=exc.response.status_code,
            ) from exc
        except httpx.HTTPError as exc:
            raise VisionAnalysisError(
                f"Error de red al consultar Anthropic Vision: {exc}",
                provider=self.provider_name,
            ) from exc

        data = response.json()
        blocks = data.get("content", [])
        text_chunks = [
            str(block["text"])
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        ]
        return "\n".join(text_chunks).strip()


def create_vision_analyzer(
    settings: Settings,
    *,
    provider_name: ModelProviderName | None = None,
    model_name: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> VisionAnalyzer:
    """Instancia el analizador visual configurado (Gemini por defecto)."""
    selected: ModelProviderName = provider_name or settings.vision_provider
    selected_model = model_name or settings.vision_model
    api_key = settings.get_model_api_key(selected)

    if selected == "gemini":
        return GeminiVisionAnalyzer(
            api_key=api_key,
            model_name=selected_model,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    if selected == "openai":
        return OpenAIVisionAnalyzer(
            api_key=api_key,
            model_name=selected_model,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    if selected == "anthropic":
        return AnthropicVisionAnalyzer(
            api_key=api_key,
            model_name=selected_model,
            timeout_seconds=settings.request_timeout_seconds,
            client=client,
        )
    raise ConfigurationError(f"Proveedor de visión no soportado: {selected}")


def create_optional_vision_analyzer(
    settings: Settings,
    *,
    provider_name: ModelProviderName | None = None,
    model_name: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> VisionAnalyzer | None:
    """Devuelve el analizador visual o None si no hay clave configurada."""
    try:
        return create_vision_analyzer(
            settings,
            provider_name=provider_name,
            model_name=model_name,
            client=client,
        )
    except ConfigurationError:
        return None
