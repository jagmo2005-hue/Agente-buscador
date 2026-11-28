"""Interfaz base de análisis visual, carga de imágenes y parser estructurado."""

from __future__ import annotations

import asyncio
import base64
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from types import TracebackType

import httpx
from pydantic import ValidationError

from agente_buscador.models import (
    FetchedPage,
    IntentType,
    PageStatus,
    VisionAnalysisError,
    VisionAnalysisResult,
    VisualFinding,
)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def detect_image_mime_type(raw_bytes: bytes, path: Path) -> str:
    """Detecta el MIME type real de una imagen a partir de su cabecera binaria."""
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"RIFF") and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    if raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"

    ext = path.suffix.lower()
    ext_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    if ext in ext_map:
        return ext_map[ext]
    raise VisionAnalysisError(
        f"Formato de imagen no soportado o corrupto: {path}",
        provider="vision",
    )


def load_image_as_base64(image_path: str | Path) -> tuple[str, str]:
    """Lee una imagen del disco y devuelve (mime_type, base64_str)."""
    path = Path(image_path)
    if not path.is_file():
        raise VisionAnalysisError(f"No existe el archivo de imagen: {path}", provider="vision")

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        raise VisionAnalysisError(f"El archivo de imagen está vacío: {path}", provider="vision")

    mime_type = detect_image_mime_type(raw_bytes, path)
    encoded = base64.b64encode(raw_bytes).decode("ascii")
    return mime_type, encoded


def build_vision_prompt(
    question: str,
    *,
    source_url: str,
    intent: IntentType = IntentType.GENERAL,
) -> str:
    """Construye un prompt estricto para analizar capturas sin inventar datos."""
    intent_hints = {
        IntentType.OFFERS: (
            "Presta especial atención a precios visibles, moneda, descuentos, tienda/vendedor "
            "y disponibilidad en stock."
        ),
        IntentType.JOBS: (
            "Presta especial atención a título del puesto, empresa, ubicación/modalidad "
            "(remoto/híbrido/presencial), salario y fecha de publicación visible."
        ),
        IntentType.RESEARCH: (
            "Presta especial atención a tablas, cifras en gráficos, ejes, fechas, autores y "
            "referencias visibles."
        ),
        IntentType.COMPARISON: (
            "Extrae tablas comparativas, especificaciones técnicas, precios y métricas visibles."
        ),
        IntentType.LOCATE: (
            "Verifica la identidad del sitio web oficial, logotipo, título principal y rutas."
        ),
        IntentType.GENERAL: "Extrae los hechos principales visibles relevantes para la consulta.",
        IntentType.AUTO: "Extrae los hechos principales visibles relevantes para la consulta.",
    }

    return (
        "Eres un analista visual riguroso. Analiza EXCLUSIVAMENTE lo que es legible en la imagen "
        f"capturada desde la URL verificada: {source_url}\n"
        f"Consulta del usuario: {question}\n"
        f"Enfoque ({intent.value}): {intent_hints[intent]}\n\n"
        "REGLAS OBLIGATORIAS:\n"
        "1. No inventes precios, fechas, empresas, URLs ni datos que no sean claramente legibles.\n"
        "2. Si algún dato clave no se ve o está borroso/cortado, indícalo en 'limitations'.\n"
        "3. Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta:\n"
        "{\n"
        '  "summary": "resumen breve y factual en español",\n'
        '  "extracted_facts": ["hecho legible 1", "..."],\n'
        '  "detected_offers": [{"product_name": null, "price": null, "currency": null, '
        '"store": null, "availability": null, "direct_url": null}],\n'
        '  "detected_jobs": [{"title": null, "company": null, "location": null, '
        '"modality": null, "published_at_raw": null, "salary": null, "original_url": null}],\n'
        '  "detected_dates": ["fecha visible tal como aparece"],\n'
        '  "visible_text_snippets": ["texto literal relevante"],\n'
        '  "confidence": "high | medium | low",\n'
        '  "limitations": ["limitación o dato no visible"]\n'
        "}"
    )


def parse_vision_json(raw_text: str) -> VisualFinding:
    """Parsea la respuesta JSON del modelo multimodal con fallback seguro."""
    cleaned = raw_text.strip()
    if not cleaned:
        return VisualFinding(
            summary="",
            confidence="low",
            limitations=["El modelo de visión devolvió una respuesta vacía."],
        )

    match = _JSON_FENCE_RE.match(cleaned)
    if match:
        cleaned = match.group(1).strip()

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return VisualFinding.model_validate(payload)
    except (json.JSONDecodeError, ValidationError):
        pass

    return VisualFinding(
        summary=cleaned[:1500],
        confidence="low",
        limitations=["La respuesta visual no cumplió el esquema JSON estricto."],
    )


class VisionAnalyzer(ABC):
    """Contrato común para analizadores multimodales de capturas e imágenes."""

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

    async def __aenter__(self) -> VisionAnalyzer:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Cierra el cliente HTTP si lo creó este analizador."""
        if self._owns_client:
            await self._client.aclose()

    @abstractmethod
    async def _invoke_model(
        self,
        *,
        prompt: str,
        mime_type: str,
        image_base64: str,
    ) -> str:
        """Envía el prompt y la imagen codificada al proveedor y devuelve texto bruto."""

    async def analyze_image(
        self,
        image_path: str | Path,
        *,
        source_url: str,
        question: str,
        intent: IntentType = IntentType.GENERAL,
    ) -> VisionAnalysisResult:
        """Analiza una captura/imagen vinculada a una URL abierta y leída."""
        mime_type, image_b64 = load_image_as_base64(image_path)
        prompt = build_vision_prompt(question, source_url=source_url, intent=intent)
        raw_response = await self._invoke_model(
            prompt=prompt,
            mime_type=mime_type,
            image_base64=image_b64,
        )
        finding = parse_vision_json(raw_response)

        # Anclar cualquier URL detectada a la URL real visitada para evitar URLs no verificadas.
        anchored_offers = [
            offer.model_copy(update={"direct_url": source_url}) for offer in finding.detected_offers
        ]
        anchored_jobs = [
            job.model_copy(update={"original_url": source_url}) for job in finding.detected_jobs
        ]
        finding = finding.model_copy(
            update={"detected_offers": anchored_offers, "detected_jobs": anchored_jobs}
        )

        return VisionAnalysisResult(
            source_url=source_url,
            image_path=str(image_path),
            provider=self.provider_name,
            model=self.model_name,
            finding=finding,
            raw_response=raw_response,
        )

    async def analyze_page(
        self,
        page: FetchedPage,
        *,
        question: str,
        intent: IntentType = IntentType.GENERAL,
        force: bool = False,
    ) -> FetchedPage:
        """Analiza la captura de un FetchedPage si es válida y necesaria."""
        if not page.screenshot_path:
            return page
        if page.status not in {PageStatus.OK, PageStatus.EMPTY}:
            return page
        if not force and not page.needs_visual_analysis:
            return page

        analysis = await self.analyze_image(
            page.screenshot_path,
            source_url=page.final_url,
            question=question,
            intent=intent,
        )
        return page.model_copy(update={"visual_analysis": analysis})

    async def analyze_pages(
        self,
        pages: Sequence[FetchedPage],
        *,
        question: str,
        intent: IntentType = IntentType.GENERAL,
        force: bool = False,
        max_concurrency: int = 2,
    ) -> list[FetchedPage]:
        """Ejecuta análisis visual sobre varias páginas con concurrencia acotada."""
        if not pages:
            return []

        semaphore = asyncio.Semaphore(max(1, max_concurrency))

        async def _run(page: FetchedPage) -> FetchedPage:
            async with semaphore:
                return await self.analyze_page(
                    page,
                    question=question,
                    intent=intent,
                    force=force,
                )

        return list(await asyncio.gather(*(_run(item) for item in pages)))
