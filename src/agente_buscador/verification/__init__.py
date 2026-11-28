"""Módulo de verificación estricta de citas, evidencia leída y formateo."""

from agente_buscador.verification.checker import CitationVerifier, validate_report_links
from agente_buscador.verification.formatter import format_report_json, format_report_markdown
from agente_buscador.verification.ledger import EvidenceLedger

__all__ = [
    "CitationVerifier",
    "EvidenceLedger",
    "format_report_json",
    "format_report_markdown",
    "validate_report_links",
]
