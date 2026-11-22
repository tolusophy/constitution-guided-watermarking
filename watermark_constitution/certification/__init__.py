"""Offline watermark analysis, empirical verification, and certificates."""

from watermark_constitution.certification.certificate import (
    issue_certificate,
    issue_infeasible_certificate,
    validate_certificate,
)
from watermark_constitution.certification.bindings import resolve_certificate_bindings
from watermark_constitution.certification.loop import CertificationLoop
from watermark_constitution.certification.registry import AlgorithmRegistry, default_registry

__all__ = [
    "AlgorithmRegistry",
    "CertificationLoop",
    "default_registry",
    "issue_certificate",
    "issue_infeasible_certificate",
    "resolve_certificate_bindings",
    "validate_certificate",
]
