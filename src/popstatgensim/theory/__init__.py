"""Closed-form expectations: covariance between relatives under assortative mating."""

from .relatives import (
    KNOWN_SIGNATURES,
    PROBAND_CASES,
    PathSignature,
    chain_weight,
    implied_covariance,
    predicted_corr,
    predicted_cov,
    proband_correction,
    signature_name,
)

__all__ = [
    "KNOWN_SIGNATURES",
    "PROBAND_CASES",
    "PathSignature",
    "chain_weight",
    "implied_covariance",
    "predicted_corr",
    "predicted_cov",
    "proband_correction",
    "signature_name",
]
