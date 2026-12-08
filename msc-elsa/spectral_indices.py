"""Spectral and SAR indices for floating marine plastic debris detection.

Implements Sentinel-2 optical indices (FDI, NDVI, NDWI, PI) and Sentinel-1
SAR damping/polarization features used to separate floating debris aggregations
and slicks from look-alikes such as Sargassum, sea foam, and ships.
"""

from __future__ import annotations

import numpy as np


EPS = 1e-6

# Sentinel-2 central wavelengths (nm) for FDI calculation
LAMBDA_NIR = 832.8   # B08
LAMBDA_RED = 664.6   # B04
LAMBDA_SWIR1 = 1613.7  # B11


def compute_fdi(b04: np.ndarray, b08: np.ndarray, b11: np.ndarray) -> np.ndarray:
    """Compute Floating Debris Index (FDI) from Sentinel-2 Red, NIR, SWIR1 bands.

    FDI = B08 - (B04 + (B11 - B04) * ((lambda_NIR - lambda_RED) / (lambda_SWIR1 - lambda_RED)) * 10)
    following Biermann et al. (2020) / MARIDA conventions.
    """
    slope = (LAMBDA_NIR - LAMBDA_RED) / (LAMBDA_SWIR1 - LAMBDA_RED)
    nir_prime = b04 + (b11 - b04) * slope * 10.0
    return b08 - nir_prime


def compute_ndvi(b04: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """Compute Normalized Difference Vegetation Index (NDVI) to separate Sargassum."""
    return (b08 - b04) / (b08 + b04 + EPS)


def compute_ndwi(b03: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """Compute Normalized Difference Water Index (NDWI) using Green (B03) and NIR (B08)."""
    return (b03 - b08) / (b03 + b08 + EPS)


def compute_plastic_index(b04: np.ndarray, b08: np.ndarray) -> np.ndarray:
    """Compute Plastic Index (PI) = B08 / (B08 + B04)."""
    return b08 / (b08 + b04 + EPS)


def compute_s1_slick_ratio(vv: np.ndarray, vh: np.ndarray) -> np.ndarray:
    """Compute Sentinel-1 SAR VV/VH ratio (linear scale) for slick/ship discrimination."""
    return vv / (vh + EPS)


def compute_s1_damping_ratio(vv: np.ndarray, vv_background: np.ndarray) -> np.ndarray:
    """Compute Sentinel-1 VV backscatter damping ratio relative to clean water.

    Values < 1.0 indicate Bragg-wave damping typical of surface slicks/nurdle films;
    values >> 1.0 indicate strong corner reflections such as ships.
    """
    return vv / (vv_background + EPS)


def classify_aggregation_vs_lookalike(
    fdi: float,
    ndvi: float,
    ndwi: float,
    s1_vv_vh_ratio: float,
    s1_damping: float = 1.0,
) -> str:
    """Fuse Sentinel-2 optical indices and Sentinel-1 SAR features to separate
    floating debris aggregations/slicks from Sargassum, foam, ships, and water.
    """
    if s1_vv_vh_ratio > 8.0 or s1_damping > 2.5:
        return "Ship / Hard Target"
    if ndvi > 0.20 and fdi > 0.02:
        return "Sargassum / Vegetation"
    if fdi > 0.03 and ndvi <= 0.20 and (s1_damping < 0.85 or ndwi < 0.25):
        return "Marine Debris Aggregation / Slick"
    if ndwi < 0.0 and fdi <= 0.03:
        return "Sea Foam / Breaking Wave"
    return "Marine Water"


def extract_marida_features(img: np.ndarray) -> np.ndarray:
    """Extract 11 Sentinel-2 bands + 4 spectral indices (15 features) from a MARIDA patch.

    Expected band order (11, H, W):
    0:B01, 1:B02, 2:B03, 3:B04, 4:B05, 5:B06, 6:B07, 7:B08, 8:B8A, 9:B11, 10:B12.
    """
    b03 = img[2]
    b04 = img[3]
    b08 = img[7]
    b11 = img[9]

    fdi = compute_fdi(b04, b08, b11)
    ndvi = compute_ndvi(b04, b08)
    ndwi = compute_ndwi(b03, b08)
    pi = compute_plastic_index(b04, b08)

    return np.concatenate([img, np.stack([fdi, ndvi, ndwi, pi], axis=0)], axis=0)
