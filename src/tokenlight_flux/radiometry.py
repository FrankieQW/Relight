from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import numpy as np


REC709_LUMINANCE = (0.2126, 0.7152, 0.0722)
_INTEROP_LUMINANCE = {
    "lin_rec709_scene": REC709_LUMINANCE,
    "lin_ap1_scene": (0.27222872, 0.67408177, 0.05368952),
    "lin_ap0_scene": (0.34396645, 0.72816610, -0.07213255),
}


def light_chromaticity(rgb: Sequence[float] | np.ndarray) -> np.ndarray:
    """Encode channel ratios independently of the magnitude of the input RGB."""
    color = np.asarray(rgb, dtype=np.float64)
    if color.shape != (3,) or not np.isfinite(color).all() or color.min() < 0 or color.max() <= 0:
        raise ValueError("light RGB must contain three finite, nonnegative values and be nonzero")
    return (color / color.max()).astype(np.float32)


@lru_cache(maxsize=4096)
def exr_luminance_weights(
    path: Path, fallback: tuple[float, float, float]
) -> tuple[float, float, float]:
    if path.suffix.lower() != ".exr":
        return fallback

    import OpenEXR

    with OpenEXR.File(str(path), header_only=True) as image:
        header = image.header()
    interop_id = header.get("colorInteropID", "unknown")
    if interop_id in _INTEROP_LUMINANCE:
        return _INTEROP_LUMINANCE[interop_id]
    if interop_id != "unknown" and not interop_id.startswith("lin_"):
        raise ValueError(f"light pass must contain scene-linear RGB: {path} ({interop_id})")
    chromaticities = header.get("chromaticities")
    if chromaticities is None:
        if interop_id != "unknown":
            raise ValueError(f"missing chromaticities for {interop_id}: {path}")
        return fallback

    xy = np.asarray(chromaticities, dtype=np.float64).reshape(4, 2)
    xyz = np.column_stack((xy, 1.0 - xy.sum(axis=1)))
    try:
        scales = np.linalg.solve(xyz[:3].T, xyz[3])
    except np.linalg.LinAlgError as error:
        raise ValueError(f"invalid RGB chromaticities in {path}") from error
    weights = xyz[:3, 1] * scales
    # Normalise the XYZ matrix so that the reference white has Y = 1.
    if not np.isfinite(weights).all() or weights.sum() <= 0.0:
        raise ValueError(f"invalid luminance weights from chromaticities in {path}")
    return tuple((weights / weights.sum()).tolist())


def light_pass_gain(
    contribution: np.ndarray, color: np.ndarray, weights: tuple[float, float, float], path: Path
) -> float:
    """Match the total luminance of the recolored pass to its original luminance."""
    channel_energy = contribution.sum(axis=(0, 1), dtype=np.float64) * weights
    reference = float(channel_energy.sum())
    recolored = float(channel_energy @ color)
    if reference == recolored:
        return 1.0
    if reference <= 0.0 or recolored <= 0.0:
        raise ValueError(f"cannot match the luminance of the recolored light pass: {path}")
    return reference / recolored
