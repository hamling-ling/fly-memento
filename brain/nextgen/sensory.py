"""Colour to a projection-neuron pattern. Engineering proxy, not a fly claim."""

from __future__ import annotations

import hashlib

import numpy as np


def _preferred_hue(name: str) -> float:
    digest = hashlib.sha1(name.encode("utf-8")).hexdigest()
    return (int(digest[:8], 16) % 3600) / 10.0


def pn_drive(pn_type: np.ndarray, hue: float | None, brightness: float) -> np.ndarray:
    """Map one colour onto the annotated PN population.

    Each PN type receives a preferred hue from a stable hash of its type
    name. Nearby hues overlap. This is not a claim that colour drives
    olfactory PNs. Brightness 0, or ``hue is None``, is darkness.
    """
    n = len(pn_type)
    if hue is None or brightness <= 0.0:
        return np.zeros(n, np.float32)
    preferred = np.array([_preferred_hue(str(name)) for name in pn_type], np.float64)
    delta = np.abs(((preferred - float(hue) + 180.0) % 360.0) - 180.0)
    tuned = np.exp(-(delta ** 2) / (2.0 * 35.0 ** 2))
    return (float(brightness) * tuned).astype(np.float32)
