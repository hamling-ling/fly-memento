"""Colour to Kenyon cells. Same rule as the first reduced model."""

from __future__ import annotations

import numpy as np

from brain.coding import pn_code
from brain.tagless import constants as C


class KenyonCode:
    """100 Kenyon cells, 4 claws each, k-winners with k = 10.

    Claws are drawn from the seed. This is the first model's sparse code,
    not a subsample of the MaleCNS PN-to-KC matrix. The MaleCNS file in
    ``data/`` has olfactory projection neurons, not the 9 colour channels
    used here. Compartment readout weights remain the MaleCNS-derived
    gains already stored with the first model.
    """

    def __init__(self, seed: int = 0):
        rng = np.random.default_rng(int(seed) + 1000)
        self.idx = np.stack(
            [rng.choice(C.N_PN, C.N_CLAWS, replace=False) for _ in range(C.N_KC)]
        ).astype(np.uint8)
        self.jitter = rng.random(C.N_KC).astype(np.float32)
        self.n_kc = C.N_KC
        self.k = C.K_ACTIVE

    def kenyon(self, hue, brightness=0.5) -> np.ndarray:
        if hue is None or brightness <= 0.0:
            return np.zeros(self.n_kc, np.float32)
        pn = pn_code([brightness], [hue])
        total = float(pn[8])
        if total < C.KC_FLOOR:
            return np.zeros(self.n_kc, np.float32)
        coded = np.asarray(pn[: C.N_PN], dtype=np.float32) / total
        drive = coded[self.idx].sum(axis=1) + 1e-4 * self.jitter
        threshold = np.partition(drive, -self.k)[-self.k]
        return (drive >= threshold).astype(np.float32)
