"""Stage 1: current Kenyon-cell code, tag consolidation instead of the window."""

from __future__ import annotations

import numpy as np

from brain.coding import pn_code
from brain.constants import N_COMPARTMENTS, N_KC
from brain.dan import DAN2
from brain.memory import MB
from brain.nextgen import constants as C
from brain.nextgen.molecular import Molecular
from brain.sets import NORMS, OSC_SETS


class Stage1Brain:
    """Keeps the first model's random claws and k-winners.

    The 10 min window, the rest-length gate, and the imposed fatigue jump
    are not used. Long-term memory comes from tags and protein capture.
    """

    def __init__(self, seed: int = 0, protein_synthesis: bool = True, chi_mode: str = "fixed"):
        self.rng = np.random.default_rng(int(seed) + 1000)
        self.mb = MB(self.rng, np.array([0.21, 0.46, 0.33], np.float32), norm=NORMS[seed % 4])
        self.mol = Molecular(N_KC, N_COMPARTMENTS, np.array(["PPL1"] * N_COMPARTMENTS))
        self.mol.protein_synthesis = protein_synthesis
        self.mol.chi_mode = chi_mode
        osc = OSC_SETS[seed % len(OSC_SETS)]
        self.norm = NORMS[seed % len(NORMS)]
        self.dan = DAN2(*osc, eps=0.1, osc=True)
        self.t_bio = 0.0
        self.us_ext = 0.0
        self.last_shock = -1.0e9
        self.n_shocks = 0
        self.kenyon = np.zeros(N_KC, np.float32)
        self.hue = None

    def sense(self, hue, brightness=0.5):
        if hue is None or brightness <= 0.0:
            self.kenyon = np.zeros(N_KC, np.float32)
            self.hue = None
            return
        pn = pn_code([brightness], [hue])
        active, _salience = self.mb.kenyon(pn)
        self.kenyon = active.astype(np.float32)
        self.hue = float(hue)

    def punish(self):
        if self.t_bio - self.last_shock < C.REFRACTORY_MIN:
            return False
        self.us_ext = C.SHOCK_DRIVE
        self.last_shock = self.t_bio
        self.n_shocks += 1
        return True

    def advance(self, bio_min, dt=0.01):
        dt = min(float(dt), 0.05)
        remaining = float(bio_min)
        while remaining > 1e-12:
            step = dt if remaining > dt else remaining
            dopamine = self.dan.step(step, ext=self.us_ext)
            self.us_ext = max(0.0, self.us_ext - step * 0.4)
            rect = np.maximum(np.asarray(dopamine, np.float64) - 1.0, 0.0)
            ppl1 = float((rect[0] / self.norm["A101"] + rect[1] / self.norm["A103"]) * 0.5)
            coincidence = float(rect[0] * rect[1] / self.norm["COI"])
            shock = float(self.us_ext)
            self.mol.step(step, self.kenyon, shock, 0.0, coincidence, ppl1)
            self.t_bio += step
            remaining -= step

    def readout(self, hue):
        self.sense(hue, 0.5)
        mask = self.kenyon > 0
        # Avoidance proxy: mean depression of active cells. Stage 1 has no MBON membrane.
        dep = self.mol.depression()
        avoid = float(dep[:, mask].mean()) if np.any(mask) else 0.0
        return {
            "avoid": avoid,
            "S": self.mol.mean_on(mask, "S"),
            "ARM": self.mol.mean_on(mask, "A"),
            "LTM": self.mol.mean_on(mask, "L"),
            "tag": self.mol.mean_on(mask, "T"),
            "protein": float(self.mol.P[mask].mean()) if np.any(mask) else 0.0,
        }
