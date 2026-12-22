"""Integrated next-generation mushroom body.

Inputs are sensory drive, punishment, reward, and elapsed time. The brain
is not given trial boundaries, rest length, or a spaced/massed label.
"""

from __future__ import annotations

import numpy as np

from brain.dan import DAN2
from brain.nextgen import constants as C
from brain.nextgen.connectome import build_network
from brain.nextgen.electrical import mbon_from_rates, run_episode
from brain.nextgen.molecular import Molecular
from brain.nextgen.sensory import pn_drive
from brain.sets import NORMS, OSC_SETS


class NextBrain:
    def __init__(
        self,
        seed: int = 0,
        n_kc: int | None = C.N_KC_PROTOTYPE,
        shuffle: str | None = None,
        apl_on: bool = True,
        compression: float = C.DEFAULT_COMPRESSION,
        chi_mode: str = "fixed",
        protein_synthesis: bool = True,
        tau_tag: float = C.TAU_TAG_MIN,
        kc_representation: str = "membrane",
        placais_gate: bool = False,
        interval_oscillation: bool = True,
        shuffle_seed: int = 7,
        loop_feedback: bool = True,
        loop_adapt_min: float = C.TAU_LOOP_ADAPT_MIN,
    ):
        self.seed = int(seed)
        self.compression = float(compression)
        self.apl_on = bool(apl_on)
        self.kc_representation = kc_representation
        self.net = build_network(n_kc=n_kc, seed=seed, shuffle=shuffle, shuffle_seed=shuffle_seed)
        dan_of_comp = []
        for name in self.net["compartments"]:
            families = self.net["mbon_dan"][self.net["mbon_comp"] == self.net["compartments"].index(name)]
            # Majority DAN family of MBONs in this compartment label.
            if len(families) == 0:
                dan_of_comp.append("other")
            else:
                vals, counts = np.unique(families, return_counts=True)
                dan_of_comp.append(str(vals[int(np.argmax(counts))]))
        self.dan_of_comp = np.array(dan_of_comp)
        self.mol = Molecular(self.net["n_kc"], self.net["n_comp"], self.dan_of_comp)
        self.mol.chi_mode = chi_mode
        self.mol.protein_synthesis = bool(protein_synthesis)
        self.mol.tau_tag = float(tau_tag)
        self.mol.placais_gate = bool(placais_gate)
        self.mol.interval_oscillation = bool(interval_oscillation)
        self.placais_gate = bool(placais_gate)

        osc = OSC_SETS[int(seed) % len(OSC_SETS)]
        self.norm = NORMS[int(seed) % len(NORMS)]
        self.dan = DAN2(*osc, eps=0.1, osc=True)
        self.t_bio = 0.0
        self.pam = 0.0
        self.mbon_a1 = 0.0
        self.pam_adapt = 0.0
        self.loop_feedback = bool(loop_feedback)
        self.loop_adapt_min = float(loop_adapt_min)
        self._a1_mbon = np.flatnonzero(self.net["mbon_type"] == "MBON07")
        self._a1_comp = (
            int(self.net["compartments"].index("a1"))
            if "a1" in self.net["compartments"]
            else None
        )
        self.us_ext = 0.0
        self.last_shock = -1.0e9
        self.last_reward = -1.0e9
        self.n_shocks = 0
        self.n_rewards = 0
        self._cache = {}
        self.hue = None
        self.brightness = 0.0
        self.kc_rate = np.zeros(self.net["n_kc"], np.float32)
        self._refresh_code()

    def _code_key(self):
        return (None if self.hue is None else round(float(self.hue), 3), round(float(self.brightness), 4), self.apl_on)

    def _refresh_code(self) -> None:
        key = self._code_key()
        if key in self._cache:
            self.kc_rate = self._cache[key]
            return
        pn = pn_drive(self.net["pn_type"], self.hue, self.brightness)
        if self.kc_representation == "membrane":
            episode = run_episode(self.net, pn, apl_on=self.apl_on, seed=self.seed)
            rate = episode["kc_rate"]
        else:
            # Stage-1 path is handled by Stage1Brain. This fallback keeps a
            # sparse code if someone asks for it on the connectome brain.
            drive = self.net["pn_kc"] @ pn
            k = max(1, int(round(0.08 * self.net["n_kc"])))
            thresh = np.partition(drive, -k)[-k]
            rate = (drive >= thresh).astype(np.float32) * 0.2
        self._cache[key] = rate.astype(np.float32)
        self.kc_rate = self._cache[key]

    def sense(self, hue: float | None, brightness: float = 0.5) -> None:
        self.hue = None if hue is None or brightness <= 0.0 else float(hue)
        self.brightness = 0.0 if self.hue is None else float(brightness)
        self._refresh_code()

    def punish(self) -> bool:
        if self.t_bio - self.last_shock < C.REFRACTORY_MIN:
            return False
        self.us_ext = C.SHOCK_DRIVE
        self.last_shock = self.t_bio
        self.n_shocks += 1
        return True

    def reward(self) -> bool:
        if self.t_bio - self.last_reward < C.REFRACTORY_MIN:
            return False
        self.pam = C.PAM_PULSE
        self.last_reward = self.t_bio
        self.n_rewards += 1
        return True

    def _dan_levels(self, dt: float) -> tuple[float, float, float, float]:
        # DAN2 native step equals one biological minute at compression 1 of
        # the first model. Keep that mapping; it is not a membrane constant.
        dopamine = self.dan.step(dt, ext=self.us_ext)
        shock = float(self.us_ext)
        # Pulse lasts a few seconds, inside the 5 s shock interval and inside
        # the punished presentation. It is not a protocol label.
        self.us_ext = max(0.0, self.us_ext - dt * 20.0)
        rect = np.maximum(np.asarray(dopamine, np.float64) - 1.0, 0.0)
        ongoing = float((rect[0] / self.norm["A101"] + rect[1] / self.norm["A103"]) * 0.5)
        coincidence = float(rect[0] * rect[1] / self.norm["COI"])
        # Shock-evoked dopamine raises a slow suppression state. Spontaneous
        # oscillation itself does not. Recovery is continuous; the brain is
        # not told that a rest has started.
        if self.placais_gate:
            if shock > 0.2:
                self.mol.sigma += dt / C.TAU_SIGMA_RISE_MIN * (1.0 - self.mol.sigma)
            else:
                self.mol.sigma += dt / C.TAU_PHI_MIN * (-self.mol.sigma)
            self.mol.sigma = float(min(1.0, max(0.0, self.mol.sigma)))
            self.mol.phi[:] = self.mol.sigma
            remain = C.OSC_FLOOR + (1.0 - C.OSC_FLOOR) * (1.0 - self.mol.sigma)
            self.dan.off = -C.B_PHI * (1.0 - remain)
            coincidence *= remain
        else:
            # PR #20 path: phi follows dopamine excess and recovers in 20 min.
            self.dan.off = -C.B_PHI * float(self.phi_mean())
            excess = np.maximum(rect / np.array([self.norm["A101"], self.norm["A103"]]) - 1.0, 0.0)
            self.mol.phi += dt / 20.0 * (
                -self.mol.phi + C.ALPHA_PHI * excess * (1.0 - self.mol.phi)
            )
        self._step_pam_loop(dt)
        # Plasticity is gated by the US pulse. Ongoing oscillation forgets
        # and supplies coincidence, but does not by itself write a new colour.
        punish_dan = shock
        return punish_dan, float(self.pam), coincidence, ongoing

    def _a1_drive(self) -> float:
        """Feedforward MBON-alpha1 drive from the current KC rate.

        Darkness sets the KC rate to 0, so this drive is 0 at rest. The
        recurrent MBON state can still be held up by PAM.
        """
        if self._a1_mbon.size == 0:
            return 0.0
        depression = self.mol.depression()
        u = mbon_from_rates(self.net, self.kc_rate, depression)
        drive = np.maximum(u[self._a1_mbon] - C.E_L, 0.0)
        return float(drive.mean())

    def _a1_tag(self) -> float:
        # The recurrent gate reads the alpha1 tag only while that
        # compartment is a PAM compartment. A valence shuffle can move the
        # PAM label off alpha1; punishment must not then open the loop.
        if self._a1_comp is None or self.dan_of_comp[self._a1_comp] != "PAM":
            return 0.0
        return float(np.max(self.mol.T[self._a1_comp]))

    def _step_pam_loop(self, dt: float) -> None:
        # Continuous closed loop. No reward means the alpha1 tag stays 0,
        # so MBON drive cannot raise PAM. Cutting MBON-to-PAM feedback
        # leaves only the short intrinsic decay.
        drive = self._a1_drive()
        tag = self._a1_tag()
        feedback = 0.0
        if self.loop_feedback:
            feedback = (
                C.K_MBON_TO_PAM
                * self.mbon_a1
                * (tag / (tag + 0.20))
                * max(0.0, 1.0 - self.pam_adapt)
            )
        self.pam += dt / C.TAU_PAM_MIN * (-self.pam + feedback)
        self.pam = max(0.0, float(self.pam))
        recurrent = C.K_PAM_TO_MBON * (self.pam / (self.pam + 0.20))
        self.mbon_a1 += dt / C.TAU_MBON_A1_MIN * (-self.mbon_a1 + drive + recurrent)
        self.mbon_a1 = max(0.0, float(self.mbon_a1))
        load = (self.pam / (self.pam + 0.20)) / self.loop_adapt_min
        recover = self.pam_adapt / C.TAU_LOOP_RECOVER_MIN
        self.pam_adapt += dt * (load - recover)
        self.pam_adapt = float(min(1.0, max(0.0, self.pam_adapt)))

    def phi_mean(self) -> float:
        return float(np.mean(self.mol.phi))

    def advance(self, bio_min: float, dt: float = 0.05) -> None:
        # Eligibility uses an exact linear update. Keep the step short enough
        # for the shock pulse and the DAN oscillator.
        dt = min(float(dt), 0.05)
        remaining = float(bio_min)
        while remaining > 1e-12:
            step = dt if remaining > dt else remaining
            ppl1, pam, coincidence, ongoing = self._dan_levels(step)
            quiet = self.brightness <= 0.0
            self.mol.step(step, self.kc_rate, ppl1, pam, coincidence, ongoing, quiet=quiet)
            self.t_bio += step
            remaining -= step

    def readout(self, hue: float | None, brightness: float = 0.5) -> dict:
        previous = (self.hue, self.brightness)
        self.sense(hue, brightness)
        depression = self.mol.depression()
        u = mbon_from_rates(self.net, self.kc_rate, depression)
        role = self.net["mbon_role"]
        approach_u = float(u[role == "approach"].mean()) if np.any(role == "approach") else 0.0
        avoid_u = float(u[role == "avoid"].mean()) if np.any(role == "avoid") else 0.0
        # Positive valence: approach MBONs high relative to avoidance MBONs.
        valence = approach_u - avoid_u
        mask = self.kc_rate > 0.0
        ppl1 = self.dan_of_comp == "PPL1"
        pam = self.dan_of_comp == "PAM"

        def family_mean(attr, family_mask):
            values = getattr(self.mol, attr)
            if not np.any(family_mask):
                return 0.0
            block = values[family_mask]
            if float(np.sum(mask)) == 0.0:
                return float(block.mean())
            return float(block[:, mask].mean())

        result = {
            "valence": valence,
            "approach_u": approach_u,
            "avoid_u": avoid_u,
            "frac_active": float(np.mean(mask)),
            "S": family_mean("S", ppl1),
            "ARM": family_mean("A", ppl1),
            "LTM": family_mean("L", ppl1),
            "S_pam": family_mean("S", pam),
            "ARM_pam": family_mean("A", pam),
            "LTM_pam": family_mean("L", pam),
            "tag": self.mol.mean_on(mask, "T"),
            "protein": float(self.mol.P[mask].mean()) if np.any(mask) else float(self.mol.P.mean()),
            "mrna": float(self.mol.M[mask].mean()) if np.any(mask) else float(self.mol.M.mean()),
            "creb": float(self.mol.X[mask].mean()) if np.any(mask) else float(self.mol.X.mean()),
            "z": float(self.mol.z),
            "phi": self.phi_mean(),
            "shocks": self.n_shocks,
            "rewards": self.n_rewards,
        }
        self.sense(previous[0], previous[1] if previous[0] is not None else 0.0)
        return result


def make_next_brain(seed: int = 0, **kwargs) -> NextBrain:
    return NextBrain(seed, **kwargs)
