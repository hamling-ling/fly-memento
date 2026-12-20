"""Tag, CREB supply chain, ARM, and long-term capture.

The brain is not told trial boundaries, rest length, or spaced/massed labels.
"""

from __future__ import annotations

import numpy as np

from brain.nextgen import constants as C


def _sat(x, theta):
    x = np.maximum(x, 0.0)
    return x / (x + theta)


class Molecular:
    def __init__(self, n_kc: int, n_comp: int, dan_of_comp: np.ndarray):
        self.n_kc = n_kc
        self.n_comp = n_comp
        self.dan_of_comp = np.asarray(dan_of_comp)
        self.e = np.zeros(n_kc, np.float32)
        self.q = np.zeros((n_comp, n_kc), np.float32)
        self.S = np.zeros((n_comp, n_kc), np.float32)
        self.T = np.zeros((n_comp, n_kc), np.float32)
        self.A = np.zeros((n_comp, n_kc), np.float32)
        self.L = np.zeros((n_comp, n_kc), np.float32)
        self.w = np.zeros(n_kc, np.float32)
        self.X = np.zeros(n_kc, np.float32)
        self.R = np.zeros(n_kc, np.float32)
        self.M = np.zeros(n_kc, np.float32)
        self.P = np.zeros(n_kc, np.float32)
        self.z = 0.0
        self.r_bar = 0.0
        self.phi = np.zeros(2, np.float32)
        self.protein_synthesis = True
        self.chi_mode = "fixed"  # "fixed" -> chi = 1; "quiet" -> sensory quiet
        self.alpha_r = C.ALPHA_R
        self.tau_tag = C.TAU_TAG_MIN
        self.consume_tag = False
        # Previous PR #20 drive stays available for the identical comparison.
        self.placais_gate = False
        self.interval_oscillation = True
        self.sigma = 0.0

    def depression(self) -> np.ndarray:
        d = 1.0 - (1.0 - C.DELTA_S * self.S) * (1.0 - C.DELTA_A * self.A) * (
            1.0 - C.DELTA_L * self.L
        )
        return np.clip(d, 0.0, 1.0).astype(np.float32)

    def step(
        self,
        dt: float,
        kc_rate: np.ndarray,
        dan_ppl1: float,
        dan_pam: float,
        coincidence: float,
        ongoing_dan: float = 0.0,
        quiet: bool = False,
    ) -> None:
        if dt <= 0.0:
            return
        rate = np.asarray(kc_rate, np.float32)
        # Exact update of the linear eligibility filter, stable at rest steps.
        decay_e = float(np.exp(-dt / C.TAU_E_MIN))
        self.e = self.e * decay_e + (1.0 - decay_e) * _sat(rate, C.THETA_E)
        decay_z = float(np.exp(-dt / C.TAU_Z_MIN))
        self.z = self.z * decay_z + (1.0 - decay_z) * coincidence
        mean_rate = float(rate.mean()) if rate.size else 0.0
        decay_r = float(np.exp(-dt / C.TAU_RBAR_MIN))
        self.r_bar = self.r_bar * decay_r + (1.0 - decay_r) * mean_rate

        f_e = _sat(self.e, C.THETA_E)
        for c in range(self.n_comp):
            family = self.dan_of_comp[c]
            if family == "PPL1":
                dan = dan_ppl1
            elif family == "PAM":
                dan = dan_pam
            else:
                dan = 0.0
            f_d = _sat(dan, 0.20)
            target = f_d * f_e
            decay_q = float(np.exp(-dt / C.TAU_Q_MIN))
            self.q[c] = self.q[c] * decay_q + (1.0 - decay_q) * target

            q = self.q[c]
            # Short-term component. Ongoing dopamine forgets it.
            forget_dan = max(float(ongoing_dan), max(dan, 0.0))
            self.S[c] += dt * (
                C.K_S * q * (1.0 - self.S[c])
                - self.S[c] / C.TAU_S_MIN
                - C.K_F * forget_dan * self.S[c]
            )
            rise = np.maximum(q - C.THETA_T, 0.0)
            # Continuous maintenance. f_pam is 0 when dan_pam is 0, so the
            # tag then decays only with tau_tag. No threshold switch.
            f_pam = _sat(dan_pam, 0.20) if family == "PAM" else 0.0
            d_t = (
                C.K_T * rise * (1.0 - self.T[c])
                - self.T[c] / self.tau_tag
                + C.K_MAINT * f_pam * self.T[c] * (1.0 - self.T[c])
            )
            if self.consume_tag:
                d_t = d_t - 0.4 * self.T[c] * self.P
            self.T[c] += dt * d_t
            self.A[c] += dt * (
                C.K_A * q * C.O_ARM * (1.0 - self.A[c])
                - self.A[c] / C.TAU_ARM_MIN
                - C.K_E * max(self.z - C.Z_REST, 0.0) * self.A[c]
            )
            self.L[c] += dt * (
                C.K_L * self.T[c] * self.P * (1.0 - self.L[c])
                - self.L[c] / C.TAU_L_MIN
            )

        np.clip(self.S, 0.0, 1.0, out=self.S)
        np.clip(self.T, 0.0, 1.0, out=self.T)
        np.clip(self.A, 0.0, 1.0, out=self.A)
        np.clip(self.L, 0.0, 1.0, out=self.L)

        beta = np.array(
            [
                C.BETA_PPL1 if fam == "PPL1" else C.BETA_PAM if fam == "PAM" else 0.0
                for fam in self.dan_of_comp
            ],
            np.float32,
        )
        # Saturating local trace. Drive is bounded by the compartment count
        # only through beta, and (1-w) stops massed cycles from stacking w
        # above the spaced trace.
        raw = beta @ self.q
        # Sustained PAM dopamine keeps supply coupled to already potentiated
        # PAM synapses. The term is continuous and vanishes with dan_pam.
        pam_rows = self.dan_of_comp == "PAM"
        if np.any(pam_rows):
            local = np.maximum(self.T[pam_rows], self.S[pam_rows]).mean(axis=0)
            raw = raw + C.K_PAM_FB * _sat(dan_pam, 0.20) * local
        w_drive = raw / (raw + C.THETA_W)
        self.w += dt / C.TAU_W_MIN * (-self.w + C.K_W * w_drive * (1.0 - self.w))
        np.clip(self.w, 0.0, 1.0, out=self.w)

        if self.chi_mode == "quiet":
            chi = 1.0 / (1.0 + (self.r_bar / C.THETA_CHI) ** C.P_CHI)
        else:
            chi = C.CHI_FIXED
        if self.placais_gate:
            # Quiet means the brain currently receives no sensory drive.
            # That is a sensory input, not a rest-length or trial label.
            quiet_f = 1.0 if quiet else 0.0
            osc = _sat(self.z, C.THETA_Z) if self.interval_oscillation else 0.0
            # Reward keeps its own PAM drive, which Plaçais did not test.
            pam_drive = _sat(float(dan_pam), 0.20)
            u = self.w * max(quiet_f * osc, pam_drive)
        else:
            u = chi * self.w * _sat(self.z, C.THETA_Z)
        self.X += dt / C.TAU_X_MIN * (-self.X + u)
        self.R += dt / C.TAU_R_MIN * (-self.R + self.alpha_r * u)
        drive_x = np.maximum(self.X - C.THETA_X, 0.0)
        hill = drive_x ** C.N_HILL / (C.K_X ** C.N_HILL + drive_x ** C.N_HILL)
        repress = 1.0 / (1.0 + self.R / C.K_R)
        self.M += dt / C.TAU_M_MIN * (-self.M + hill * repress)
        synth = C.K_P if self.protein_synthesis else 0.0
        self.P += dt / C.TAU_P_MIN * (-self.P + synth * self.M)
        np.clip(self.P, 0.0, None, out=self.P)

    def mean_on(self, mask: np.ndarray, attr: str) -> float:
        values = getattr(self, attr)
        if mask is None or float(np.sum(mask)) == 0.0:
            return float(np.mean(values))
        return float(values[:, mask].mean())
