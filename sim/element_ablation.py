"""Diagnostic molecular ablations. The frozen prototype step is not edited.

``w_linear`` drops the ``(1 - w)`` factor. ``pam_maint`` false sets the
continuous PAM maintenance and the PAM supply feedback to zero. Defaults
match ``Molecular.step``.
"""

from __future__ import annotations

import numpy as np

from brain.nextgen import constants as C
from brain.nextgen.molecular import Molecular, _sat


class DiagnosticMolecular(Molecular):
    def __init__(self, base: Molecular, w_linear: bool = False, pam_maint: bool = True):
        self.__dict__.update(base.__dict__)
        self.w_linear = bool(w_linear)
        self.pam_maint = bool(pam_maint)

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
            forget_dan = max(float(ongoing_dan), max(dan, 0.0))
            self.S[c] += dt * (
                C.K_S * q * (1.0 - self.S[c])
                - self.S[c] / C.TAU_S_MIN
                - C.K_F * forget_dan * self.S[c]
            )
            rise = np.maximum(q - C.THETA_T, 0.0)
            f_pam = _sat(dan_pam, 0.20) if family == "PAM" and self.pam_maint else 0.0
            maint = C.K_MAINT if self.pam_maint else 0.0
            d_t = (
                C.K_T * rise * (1.0 - self.T[c])
                - self.T[c] / self.tau_tag
                + maint * f_pam * self.T[c] * (1.0 - self.T[c])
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
        raw = beta @ self.q
        pam_rows = self.dan_of_comp == "PAM"
        if self.pam_maint and np.any(pam_rows):
            local = np.maximum(self.T[pam_rows], self.S[pam_rows]).mean(axis=0)
            raw = raw + C.K_PAM_FB * _sat(dan_pam, 0.20) * local
        w_drive = raw / (raw + C.THETA_W)
        growth = C.K_W * w_drive if self.w_linear else C.K_W * w_drive * (1.0 - self.w)
        self.w += dt / C.TAU_W_MIN * (-self.w + growth)
        np.clip(self.w, 0.0, 1.0, out=self.w)

        if self.chi_mode == "quiet":
            chi = 1.0 / (1.0 + (self.r_bar / C.THETA_CHI) ** C.P_CHI)
        else:
            chi = C.CHI_FIXED
        if self.placais_gate:
            quiet_f = 1.0 if quiet else 0.0
            osc = _sat(self.z, C.THETA_Z) if self.interval_oscillation else 0.0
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


def apply_ablation(brain, w_linear: bool = False, pam_maint: bool = True) -> None:
    if not w_linear and pam_maint:
        return
    brain.mol = DiagnosticMolecular(brain.mol, w_linear=w_linear, pam_maint=pam_maint)
