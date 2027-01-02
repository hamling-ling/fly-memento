"""Front end, tagless synapses, and MBON readout."""

from __future__ import annotations

import numpy as np

from brain.tagless import constants as C
from brain.tagless.coding import KenyonCode
from brain.tagless.ode import Params, approach_from_total, avoidance_from_total, baseline_params, scheme_params


def _advance_s(state, dt, drive, maint, params):
    """Advance S. The saturating form is off unless use_sat_s is set."""
    if params.use_sat_s:
        room = np.maximum(0.0, 1.0 - state / params.S_max)
        nxt = state + dt * (-state / params.tau_S + params.k_S * drive * room + maint)
        return np.minimum(params.S_max, np.maximum(0.0, nxt))
    return np.maximum(0.0, state + dt * (-state / params.tau_S + drive + maint))


class TaglessBrain:
    """Reduced mushroom body with tagless S x P memory.

    Punishment writes three identical compartments because the connection
    uses one DAN pulse for every compartment. Reward uses one PAM synapse
    per Kenyon cell and one shared D/U/h loop.
    """

    def __init__(self, seed: int = 0, params: Params | None = None, improved: bool = False):
        self.seed = int(seed)
        self.code = KenyonCode(seed)
        if params is None:
            params = scheme_params() if improved else baseline_params()
        self.params = params
        n = C.N_KC
        self.S = np.zeros((C.N_COMPARTMENTS, n), np.float64)
        self.A = np.zeros((C.N_COMPARTMENTS, n), np.float64)
        self.L = np.zeros((C.N_COMPARTMENTS, n), np.float64)
        self.Mlat = np.zeros((C.N_COMPARTMENTS, n), np.float64)
        self.Mtm = np.zeros((C.N_COMPARTMENTS, n), np.float64)
        self.E = np.zeros(n, np.float64)
        self.PKA = np.zeros(n, np.float64)
        self.X = np.zeros(n, np.float64)
        self.C = np.zeros(n, np.float64)
        self.Q = np.zeros(n, np.float64)
        self.P = np.zeros(n, np.float64)
        self.R_S = np.zeros(n, np.float64)
        self.R_A = np.zeros(n, np.float64)
        self.R_L = np.zeros(n, np.float64)
        self.R_Mlat = np.zeros(n, np.float64)
        self.R_Mtm = np.zeros(n, np.float64)
        self.R_E = np.zeros(n, np.float64)
        self.R_PKA = np.zeros(n, np.float64)
        self.R_X = np.zeros(n, np.float64)
        self.Trig = np.zeros(n, np.float64)
        self.R_Trig = np.zeros(n, np.float64)
        self.R_C = np.zeros(n, np.float64)
        self.R_Q = np.zeros(n, np.float64)
        self.R_P = np.zeros(n, np.float64)
        self.D = 0.0
        self.U = 0.0
        self.h = 0.0
        self.t = 0.0
        self.kenyon = np.zeros(n, np.float32)
        self.eligibility = np.zeros(n, np.float64)
        self.block_d = False

    def sense(self, hue, brightness=0.5) -> np.ndarray:
        self.kenyon = self.code.kenyon(hue, brightness)
        return self.kenyon

    def set_protein_synthesis(self, on: bool) -> None:
        self.params = self.params.copy(protein_synthesis=bool(on))
        if not on:
            self.P[:] = 0.0
            self.R_P[:] = 0.0

    def advance(self, minutes: float, punish: bool = False, reward: bool = False, eligibility: bool = False, dt: float = C.DT_MIN) -> None:
        remaining = float(minutes)
        while remaining > 1e-12:
            step = dt if remaining > dt else remaining
            self._step(step, punish=punish, reward=reward, eligibility=eligibility)
            remaining -= step

    def hold(self, hours: float) -> None:
        self.sense(None, 0.0)
        self.advance(hours * 60.0, punish=False, reward=False)

    def _step(self, dt: float, punish: bool, reward: bool, eligibility: bool) -> None:
        p = self.params
        kc = self.kenyon.astype(np.float64)
        if eligibility:
            decay = np.exp(-dt / C.TAU_E_ROBOT)
            self.eligibility = self.eligibility * decay + (1.0 - decay) * kc
            drive_kc = self.eligibility
        else:
            drive_kc = kc

        if reward:
            cs = drive_kc  # DAN_PAM = 1 during the rewarded presentation
            if self.block_d:
                self.D = 0.0
            else:
                hill = (self.U * self.U) / (self.U * self.U + p.theta * p.theta)
                # One shared loop. During a full colour presentation the
                # winner cells are 1, so their mean coincidence is the CS.
                active = kc > 0
                cs_loop = float(cs[active].mean()) if np.any(active) else 0.0
                dD = (-self.D + 5.0 * cs_loop + p.g * hill * (1.0 - self.D) - p.a_h * self.h) / 5.0
                self.D = max(0.0, self.D + dt * dD)
            self.U = max(0.0, self.U + dt * ((-self.U + self.D) / 10.0))
            self.h = max(0.0, self.h + dt * (self.D / p.tau_h - self.h / p.h_decay))
            maint = p.kappa_m * self.D * (self.R_S / (self.R_S + p.s_half))
            self.R_S = _advance_s(self.R_S, dt, cs, maint, p)
            if p.use_mtm:
                self.R_Mtm = np.maximum(0.0, self.R_Mtm + dt * (-self.R_Mtm / p.tau_M + p.k_M * self.R_S))
            # Literal reading: u = cs + D, with D shared across Kenyon cells.
            self._supply(dt, self.R_S, cs + self.D, reward=True)
            self._synapse(dt, self.R_S, self.R_A, self.R_L, self.R_P)
        elif punish:
            cs = drive_kc  # DAN = 1, KC is 0/1, so cs = KC x DAN
            # Three compartments see the same DAN in this connection.
            for c in range(C.N_COMPARTMENTS):
                self.S[c] = _advance_s(self.S[c], dt, cs, 0.0, p)
                if p.use_mtm:
                    self.Mtm[c] = np.maximum(0.0, self.Mtm[c] + dt * (-self.Mtm[c] / p.tau_M + p.k_M * self.S[c]))
            s_drive = self.S.mean(axis=0)
            self._supply(dt, s_drive, cs, reward=False)
            for c in range(C.N_COMPARTMENTS):
                self._synapse_comp(dt, c)
        else:
            # Rest: decay only. Eligibility continues if the robot trace is on.
            if eligibility:
                decay = np.exp(-dt / C.TAU_E_ROBOT)
                self.eligibility = self.eligibility * decay
            for c in range(C.N_COMPARTMENTS):
                self.S[c] = _advance_s(self.S[c], dt, 0.0, 0.0, p)
                if p.use_mtm:
                    self.Mtm[c] = np.maximum(0.0, self.Mtm[c] + dt * (-self.Mtm[c] / p.tau_M + p.k_M * self.S[c]))
            s_drive = self.S.mean(axis=0)
            self._supply(dt, s_drive, np.zeros_like(s_drive), reward=False)
            for c in range(C.N_COMPARTMENTS):
                self._synapse_comp(dt, c)
            # Reward traces also decay at rest, and the loop can continue.
            if self.block_d:
                self.D = 0.0
            else:
                hill = (self.U * self.U) / (self.U * self.U + p.theta * p.theta)
                dD = (-self.D + p.g * hill * (1.0 - self.D) - p.a_h * self.h) / 5.0
                self.D = max(0.0, self.D + dt * dD)
            self.U = max(0.0, self.U + dt * ((-self.U + self.D) / 10.0))
            self.h = max(0.0, self.h + dt * (self.D / p.tau_h - self.h / p.h_decay))
            maint = p.kappa_m * self.D * (self.R_S / (self.R_S + p.s_half))
            self.R_S = _advance_s(self.R_S, dt, 0.0, maint, p)
            if p.use_mtm:
                self.R_Mtm = np.maximum(0.0, self.R_Mtm + dt * (-self.R_Mtm / p.tau_M + p.k_M * self.R_S))
            self._supply(dt, self.R_S, np.full_like(self.R_S, self.D), reward=True)
            self._synapse(dt, self.R_S, self.R_A, self.R_L, self.R_P)
        self.t += dt

    def _supply(self, dt, s_drive, u, reward: bool) -> None:
        p = self.params
        if reward:
            PKA, X, Cvar, Q, P = self.R_PKA, self.R_X, self.R_C, self.R_Q, self.R_P
        else:
            PKA, X, Cvar, Q, P = self.PKA, self.X, self.C, self.Q, self.P
        PKA += dt * (-PKA / p.tau_PKA + p.k_pka * s_drive * (1.0 - PKA))
        np.clip(PKA, 0.0, 1.0, out=PKA)
        if p.use_mapk:
            if p.mapk_rise == "rest":
                u_on = (np.asarray(u) > 0.0).astype(X.dtype)
                X += dt * (
                    -X / p.tau_W
                    + p.rest_g * PKA * (1.0 - u_on)
                    - p.k_off * u_on * X
                )
            elif p.mapk_rise == "fixed":
                Trig = self.R_Trig if reward else self.Trig
                u_on = (np.asarray(u) > 0.0).astype(X.dtype)
                Trig += dt * (p.k_R * u_on * (1.0 - Trig) - Trig / p.tau_R)
                np.clip(Trig, 0.0, 1.0, out=Trig)
                X += dt * (
                    -X / p.tau_W
                    + p.rest_g * Trig * (1.0 - u_on)
                    - p.k_off * u_on * X
                )
            elif p.mapk_rise == "trial":
                X += dt * (-X / p.tau_W + u * (1.0 - X))
            else:
                raise ValueError(p.mapk_rise)
            np.clip(X, 0.0, 1.0, out=X)
            if p.mapk_mode == "wave":
                drive_c = p.pka_share * p.k_C * PKA + p.g_mapk * X
            else:
                drive_c = p.pka_share * p.k_C * PKA + p.g_mapk * u * (1.0 - X)
        else:
            drive_c = p.k_C * PKA
        Cvar += dt * (-Cvar / p.tau_C + drive_c * (1.0 - Cvar))
        np.clip(Cvar, 0.0, 1.0, out=Cvar)
        Q += dt * ((Cvar - Q) / p.tau_Q)
        np.maximum(Q, 0.0, out=Q)
        if p.protein_synthesis:
            P += dt * (-P / p.tau_P + Q / p.tau_P)
            np.maximum(P, 0.0, out=P)
        else:
            P[:] = 0.0

    def _synapse_comp(self, dt, c) -> None:
        p = self.params
        if p.use_capacity:
            a_room = np.maximum(0.0, p.A_max - self.A[c])
            l_room = np.maximum(0.0, p.L_max - self.L[c])
            self.A[c] = self.A[c] + dt * (
                -self.A[c] / p.tau_A + p.k_A * self.S[c] * a_room - p.k_x * self.P * self.A[c]
            )
            self.L[c] = self.L[c] + dt * (-self.L[c] / p.tau_L + p.k_L * self.S[c] * self.P * l_room)
            np.clip(self.A[c], 0.0, p.A_max, out=self.A[c])
            np.clip(self.L[c], 0.0, p.L_max, out=self.L[c])
        else:
            self.A[c] = np.maximum(
                0.0,
                self.A[c] + dt * (-self.A[c] / p.tau_A + p.k_A * self.S[c] - p.k_x * self.P * self.A[c]),
            )
            self.L[c] = np.maximum(0.0, self.L[c] + dt * (-self.L[c] / p.tau_L + p.k_L * self.S[c] * self.P))

    def _synapse(self, dt, S, A, L, P) -> None:
        p = self.params
        if p.use_capacity:
            a_room = np.maximum(0.0, p.A_max - A)
            l_room = np.maximum(0.0, p.L_max - L)
            A += dt * (-A / p.tau_A + p.k_A * S * a_room - p.k_x * P * A)
            L += dt * (-L / p.tau_L + p.k_L * S * P * l_room)
            np.clip(A, 0.0, p.A_max, out=A)
            np.clip(L, 0.0, p.L_max, out=L)
        else:
            A += dt * (-A / p.tau_A + p.k_A * S - p.k_x * P * A)
            np.maximum(A, 0.0, out=A)
            L += dt * (-L / p.tau_L + p.k_L * S * P)
            np.maximum(L, 0.0, out=L)

    def _punish_total(self, mask) -> np.ndarray:
        mid = self.Mtm if self.params.use_mtm else 0.0
        total = self.S + mid + self.A + self.L
        return total[:, mask]

    def readout(self, hue, brightness=0.5) -> dict:
        kc = self.sense(hue, brightness)
        mask = kc > 0
        if not np.any(mask):
            return {"avoid": 0.0, "approach": 0.0, "A": 0.0, "L": 0.0, "S": 0.0, "Mtm": 0.0, "total": 0.0}
        totals = self._punish_total(mask)
        # Mean over active cells, then equal compartment weights via GAINS.
        mean_c = totals.mean(axis=1)
        avoid = 0.0
        for g, tot in zip(C.GAINS, mean_c):
            avoid += float(g) * avoidance_from_total(
                float(tot), self.params.readout, self.params.readout_K, self.params.readout_n
            )
        mid = self.R_Mtm if self.params.use_mtm else 0.0
        rtot = self.R_S + mid + self.R_A + self.R_L
        approach = approach_from_total(
            float(rtot[mask].mean()), self.params.readout, self.params.readout_K, self.params.readout_n
        )
        return {
            "avoid": float(avoid),
            "approach": float(approach),
            "S": float(self.S[:, mask].mean()),
            "Mtm": float(self.Mtm[:, mask].mean()),
            "A": float(self.A[:, mask].mean()),
            "L": float(self.L[:, mask].mean()),
            "total": float(totals.mean()),
            "R_A": float(self.R_A[mask].mean()),
            "R_L": float(self.R_L[mask].mean()),
            "R_total": float(rtot[mask].mean()),
            "n_active": int(mask.sum()),
        }


def make_tagless_brain(seed=0, improved=False) -> TaglessBrain:
    return TaglessBrain(seed=seed, improved=improved)
