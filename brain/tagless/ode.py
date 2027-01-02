"""Tagless S x P dynamics for the owner's 2026-12-26 scheme.

S is both the short-term contribution and the address of the protein
supply P. There is no separate tag. M is a middle-term contribution
formed from S. The supply chain includes a MAPK occupancy state X.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from brain.tagless import constants as C


@dataclass
class Params:
    tau_S: float = C.TAU_S
    tau_A: float = C.TAU_A
    tau_L: float = C.TAU_L
    tau_M: float = C.TAU_M
    k_M: float = C.K_M
    tau_PKA: float = C.TAU_PKA
    k_pka: float = C.K_PKA
    tau_C: float = C.TAU_C
    k_C: float = C.K_C
    tau_Q: float = C.TAU_Q
    tau_P: float = C.TAU_P
    tau_W: float = C.TAU_W
    g_mapk: float = C.G_MAPK
    pka_share: float = C.PKA_SHARE
    k_A: float = C.K_A
    k_L: float = C.K_L
    k_x: float = C.K_X
    kappa_m: float = C.KAPPA_M
    g: float = C.G_LOOP
    theta: float = C.THETA_LOOP
    a_h: float = C.A_H
    tau_h: float = C.TAU_H
    h_decay: float = C.H_DECAY
    s_half: float = C.S_HALF
    protein_synthesis: bool = True
    use_mtm: bool = True
    use_mapk: bool = True
    # Readout. "clip" is the owner's min(1, x). "hill" and "exp" are the
    # smooth candidates. K is unused by the clip.
    readout: str = "clip"
    readout_K: float = 1.0
    readout_n: float = 1.0
    # Independent caps on A and L. Off by default, so the 2026-12-26
    # equations stay the default. When on, k_A and k_L multiply the
    # remaining capacity rather than acting as unbounded rates.
    use_capacity: bool = False
    A_max: float = 1.0
    L_max: float = 1.0
    # "stimulus": MAPK drives C only while u is on, as in the 2026-12-26
    # scheme. "wave": C is driven by X itself, so the drive continues
    # while the post-trial wave decays. Default stays "stimulus".
    mapk_mode: str = "stimulus"
    # MBON-side long-term component. Off by default, so P and L stay.
    # When on, P and L are not formed. E is the long-term component.
    # G is a slow CREB-like gate on E formation. The readout uses E itself.
    use_mbon_e: bool = False
    use_creb_gate: bool = True
    creb_block: bool = False
    tau_G: float = 180.0
    k_G: float = 0.05
    gate_theta: float = 0.45
    gate_n: float = 4.0
    k_E: float = 0.01
    tau_E: float = C.TAU_L
    # 0 leaves A unerased. Positive values erase A in proportion to the gate.
    k_x_gate: float = 0.0
    # "S": previous formation gate, driven by S. "X": driven by the MAPK state.
    # Default stays "S", so the earlier MBON variant is unchanged.
    gate_drive: str = "S"
    # "trial": X rises while u is on, the earlier MAPK equation.
    # "rest": X rises only while u is off, driven by the PKA residual,
    # and a trial resets X. Default stays "trial".
    mapk_rise: str = "trial"
    rest_g: float = 1.0
    k_off: float = 1.0
    # Fixed-amplitude trigger. Used only when mapk_rise == "fixed".
    # k_R is fast enough that a 1 min trial saturates the trigger.
    k_R: float = 4.0
    tau_R: float = 10.0
    # Bx-like maintenance loop. Off by default.
    # G itself is near baseline by 1 day, so the CRTC-phase drive is a
    # separate slow variable, used only when use_bx_loop is on.
    use_bx_loop: bool = False
    bx_mode: str = "e"
    k_in: float = 0.0
    k_self: float = 0.0
    bx_K: float = 0.3
    bx_n: float = 2.0
    tau_B: float = 12.0 * 60.0
    k_EB: float = 0.0
    w_B: float = 0.0
    k_crtc: float = 0.01
    tau_crtc: float = 2.0 * 24.0 * 60.0
    # Absolute-time windows, minutes from protocol start. None means open.
    din_block: tuple[float, float] | None = None
    b_block: tuple[float, float] | None = None
    # Slow-B variant. Off by default, so the previous Bx loop is unchanged.
    # When on, CRTC charging and B induction require protein synthesis,
    # and B has an extra leak bx_leak.
    bx_slow: bool = False
    bx_leak: float = 0.0
    # Delayed E. Off by default. When on, E is driven by the gate after
    # the trial ends, not by S during the trial. No new state variable.
    e_delay: bool = False
    # Wu-window E. Off by default. When on, E is driven by the CRTC-phase
    # drive after the trial ends, not by the gate directly. No new state.
    # "crtc": drive = Crtc. "crtc2": drive = Crtc^2.
    e_wu: bool = False
    e_wu_drive: str = "crtc"
    # Wu E plus B replenishment. Off by default.
    # Formation is also multiplied by the gate, so it slows as the gate closes.
    # Replenishment from B starts only after E exceeds e_repl_half.
    # A B block does not freeze the CRTC-phase drive.
    e_wu_b: bool = False
    e_repl_half: float = 0.15
    # Delayed saturating M. Off by default.
    # P_M is the precursor. M is driven by P_M and saturates at M_max.
    use_delayed_m: bool = False
    tau_Pm: float = 30.0
    k_Pm: float = 1.0
    M_max: float = 0.45
    # Saturating A. Off by default. Uses A_max only when this flag is on.
    use_sat_a: bool = False
    # Saturating S. Off by default. When on, coincidence drives S with
    # rate k_S and S cannot exceed S_max.
    use_sat_s: bool = False
    k_S: float = 1.0
    S_max: float = 1.0

    def copy(self, **kwargs) -> "Params":
        return replace(self, **kwargs)


def scheme_params() -> Params:
    return Params()


def baseline_params() -> Params:
    """2026-12-25 form, kept only so older checks can still be named."""
    return Params(use_mtm=False, use_mapk=False, pka_share=1.0, k_M=0.0)


def improved_params() -> Params:
    return scheme_params()


class SynapseState:
    """One synapse, or a broadcast stand-in when every active KC is identical."""

    def __init__(self):
        self.S = 0.0
        self.Mtm = 0.0
        self.Pm = 0.0
        self.A = 0.0
        self.L = 0.0
        self.PKA = 0.0
        self.X = 0.0
        self.C = 0.0
        self.Q = 0.0
        self.P = 0.0
        self.D = 0.0
        self.U = 0.0
        self.h = 0.0
        self.G = 0.0
        self.E = 0.0
        self.Trig = 0.0
        self.B = 0.0
        self.Crtc = 0.0
        self.t = 0.0

    def expressed(self, params: Params) -> float:
        mid = self.Mtm if params.use_mtm else 0.0
        if params.use_mbon_e:
            extra = params.w_B * self.B if params.use_bx_loop and params.bx_mode == "readout" else 0.0
            return self.S + mid + self.A + self.E + extra
        return self.S + mid + self.A + self.L


def creb_gate(g: float, params: Params) -> float:
    """Hill gate on the slow CREB-like state. Blockade forces the gate shut."""
    if params.creb_block or not params.use_creb_gate:
        return 0.0 if params.creb_block else 1.0
    if g <= 0.0:
        return 0.0
    ratio = (g / params.gate_theta) ** params.gate_n
    return float(ratio / (ratio + 1.0))


def _in_window(t: float, window: tuple[float, float] | None) -> bool:
    return window is not None and window[0] <= t < window[1]


def _clip01(x: float) -> float:
    if x < 0.0:
        return 0.0
    if x > 1.0:
        return 1.0
    return x


def step_synapse(state: SynapseState, dt: float, cs: float, params: Params, reward: bool, block_d: bool) -> None:
    """Advance one synapse by ``dt`` minutes. ``cs`` is the coincidence drive."""
    if dt <= 0.0:
        return
    p = params
    if reward:
        if block_d:
            state.D = 0.0
        else:
            hill = (state.U * state.U) / (state.U * state.U + p.theta * p.theta)
            dD = (-state.D + 5.0 * cs + p.g * hill * (1.0 - state.D) - p.a_h * state.h) / 5.0
            state.D = max(0.0, state.D + dt * dD)
        state.U = max(0.0, state.U + dt * ((-state.U + state.D) / 10.0))
        state.h = max(0.0, state.h + dt * (state.D / p.tau_h - state.h / p.h_decay))
        maint = p.kappa_m * state.D * (state.S / (state.S + p.s_half))
    else:
        maint = 0.0

    if p.use_sat_s:
        room_s = max(0.0, 1.0 - state.S / p.S_max)
        state.S = min(p.S_max, max(0.0, state.S + dt * (-state.S / p.tau_S + p.k_S * cs * room_s + maint)))
    else:
        state.S = max(0.0, state.S + dt * (-state.S / p.tau_S + cs + maint))
    if p.use_mtm:
        if p.use_delayed_m:
            state.Pm = max(0.0, state.Pm + dt * (-state.Pm / p.tau_Pm + p.k_Pm * state.S))
            room = 1.0 - state.Mtm / p.M_max
            state.Mtm = min(p.M_max, max(0.0, state.Mtm + dt * (-state.Mtm / p.tau_M + p.k_M * state.Pm * room)))
        else:
            state.Mtm = max(0.0, state.Mtm + dt * (-state.Mtm / p.tau_M + p.k_M * state.S))

    # Literal reading of the 2026-12-26 scheme: u = cs + D.
    # Punishment has D = 0, so u = cs. During a reward plateau D can
    # drive MAPK after the colour pulse has ended.
    u = cs + (state.D if reward else 0.0)

    state.PKA = _clip01(state.PKA + dt * (-state.PKA / p.tau_PKA + p.k_pka * state.S * (1.0 - state.PKA)))
    if p.use_mapk:
        if p.mapk_rise == "rest":
            u_on = 1.0 if u > 0.0 else 0.0
            d_x = (
                -state.X / p.tau_W
                + p.rest_g * state.PKA * (1.0 - u_on)
                - p.k_off * u_on * state.X
            )
            state.X = _clip01(state.X + dt * d_x)
        elif p.mapk_rise == "fixed":
            u_on = 1.0 if u > 0.0 else 0.0
            state.Trig = _clip01(
                state.Trig + dt * (p.k_R * u_on * (1.0 - state.Trig) - state.Trig / p.tau_R)
            )
            d_x = (
                -state.X / p.tau_W
                + p.rest_g * state.Trig * (1.0 - u_on)
                - p.k_off * u_on * state.X
            )
            state.X = _clip01(state.X + dt * d_x)
        elif p.mapk_rise == "trial":
            state.X = _clip01(state.X + dt * (-state.X / p.tau_W + u * (1.0 - state.X)))
        else:
            raise ValueError(p.mapk_rise)
        if p.mapk_mode == "wave":
            drive_c = p.pka_share * p.k_C * state.PKA + p.g_mapk * state.X
        elif p.mapk_mode == "stimulus":
            drive_c = p.pka_share * p.k_C * state.PKA + p.g_mapk * u * (1.0 - state.X)
        else:
            raise ValueError(p.mapk_mode)
    else:
        drive_c = p.k_C * state.PKA
    state.C = _clip01(state.C + dt * (-state.C / p.tau_C + drive_c * (1.0 - state.C)))
    state.Q = max(0.0, state.Q + dt * ((state.C - state.Q) / p.tau_Q))
    if p.protein_synthesis:
        state.P = max(0.0, state.P + dt * (-state.P / p.tau_P + state.Q / p.tau_P))
    else:
        state.P = 0.0

    if p.use_mbon_e:
        gate = creb_gate(state.G, p)
        drive_g = state.X if p.gate_drive == "X" else state.S
        if p.gate_drive not in ("S", "X"):
            raise ValueError(p.gate_drive)
        state.G = _clip01(state.G + dt * (-state.G / p.tau_G + p.k_G * drive_g * (1.0 - state.G)))
        synth = 1.0 if p.protein_synthesis else 0.0
        rest = 0.0 if (cs + (state.D if reward else 0.0)) > 0.0 else 1.0
        if p.e_wu or p.e_wu_b:
            if p.e_wu_drive == "crtc":
                drive_e = state.Crtc * rest
            elif p.e_wu_drive == "crtc2":
                drive_e = state.Crtc * state.Crtc * rest
            else:
                raise ValueError(p.e_wu_drive)
            if p.e_wu_b:
                drive_e *= gate
        elif p.e_delay:
            drive_e = gate * rest
        else:
            drive_e = state.S * gate
        d_e = -state.E / p.tau_E + p.k_E * drive_e * synth
        if p.use_bx_loop:
            blocked_b = _in_window(state.t, p.b_block)
            d_in = 0.0 if _in_window(state.t, p.din_block) else state.Crtc
            if not blocked_b:
                hill = 0.0
                if state.B > 0.0:
                    ratio = (state.B / p.bx_K) ** p.bx_n
                    hill = ratio / (ratio + 1.0)
                charge = p.k_crtc * gate * (1.0 - state.Crtc)
                induce = p.k_in * d_in * (1.0 - state.B)
                leak = 0.0
                if p.bx_slow:
                    charge *= synth
                    induce *= synth
                    leak = p.bx_leak * state.B
                state.Crtc = _clip01(state.Crtc + dt * (charge - state.Crtc / p.tau_crtc))
                state.B = _clip01(
                    state.B + dt * (
                        induce
                        + p.k_self * hill * (1.0 - state.B)
                        - state.B / p.tau_B
                        - leak
                    )
                )
            else:
                state.B = _clip01(state.B + dt * (-state.B / p.tau_B))
                if p.e_wu_b:
                    charge = p.k_crtc * gate * (1.0 - state.Crtc)
                    if p.bx_slow:
                        charge *= synth
                    state.Crtc = _clip01(state.Crtc + dt * (charge - state.Crtc / p.tau_crtc))
            if p.bx_mode == "e":
                repl = p.k_EB * state.B * (1.0 - state.E)
                if p.e_wu_b:
                    repl *= state.E / (state.E + p.e_repl_half)
                d_e += repl
        state.E = max(0.0, state.E + dt * d_e)
        a_drive = p.k_A * state.S
        if p.use_sat_a:
            a_drive *= max(0.0, 1.0 - state.A / p.A_max)
        state.A = max(0.0, state.A + dt * (-state.A / p.tau_A + a_drive - p.k_x_gate * gate * state.A))
        if p.use_sat_a:
            state.A = min(p.A_max, state.A)
        state.t += dt
        state.L = 0.0
        state.P = 0.0
    elif p.use_capacity:
        a_room = max(0.0, p.A_max - state.A)
        l_room = max(0.0, p.L_max - state.L)
        state.A = state.A + dt * (-state.A / p.tau_A + p.k_A * state.S * a_room - p.k_x * state.P * state.A)
        state.L = state.L + dt * (-state.L / p.tau_L + p.k_L * state.S * state.P * l_room)
        state.A = min(p.A_max, max(0.0, state.A))
        state.L = min(p.L_max, max(0.0, state.L))
    else:
        state.A = max(0.0, state.A + dt * (-state.A / p.tau_A + p.k_A * state.S - p.k_x * state.P * state.A))
        state.L = max(0.0, state.L + dt * (-state.L / p.tau_L + p.k_L * state.S * state.P))
    if not p.use_mbon_e:
        state.t += dt


_STATE_FIELDS = ("S", "Mtm", "A", "L", "PKA", "X", "C", "Q", "P", "D", "U", "h", "G", "E", "Trig", "B", "Crtc", "Pm")


def _copy_state(state: SynapseState) -> SynapseState:
    other = SynapseState()
    for name in _STATE_FIELDS:
        setattr(other, name, getattr(state, name))
    other.t = state.t
    return other


def _derivatives(state: SynapseState, cs: float, params: Params, reward: bool, block_d: bool) -> dict:
    """Right-hand side of the same equations that ``step_synapse`` integrates.

    Bounds are applied after a step, not inside the derivative. The default
    Euler path does not call this function.
    """
    p = params
    # A block holds D at 0, matching the Euler path. U and h still follow
    # their equations with that zero drive. Maintenance stays off.
    drive_d = 0.0 if (not reward or block_d) else state.D
    if reward and not block_d:
        hill = (state.U * state.U) / (state.U * state.U + p.theta * p.theta)
        dD = (-state.D + 5.0 * cs + p.g * hill * (1.0 - state.D) - p.a_h * state.h) / 5.0
        maint = p.kappa_m * state.D * (state.S / (state.S + p.s_half))
    else:
        dD = 0.0
        maint = 0.0
    if reward:
        dU = (-state.U + drive_d) / 10.0
        dh = drive_d / p.tau_h - state.h / p.h_decay
    else:
        dU = 0.0
        dh = 0.0
    if p.use_sat_s:
        room_s = max(0.0, 1.0 - state.S / p.S_max)
        dS = -state.S / p.tau_S + p.k_S * cs * room_s + maint
    else:
        dS = -state.S / p.tau_S + cs + maint
    if p.use_mtm and p.use_delayed_m:
        dP_M = -state.Pm / p.tau_Pm + p.k_Pm * state.S
        room = 1.0 - state.Mtm / p.M_max
        dM = -state.Mtm / p.tau_M + p.k_M * state.Pm * room
    elif p.use_mtm:
        dP_M = 0.0
        dM = -state.Mtm / p.tau_M + p.k_M * state.S
    else:
        dP_M = 0.0
        dM = 0.0
    u = cs + (drive_d if reward else 0.0)
    dPKA = -state.PKA / p.tau_PKA + p.k_pka * state.S * (1.0 - state.PKA)
    dTrig = 0.0
    if p.use_mapk:
        if p.mapk_rise == "rest":
            u_on = 1.0 if u > 0.0 else 0.0
            dX = (
                -state.X / p.tau_W
                + p.rest_g * state.PKA * (1.0 - u_on)
                - p.k_off * u_on * state.X
            )
        elif p.mapk_rise == "fixed":
            u_on = 1.0 if u > 0.0 else 0.0
            dTrig = p.k_R * u_on * (1.0 - state.Trig) - state.Trig / p.tau_R
            dX = (
                -state.X / p.tau_W
                + p.rest_g * state.Trig * (1.0 - u_on)
                - p.k_off * u_on * state.X
            )
        elif p.mapk_rise == "trial":
            dX = -state.X / p.tau_W + u * (1.0 - state.X)
        else:
            raise ValueError(p.mapk_rise)
        if p.mapk_mode == "wave":
            drive_c = p.pka_share * p.k_C * state.PKA + p.g_mapk * state.X
        elif p.mapk_mode == "stimulus":
            drive_c = p.pka_share * p.k_C * state.PKA + p.g_mapk * u * (1.0 - state.X)
        else:
            raise ValueError(p.mapk_mode)
    else:
        dX = 0.0
        drive_c = p.k_C * state.PKA
    dC = -state.C / p.tau_C + drive_c * (1.0 - state.C)
    dQ = (state.C - state.Q) / p.tau_Q
    dP = (-state.P / p.tau_P + state.Q / p.tau_P) if p.protein_synthesis else 0.0
    if p.use_mbon_e:
        gate = creb_gate(state.G, p)
        synth = 1.0 if p.protein_synthesis else 0.0
        drive_g = state.X if p.gate_drive == "X" else state.S
        if p.gate_drive not in ("S", "X"):
            raise ValueError(p.gate_drive)
        dG = -state.G / p.tau_G + p.k_G * drive_g * (1.0 - state.G)
        rest = 0.0 if u > 0.0 else 1.0
        if p.e_wu or p.e_wu_b:
            if p.e_wu_drive == "crtc":
                drive_e = state.Crtc * rest
            elif p.e_wu_drive == "crtc2":
                drive_e = state.Crtc * state.Crtc * rest
            else:
                raise ValueError(p.e_wu_drive)
            if p.e_wu_b:
                drive_e *= gate
        elif p.e_delay:
            drive_e = gate * rest
        else:
            drive_e = state.S * gate
        dE = -state.E / p.tau_E + p.k_E * drive_e * synth
        a_drive = p.k_A * state.S
        if p.use_sat_a:
            a_drive *= max(0.0, 1.0 - state.A / p.A_max)
        dA = -state.A / p.tau_A + a_drive - p.k_x_gate * gate * state.A
        dB = 0.0
        dCrtc = 0.0
        if p.use_bx_loop:
            d_in = 0.0 if _in_window(state.t, p.din_block) else state.Crtc
            if _in_window(state.t, p.b_block):
                dB = -state.B / p.tau_B
                if p.e_wu_b:
                    charge = p.k_crtc * gate * (1.0 - state.Crtc)
                    if p.bx_slow:
                        charge *= synth
                    dCrtc = charge - state.Crtc / p.tau_crtc
            else:
                hill = 0.0
                if state.B > 0.0:
                    ratio = (state.B / p.bx_K) ** p.bx_n
                    hill = ratio / (ratio + 1.0)
                charge = p.k_crtc * gate * (1.0 - state.Crtc)
                induce = p.k_in * d_in * (1.0 - state.B)
                leak = 0.0
                if p.bx_slow:
                    charge *= synth
                    induce *= synth
                    leak = p.bx_leak * state.B
                dCrtc = charge - state.Crtc / p.tau_crtc
                dB = (
                    induce
                    + p.k_self * hill * (1.0 - state.B)
                    - state.B / p.tau_B
                    - leak
                )
            if p.bx_mode == "e":
                repl = p.k_EB * state.B * (1.0 - state.E)
                if p.e_wu_b:
                    repl *= state.E / (state.E + p.e_repl_half)
                dE += repl
        dL = 0.0
        dP = 0.0
    elif p.use_capacity:
        a_room = max(0.0, p.A_max - state.A)
        l_room = max(0.0, p.L_max - state.L)
        dA = -state.A / p.tau_A + p.k_A * state.S * a_room - p.k_x * state.P * state.A
        dL = -state.L / p.tau_L + p.k_L * state.S * state.P * l_room
        dG = 0.0
        dE = 0.0
        dB = 0.0
        dCrtc = 0.0
    else:
        dA = -state.A / p.tau_A + p.k_A * state.S - p.k_x * state.P * state.A
        dL = -state.L / p.tau_L + p.k_L * state.S * state.P
        dG = 0.0
        dE = 0.0
        dB = 0.0
        dCrtc = 0.0
    return {
        "S": dS, "Mtm": dM, "A": dA, "L": dL, "PKA": dPKA, "X": dX,
        "C": dC, "Q": dQ, "P": dP, "D": dD, "U": dU, "h": dh, "G": dG, "E": dE,
        "Trig": dTrig,
        "B": dB,
        "Crtc": dCrtc,
        "Pm": dP_M,
    }


def _apply_bounds(state: SynapseState, params: Params) -> None:
    state.S = max(0.0, state.S)
    if params.use_sat_s:
        state.S = min(params.S_max, state.S)
    state.Mtm = max(0.0, state.Mtm)
    state.Pm = max(0.0, state.Pm)
    if params.use_delayed_m:
        state.Mtm = min(params.M_max, state.Mtm)
    state.PKA = _clip01(state.PKA)
    state.X = _clip01(state.X)
    state.C = _clip01(state.C)
    state.Q = max(0.0, state.Q)
    state.P = max(0.0, state.P) if params.protein_synthesis else 0.0
    state.D = max(0.0, state.D)
    state.U = max(0.0, state.U)
    state.h = max(0.0, state.h)
    state.G = _clip01(state.G)
    state.E = max(0.0, state.E)
    state.Trig = _clip01(state.Trig)
    state.B = _clip01(state.B)
    state.Crtc = _clip01(state.Crtc)
    if params.use_mbon_e:
        state.A = max(0.0, state.A)
        if params.use_sat_a:
            state.A = min(params.A_max, state.A)
        state.L = 0.0
        state.P = 0.0
    elif params.use_capacity:
        state.A = min(params.A_max, max(0.0, state.A))
        state.L = min(params.L_max, max(0.0, state.L))
    else:
        state.A = max(0.0, state.A)
        state.L = max(0.0, state.L)


def step_synapse_rk4(state: SynapseState, dt: float, cs: float, params: Params, reward: bool, block_d: bool) -> None:
    """Classical RK4 step. ``cs`` is held constant across the step."""
    if dt <= 0.0:
        return
    if reward and block_d:
        state.D = 0.0
    y0 = _copy_state(state)
    k1 = _derivatives(y0, cs, params, reward, block_d)
    y1 = _copy_state(y0)
    for name in _STATE_FIELDS:
        setattr(y1, name, getattr(y0, name) + 0.5 * dt * k1[name])
    k2 = _derivatives(y1, cs, params, reward, block_d)
    y2 = _copy_state(y0)
    for name in _STATE_FIELDS:
        setattr(y2, name, getattr(y0, name) + 0.5 * dt * k2[name])
    k3 = _derivatives(y2, cs, params, reward, block_d)
    y3 = _copy_state(y0)
    for name in _STATE_FIELDS:
        setattr(y3, name, getattr(y0, name) + dt * k3[name])
    k4 = _derivatives(y3, cs, params, reward, block_d)
    for name in _STATE_FIELDS:
        value = getattr(y0, name) + (dt / 6.0) * (k1[name] + 2.0 * k2[name] + 2.0 * k3[name] + k4[name])
        setattr(state, name, value)
    state.t = y0.t + dt
    if reward and block_d:
        state.D = 0.0
    _apply_bounds(state, params)


def depression_fraction(total: float, form: str = "clip", K: float = 1.0, n: float = 1.0) -> float:
    """Map the component sum onto a depression fraction in [0, 1).

    ``clip`` is the previous hard ceiling. ``hill`` is x/(x+K). ``exp`` is
    1-exp(-x/K). ``hilln`` is x^n/(x^n+K^n). Smooth forms approach 1 only
    as x grows without bound. ``n`` is used only by ``hilln``.
    """
    x = max(0.0, float(total))
    if form == "clip":
        return min(1.0, x)
    if K <= 0.0:
        raise ValueError("readout K must be positive")
    if form == "hill":
        return x / (x + K)
    if form == "exp":
        return 1.0 - float(np.exp(-x / K))
    if form == "hilln":
        if n <= 0.0:
            raise ValueError("Hill coefficient must be positive")
        if x == 0.0:
            return 0.0
        ratio = (x / K) ** n
        return float(ratio / (ratio + 1.0))
    raise ValueError(form)


def avoidance_from_total(total: float, form: str = "clip", K: float = 1.0, n: float = 1.0) -> float:
    return C.DELTA * depression_fraction(total, form, K, n)


def approach_from_total(total: float, form: str = "clip", K: float = 1.0, n: float = 1.0) -> float:
    return C.APPROACH_GAIN * C.DELTA * depression_fraction(total, form, K, n)


def run_protocol(
    intervals,
    params: Params | None = None,
    reward: bool = False,
    block: tuple[float, float] | None = None,
    hold_min: float = 24.0 * 60.0,
    dt: float = C.DT_MIN,
    cs_fn=None,
    method: str = "euler",
) -> dict:
    """Integrate one synapse.

    ``intervals`` is a list of ``(t0, t1)`` during which coincidence is 1,
    unless ``cs_fn(t)`` is given. Times are minutes from protocol start.
    ``block`` is an absolute-time window where reward D is held at 0.
    Retention is measured from the end of the last interval.
    """
    params = scheme_params() if params is None else params
    state = SynapseState()
    t_end = 0.0
    for t0, t1 in intervals:
        if t1 > t_end:
            t_end = float(t1)
    t_stop = t_end + float(hold_min)
    t = 0.0
    plateau_end = None
    n = int(np.ceil(t_stop / dt - 1e-12))
    for i in range(n):
        # RK4 uses the step index so pulse edges do not drift. The default
        # Euler path keeps the historical accumulated clock.
        t_eval = (i * dt) if method == "rk4" else t
        if cs_fn is not None:
            cs = float(cs_fn(t_eval))
        else:
            cs = 0.0
            for t0, t1 in intervals:
                if t0 <= t_eval < t1:
                    cs = 1.0
                    break
        block_d = bool(block is not None and block[0] <= t_eval < block[1])
        if method == "rk4":
            step_synapse_rk4(state, dt, cs, params, reward=reward, block_d=block_d)
        elif method == "euler":
            step_synapse(state, dt, cs, params, reward=reward, block_d=block_d)
        else:
            raise ValueError(method)
        t += dt
        if reward and state.D > 0.1:
            plateau_end = t
    total = state.expressed(params)
    return {
        "S": state.S,
        "Mtm": state.Mtm,
        "Pm": state.Pm,
        "A": state.A,
        "L": state.L,
        "E": state.E,
        "G": state.G,
        "B": state.B,
        "Crtc": state.Crtc,
        "P": state.P,
        "X": state.X,
        "D": state.D,
        "h": state.h,
        "total": total,
        "avoid": avoidance_from_total(total, params.readout, params.readout_K, params.readout_n),
        "approach": approach_from_total(total, params.readout, params.readout_K, params.readout_n),
        "plateau_end": plateau_end,
        "t_train_end": t_end,
        "t": t,
    }


def spaced_intervals(n=C.N_TRIALS, cs=C.CS_MIN, rest=C.REST_SPACED):
    out = []
    t = 0.0
    for i in range(n):
        out.append((t, t + cs))
        t += cs
        if i < n - 1:
            t += rest
    return out


def massed_intervals(duration=C.MASSED_CONTINUOUS_MIN):
    return [(0.0, float(duration))]


def once_intervals(cs=C.CS_MIN):
    return [(0.0, float(cs))]


def rest_intervals(n, rest, cs=C.CS_MIN):
    if rest <= 0.0:
        return massed_intervals(n * cs)
    return spaced_intervals(n=n, cs=cs, rest=rest)
