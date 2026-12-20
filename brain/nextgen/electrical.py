"""Short real-time membrane computation. Time constants stay in milliseconds."""

from __future__ import annotations

import numpy as np

from brain.nextgen import constants as C


def run_episode(net: dict, pn: np.ndarray, apl_on: bool = True, seed: int = 0) -> dict:
    """Integrate KC LIF, graded APL, and MBON leak for ``ELECTRICAL_MS``.

    Returns time-averaged KC rate (fraction of steps spiking), APL activity,
    and MBON membrane potential at naive weights. Learning is applied later
    as a depression of KC-to-MBON drive; the KC code itself does not depend
    on those weights.
    """
    rng = np.random.default_rng(seed)
    n_kc = net["n_kc"]
    n_apl = net["n_apl"]
    n_mbon = net["n_mbon"]
    steps = int(round(C.ELECTRICAL_MS / C.DT_MS))
    v = np.full(n_kc, C.E_L, np.float32)
    adapt = np.zeros(n_kc, np.float32)
    refrac = np.zeros(n_kc, np.int16)
    apl = np.zeros(n_apl, np.float32)
    rate_trace = np.zeros(n_kc, np.float32)
    rate_acc = np.zeros(n_kc, np.float32)
    u = np.full(n_mbon, C.E_L, np.float32)
    u_acc = np.zeros(n_mbon, np.float32)
    apl_acc = np.zeros(n_apl, np.float32)

    pn_drive = (net["pn_kc"] @ pn) * C.G_PN
    # Tiny jitter so identical drives do not lock every KC together.
    pn_drive = pn_drive + (1e-4 * rng.random(n_kc)).astype(np.float32)

    dt = C.DT_MS
    # Rate trace time constant, milliseconds. APL and MBON read this rate,
    # matching the design equations, rather than a 0/1 spike.
    tau_r = 10.0
    for _ in range(steps):
        inh = np.zeros(n_kc, np.float32)
        if apl_on:
            # Same-hemisphere APL, already mixed by kappa below.
            inh = C.W_APL * (net["apl_kc"] * apl[None, :]).sum(axis=1)
        dv = (-(v - C.E_L) + pn_drive - inh - C.W_ADAPT * adapt) / C.TAU_V_MS
        v = v + dt * dv
        spiked = (v >= C.V_THRESH) & (refrac <= 0)
        v = np.where(spiked, C.V_RESET, v)
        refrac = np.where(spiked, int(round(C.REFRACTORY_MS / dt)), np.maximum(refrac - 1, 0))
        adapt = adapt + dt * (-adapt / C.TAU_ADAPT_MS) + spiked.astype(np.float32)
        spikes = spiked.astype(np.float32)
        # Convert spikes to a rate in spikes per 10 ms, order 1 when a KC fires often.
        rate_trace = rate_trace + dt * (-rate_trace / tau_r) + spikes
        rate_acc += spikes

        drive_apl = C.G_APL_IN * (net["kc_apl"] @ rate_trace)
        if n_apl == 2:
            mix = C.KAPPA_APL * (apl[::-1] - apl)
        else:
            mix = 0.0
        apl = apl + dt * ((-apl + drive_apl + mix) / C.TAU_A_MS)
        apl = np.maximum(apl, 0.0)
        apl_acc += apl

        mb_drive = C.G_MBON * (net["kc_mbon"] @ rate_trace)
        u = u + dt * ((-(u - C.E_L) + mb_drive) / C.TAU_U_MS)
        u_acc += u

    rate = rate_acc / float(steps)
    return {
        "kc_rate": rate.astype(np.float32),
        "apl": (apl_acc / float(steps)).astype(np.float32),
        "mbon_u": (u_acc / float(steps)).astype(np.float32),
        "frac_active": float(np.mean(rate > 0.0)),
        "mean_rate": float(rate.mean()),
    }


def mbon_from_rates(net: dict, kc_rate: np.ndarray, depression: np.ndarray) -> np.ndarray:
    """Steady MBON drive after compartment-specific depression.

    ``depression`` is ``(n_comp, n_kc)``. Each MBON reads the depression of
    its own compartment. The result is the leaky-integrator fixed point,
    which is the membrane potential after the fast transient.
    """
    weights = net["kc_mbon"]
    n_mbon = net["n_mbon"]
    drive = np.zeros(n_mbon, np.float32)
    for m in range(n_mbon):
        c = int(net["mbon_comp"][m])
        effective = weights[m] * (1.0 - depression[c])
        # kc_rate is spikes per ms. Scale to the same order as the episode rate trace.
        drive[m] = C.G_MBON * float(effective @ (kc_rate * 10.0))
    return (C.E_L + drive).astype(np.float32)
