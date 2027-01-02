"""Reproduction and qualitative checks for the 2026-12-26 tagless scheme."""

import numpy as np

from brain.tagless import constants as C
from brain.tagless.model import TaglessBrain
from brain.tagless.ode import (
    avoidance_from_total,
    depression_fraction,
    massed_intervals,
    once_intervals,
    run_protocol,
    scheme_params,
    spaced_intervals,
)
from brain.tagless.protocol import train_punish, train_reward


def test_front_end_is_sparse_and_seeded():
    a = TaglessBrain(0)
    b = TaglessBrain(0)
    c = TaglessBrain(1)
    red_a = a.code.kenyon(C.CS_PLUS_HUE)
    red_b = b.code.kenyon(C.CS_PLUS_HUE)
    assert int(red_a.sum()) == C.K_ACTIVE
    assert np.array_equal(red_a, red_b)
    assert not np.array_equal(a.code.idx, c.code.idx)
    blue = a.code.kenyon(C.CS_MINUS_HUE)
    assert int(blue.sum()) == C.K_ACTIVE


def test_scheme_reproduces_cxm_reward_and_massed_arm():
    p = scheme_params()
    massed = run_protocol(massed_intervals(), params=p, hold_min=24 * 60)
    cxm = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=24 * 60,
    )
    reward = run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60)
    spaced3 = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60)
    cxm3 = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=3 * 60,
    )
    # These owner values matched the literal implementation closely.
    assert abs(massed["A"] - 0.275) < 0.005
    assert abs(cxm["A"] - 0.321) < 0.005
    assert cxm["L"] == 0.0
    assert abs(reward["approach"] - 0.167) < 0.005
    assert spaced3["avoid"] == 0.8
    assert abs(cxm3["avoid"] - 0.726) < 0.01
    assert cxm3["avoid"] / spaced3["avoid"] >= 0.90


def test_scheme_spaced_beats_massed_at_24h():
    p = scheme_params()
    spaced = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60)
    massed = run_protocol(massed_intervals(), params=p, hold_min=24 * 60)
    cxm = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=24 * 60,
    )
    once = run_protocol(once_intervals(), params=p, hold_min=24 * 60)
    assert spaced["L"] > 1.5 * massed["L"]
    assert 0.4 <= massed["avoid"] / spaced["avoid"] <= 0.7
    assert 0.4 <= cxm["avoid"] / spaced["avoid"] <= 0.6
    assert once["avoid"] < 0.3 * spaced["avoid"]
    # Literal 24 h L is below the owner's printed 0.518; keep the gap visible.
    assert 0.42 < spaced["L"] < 0.48
    assert spaced["Mtm"] < 0.01


def test_middle_term_is_cxm_insensitive_and_not_erased_by_protein():
    p = scheme_params()
    intact = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60)
    blocked = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=3 * 60,
    )
    assert intact["Mtm"] > 0.3
    assert abs(intact["Mtm"] - blocked["Mtm"]) < 1e-6
    assert blocked["L"] == 0.0
    assert blocked["A"] > intact["A"]


def test_reward_block_early_hurts_and_late_block_does_not():
    p = scheme_params()
    reward = run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60)
    early = run_protocol(
        once_intervals(), params=p, reward=True, hold_min=24 * 60, block=(1.0, 61.0)
    )
    late = run_protocol(
        once_intervals(),
        params=p,
        reward=True,
        hold_min=24 * 60,
        block=(1.0 + 22 * 60.0, 1.0 + 24 * 60.0),
    )
    assert early["approach"] < 0.5 * reward["approach"]
    assert late["approach"] > 0.9 * reward["approach"]
    assert 60.0 <= reward["plateau_end"] <= 360.0


def test_mapk_driven_gate_uses_x_not_s():
    base = scheme_params().copy(use_mbon_e=True, gate_drive="X", k_G=0.2, tau_G=180.0)
    spaced = run_protocol(spaced_intervals(), params=base, hold_min=0.0, dt=0.1, method="rk4")
    massed = run_protocol(massed_intervals(), params=base, hold_min=0.0, dt=0.1, method="rk4")
    assert spaced["G"] > 0.0
    assert massed["G"] > 0.0
    # Default S-driven gate is unchanged when gate_drive is left at S.
    old = run_protocol(
        spaced_intervals(),
        params=scheme_params().copy(use_mbon_e=True, k_G=0.2, tau_G=180.0),
        hold_min=0.0, dt=0.1, method="rk4",
    )
    assert old["G"] != spaced["G"]
    assert scheme_params().gate_drive == "S"
    wave = run_protocol(
        spaced_intervals(),
        params=base.copy(mapk_mode="wave"),
        hold_min=0.0, dt=0.1, method="rk4",
    )
    assert abs(wave["G"] - spaced["G"]) < 1e-12
    assert abs(wave["X"] - spaced["X"]) < 1e-12


def test_rest_mapk_wave_rises_after_the_trial_and_resets():
    p = scheme_params().copy(
        use_mbon_e=True, gate_drive="X", mapk_rise="rest",
        rest_g=1.5, k_off=2.0, tau_W=15.0, k_G=0.05, tau_G=360.0,
    )
    assert scheme_params().mapk_rise == "trial"
    during = run_protocol(once_intervals(), params=p, hold_min=0.0, dt=0.1, method="rk4")
    after = run_protocol(once_intervals(), params=p, hold_min=8.0, dt=0.1, method="rk4")
    assert after["X"] > during["X"]
    # A second trial starts while the rest wave is up, and X falls during it.
    second = run_protocol(spaced_intervals(n=2, rest=15.0), params=p, hold_min=0.0, dt=0.1, method="rk4")
    before_second = run_protocol(once_intervals(), params=p, hold_min=15.0, dt=0.1, method="rk4")
    assert second["X"] < before_second["X"]
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002


def test_small_rest_gain_keeps_a_single_wave_below_half():
    p = scheme_params().copy(
        use_mbon_e=True, gate_drive="X", mapk_rise="rest",
        rest_g=0.05, k_off=2.0, tau_W=5.0,
    )
    assert scheme_params().mapk_rise == "trial"
    after = run_protocol(once_intervals(), params=p, hold_min=20.0, dt=0.1, method="rk4")
    # The endpoint is after the peak; re-integrate the peak in the sweep.
    # Here only require that the restricted gain does not drive X to the clip.
    assert after["X"] < 0.5
    wide = run_protocol(
        once_intervals(),
        params=p.copy(rest_g=3.0, tau_W=30.0),
        hold_min=8.0, dt=0.1, method="rk4",
    )
    assert wide["X"] > 0.9


def test_fixed_wave_peaks_after_the_trial_and_resets():
    p = scheme_params().copy(
        mapk_rise="fixed", rest_g=0.08, tau_R=10.0, tau_W=10.0, k_off=4.0, k_R=4.0,
    )
    assert scheme_params().mapk_rise == "trial"
    during = run_protocol(once_intervals(), params=p, hold_min=0.0, dt=0.1, method="rk4")
    later = run_protocol(once_intervals(), params=p, hold_min=10.0, dt=0.1, method="rk4")
    assert during["X"] < later["X"]
    reset = run_protocol([(0.0, 1.0), (15.5, 16.0)], params=p, hold_min=0.0, dt=0.1, method="rk4")
    before = run_protocol(once_intervals(), params=p, hold_min=14.5, dt=0.1, method="rk4")
    assert reset["X"] < 0.2 * before["X"]
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002


def test_delayed_saturating_m_is_off_by_default():
    assert scheme_params().use_delayed_m is False
    assert scheme_params().use_sat_a is False
    assert scheme_params().tau_P == 90.0


def test_saturating_s_is_off_by_default_and_caps_massed_s():
    from sim.tagless.sweep_delayed_sat_m import _params

    assert scheme_params().use_sat_s is False
    job = {
        "bx_mode": "e",
        "gain": 0.0006,
        "tau_crtc": 6 * 24 * 60,
        "k_crtc": 0.001,
        "k_in": 0.0004,
        "k_self": 0.0003,
        "bx_n": 4.0,
        "tau_B": 4 * 24 * 60,
        "bx_K": 0.3,
        "bx_leak": 1e-5,
        "e_wu_drive": "crtc2",
        "tau_E": 2 * 24 * 60,
        "k_E": 0.007,
        "k_M": 0.03,
        "tau_M": 120.0,
        "k_A": 0.0015,
        "tau_A": 36 * 60,
        "tau_P": 30.0,
        "M_max": 0.45,
        "k_P": 1.0,
        "use_sat_a": False,
        "A_max": 1.0,
    }
    plain = run_protocol(massed_intervals(), params=_params(job), hold_min=0.0, dt=0.1, method="rk4")
    capped = run_protocol(
        massed_intervals(),
        params=_params(job).copy(use_sat_s=True, S_max=1.0, k_S=4.0),
        hold_min=0.0,
        dt=0.1,
        method="rk4",
    )
    assert plain["S"] > 5.0
    assert capped["S"] <= 1.0 + 1e-9


def test_wu_window_e_is_off_by_default():
    assert scheme_params().e_wu is False
    assert scheme_params().e_wu_b is False
    assert scheme_params().e_delay is False


def test_delayed_e_is_off_by_default():
    assert scheme_params().e_delay is False


def test_wu_b_replenishment_keeps_early_e_small():
    from sim.tagless.sweep_wu_b import _params

    p = _params({
        "bx_mode": "e",
        "gain": 0.0006,
        "tau_crtc": 4 * 24 * 60,
        "k_crtc": 0.001,
        "k_in": 0.0004,
        "k_self": 0.0003,
        "bx_n": 4.0,
        "tau_B": 4 * 24 * 60,
        "bx_K": 0.3,
        "bx_leak": 1e-5,
        "e_wu_drive": "crtc2",
        "tau_E": 2 * 24 * 60,
        "k_E": 0.006,
        "k_M": 0.002,
        "k_A": 0.0015,
        "tau_M": 120.0,
        "tau_A": 48 * 60,
    })
    early = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60, dt=0.1, method="rk4")
    late = run_protocol(spaced_intervals(), params=p, hold_min=16 * 60, dt=0.1, method="rk4")
    assert early["E"] < 0.05
    assert late["E"] > early["E"]
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002


def test_wu_window_e_is_small_at_3h_and_grows_by_16h():
    from sim.tagless.criteria_slow_bx import (
        GATE_N,
        GATE_THETA,
        K_A_REP,
        K_G,
        K_OFF,
        REST_G,
        TAU_G,
        TAU_R,
        TAU_W,
    )

    p = scheme_params().copy(
        use_mbon_e=True,
        gate_drive="X",
        mapk_rise="fixed",
        rest_g=REST_G,
        tau_R=TAU_R,
        tau_W=TAU_W,
        k_off=K_OFF,
        k_G=K_G,
        tau_G=TAU_G,
        gate_theta=GATE_THETA,
        gate_n=GATE_N,
        k_A=K_A_REP,
        k_M=0.002,
        tau_M=120.0,
        tau_A=48 * 60,
        k_E=0.004,
        tau_E=2 * 24 * 60,
        e_wu=True,
        e_wu_drive="crtc2",
        use_bx_loop=True,
        bx_slow=True,
        bx_leak=1e-5,
        k_in=0.0004,
        k_self=0.0006,
        bx_n=4.0,
        tau_B=2 * 24 * 60,
        k_crtc=0.001,
        tau_crtc=4 * 24 * 60,
        readout="clip",
    )
    early = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60, dt=0.1, method="rk4")
    late = run_protocol(spaced_intervals(), params=p, hold_min=16 * 60, dt=0.1, method="rk4")
    blocked = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=16 * 60,
        dt=0.1,
        method="rk4",
    )
    assert early["E"] < 0.05
    assert late["E"] > early["E"]
    assert blocked["E"] == 0.0
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002


def test_delayed_e_stays_small_at_3h_and_grows_by_16h():
    from sim.tagless.criteria_slow_bx import (
        GATE_N,
        GATE_THETA,
        K_A_REP,
        K_G,
        K_OFF,
        REST_G,
        TAU_G,
        TAU_R,
        TAU_W,
    )

    p = scheme_params().copy(
        use_mbon_e=True,
        gate_drive="X",
        mapk_rise="fixed",
        rest_g=REST_G,
        tau_R=TAU_R,
        tau_W=TAU_W,
        k_off=K_OFF,
        k_G=K_G,
        tau_G=TAU_G,
        gate_theta=GATE_THETA,
        gate_n=GATE_N,
        k_A=K_A_REP,
        k_E=0.0002,
        tau_E=2 * 24 * 60,
        e_delay=True,
        readout="clip",
    )
    early = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60, dt=0.1, method="rk4")
    late = run_protocol(spaced_intervals(), params=p, hold_min=16 * 60, dt=0.1, method="rk4")
    blocked = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=16 * 60,
        dt=0.1,
        method="rk4",
    )
    assert early["E"] < 0.10
    assert late["E"] > early["E"]
    assert blocked["E"] == 0.0
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002


def test_slow_bx_is_off_by_default():
    assert scheme_params().bx_slow is False
    assert scheme_params().use_bx_loop is False


def test_bx_loop_off_by_default():
    assert scheme_params().use_bx_loop is False
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002
    assert default["B"] == 0.0


def test_mbon_e_variant_leaves_default_ltm_unchanged():
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002
    assert default["E"] == 0.0


def test_mbon_e_is_blocked_by_protein_synthesis_inhibition_and_creb_block():
    p = scheme_params().copy(use_mbon_e=True, use_creb_gate=False, k_E=0.02, k_A=0.0015)
    intact = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60, dt=0.1, method="rk4")
    cxm = run_protocol(
        spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=24 * 60, dt=0.1, method="rk4",
    )
    blocked = run_protocol(
        spaced_intervals(), params=p.copy(creb_block=True), hold_min=24 * 60, dt=0.1, method="rk4",
    )
    assert intact["L"] == 0.0
    assert intact["E"] > 0.0
    assert cxm["E"] == 0.0
    assert blocked["E"] == 0.0
    assert cxm["A"] > 0.0
    # The gate acts on formation only. After G has decayed, formed E still
    # contributes to the readout.
    late = run_protocol(spaced_intervals(), params=p, hold_min=7 * 24 * 60, dt=0.1, method="rk4")
    assert late["G"] < 0.05
    assert late["E"] > 0.0
    assert abs(late["total"] - (late["S"] + late["Mtm"] + late["A"] + late["E"])) < 1e-9


def test_immediate_learning_exceeds_spaced_24h_avoidance():
    immediate = run_protocol(once_intervals(), params=scheme_params(), hold_min=0.0, dt=0.1, method="rk4")
    spaced = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60, dt=0.1, method="rk4")
    assert immediate["avoid"] > spaced["avoid"]
    assert immediate["total"] > 0.5


def test_mapk_wave_drives_supply_after_the_trial():
    base = scheme_params()
    wave = base.copy(mapk_mode="wave")
    # Default stimulus mode is unchanged.
    default = run_protocol(spaced_intervals(), params=base, hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002
    # Five minutes after one pulse, the wave form has had post-trial drive.
    stim = run_protocol(once_intervals(), params=base, hold_min=5.0, dt=0.1, method="rk4")
    post = run_protocol(once_intervals(), params=wave, hold_min=5.0, dt=0.1, method="rk4")
    assert post["P"] > stim["P"]
    assert post["X"] > 0.0


def test_m_scales_with_k_m_and_does_not_change_arm_or_ltm():
    base = scheme_params().copy(use_capacity=True, A_max=1.0, L_max=1.5, k_A=0.0045, k_L=0.036, k_x=0.075)
    low = run_protocol(spaced_intervals(), params=base, hold_min=3 * 60, dt=0.1, method="rk4")
    high = run_protocol(spaced_intervals(), params=base.copy(k_M=0.008), hold_min=3 * 60, dt=0.1, method="rk4")
    assert abs(high["Mtm"] / low["Mtm"] - 2.0) < 1e-6
    assert abs(high["A"] - low["A"]) < 1e-9
    assert abs(high["L"] - low["L"]) < 1e-9
    assert abs(high["S"] - low["S"]) < 1e-9


def test_rk4_early_blockade_still_suppresses_reward():
    p = scheme_params()
    reward = run_protocol(once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=0.1, method="rk4")
    early = run_protocol(
        once_intervals(), params=p, reward=True, hold_min=24 * 60, dt=0.1, method="rk4",
        block=(1.0, 61.0),
    )
    assert early["approach"] < 0.5 * reward["approach"]


def test_rk4_matches_fine_euler_on_representative_spaced_ltm():
    coarse = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60, dt=0.1, method="rk4")
    fine = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60, dt=0.025, method="rk4")
    assert abs(coarse["L"] - fine["L"]) < 1e-4
    assert abs(coarse["L"] - 0.450) < 0.002
    # Default Euler path is unchanged.
    default = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    assert abs(default["L"] - 0.444) < 0.002


def test_capacity_off_matches_unbounded_equations():
    unbounded = run_protocol(spaced_intervals(), params=scheme_params(), hold_min=24 * 60)
    explicit_off = run_protocol(
        spaced_intervals(),
        params=scheme_params().copy(use_capacity=False, A_max=0.2, L_max=0.2),
        hold_min=24 * 60,
    )
    assert abs(unbounded["A"] - explicit_off["A"]) < 1e-12
    assert abs(unbounded["L"] - explicit_off["L"]) < 1e-12


def test_capacity_bounds_arm_and_ltm():
    a_max, l_max = 0.25, 0.40
    p = scheme_params().copy(
        use_capacity=True,
        A_max=a_max,
        L_max=l_max,
        k_A=0.0015 / a_max,
        k_L=0.018 / l_max,
    )
    spaced = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60)
    cxm = run_protocol(spaced_intervals(), params=p.copy(protein_synthesis=False), hold_min=24 * 60)
    assert 0.0 <= spaced["A"] <= a_max + 1e-9
    assert 0.0 <= spaced["L"] <= l_max + 1e-9
    assert 0.0 <= cxm["A"] <= a_max + 1e-9
    assert cxm["L"] == 0.0
    # Under CXM, P stays 0, so A is not erased and can approach its cap.
    assert cxm["A"] > spaced["A"]


def test_hill_coefficient_one_matches_hyperbolic_readout():
    for x in (0.0, 0.2, 1.0, 3.0):
        assert abs(depression_fraction(x, "hill", 1.2) - depression_fraction(x, "hilln", 1.2, 1.0)) < 1e-12
    # n>1 suppresses a small sum more than n=1, relative to a larger sum.
    small_1 = depression_fraction(0.3, "hilln", 1.0, 1.0)
    large_1 = depression_fraction(1.2, "hilln", 1.0, 1.0)
    small_2 = depression_fraction(0.3, "hilln", 1.0, 2.0)
    large_2 = depression_fraction(1.2, "hilln", 1.0, 2.0)
    assert small_2 / large_2 < small_1 / large_1
    assert avoidance_from_total(4.0, "hilln", 1.0, 2.0) < 0.8


def test_smooth_readout_approaches_ceiling_without_reaching_it():
    assert depression_fraction(1.0, "clip") == 1.0
    hill = depression_fraction(1.0, "hill", 1.0)
    exp = depression_fraction(1.0, "exp", 1.0)
    assert 0.0 < hill < 1.0
    assert 0.0 < exp < 1.0
    assert depression_fraction(4.0, "hill", 1.0) > hill
    assert avoidance_from_total(4.0, "hill", 1.0) < 0.8
    assert avoidance_from_total(4.0, "exp", 1.0) < 0.8
    # Same component sum, smooth avoidance stays below the old hard ceiling.
    assert avoidance_from_total(1.287, "hill", 1.0) < 0.8


def test_brain_punishment_and_reward():
    punished = TaglessBrain(0, params=scheme_params())
    train_punish(punished, C.CS_PLUS_HUE, C.N_TRIALS, C.REST_SPACED)
    punished.hold(24)
    trained = punished.readout(C.CS_PLUS_HUE)["avoid"]
    other = punished.readout(C.CS_MINUS_HUE)["avoid"]
    assert trained > 0.4
    assert other < trained

    rewarded = TaglessBrain(1, params=scheme_params())
    train_reward(rewarded, C.CS_PLUS_HUE)
    rewarded.hold(24)
    assert rewarded.readout(C.CS_PLUS_HUE)["approach"] > 0.05
