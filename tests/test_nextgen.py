"""Next-generation mushroom body: inputs, sparseness, valence, protein block."""

import numpy as np

from brain.nextgen.brain import NextBrain
from brain.nextgen.connectome import build_network
from brain.nextgen.electrical import run_episode
from brain.nextgen.molecular import Molecular
from brain.nextgen.protocol import train_punish, train_reward
from brain.nextgen.sensory import pn_drive
from brain.nextgen import constants as C
from sim.element_ablation import DiagnosticMolecular
from sim.element_contributions import hemisphere_scores, lobe_purity


def test_connectome_counts_match_research_log():
    net = build_network(n_kc=None, seed=0)
    assert net["n_kc"] == 4064
    raw_bytes = net["table_bytes"]
    assert raw_bytes > 0
    # Subsample keeps a mushroom body, not a random replacement of the file.
    small = build_network(n_kc=512, seed=0)
    assert small["n_kc"] == 512
    assert small["n_pn"] == 299


def test_apl_sparsifies_kc_code():
    net = build_network(n_kc=512, seed=0)
    pn = pn_drive(net["pn_type"], C.CS_BLUE_HUE, 0.5)
    on = run_episode(net, pn, apl_on=True, seed=0)
    off = run_episode(net, pn, apl_on=False, seed=0)
    assert on["frac_active"] < off["frac_active"]
    assert 0.03 < on["frac_active"] < 0.20


def test_brain_step_does_not_need_trial_labels():
    brain = NextBrain(0, n_kc=512)
    brain.sense(C.CS_BLUE_HUE, 0.5)
    brain.punish()
    brain.advance(0.2)
    brain.sense(None, 0.0)
    brain.advance(1.0)
    # No API accepts rest length, trial boundary, or spaced/massed.
    assert not hasattr(brain, "end_cycle")
    assert brain.n_shocks == 1


def test_punishment_avoids_blue_and_reward_approaches_red():
    naive = NextBrain(1, n_kc=512)
    punished = NextBrain(1, n_kc=512)
    train_punish(punished, rest_min=0.0, cycles=2)
    base = naive.readout(C.CS_BLUE_HUE)
    trained = punished.readout(C.CS_BLUE_HUE)
    avoid = (base["approach_u"] - trained["approach_u"]) / base["approach_u"]
    assert avoid > 0.05
    assert punished.readout(C.CS_RED_HUE)["S"] < trained["S"]

    rewarded = NextBrain(1, n_kc=512)
    train_reward(rewarded)
    base_r = naive.readout(C.CS_RED_HUE)
    got = rewarded.readout(C.CS_RED_HUE)
    approach = (base_r["avoid_u"] - got["avoid_u"]) / base_r["avoid_u"]
    assert approach > 0.05
    assert got["S"] == 0.0


def test_spaced_training_writes_long_term_component():
    brain = NextBrain(0, n_kc=512)
    train_punish(brain, rest_min=15.0, cycles=3)
    brain.sense(None, 0.0)
    brain.advance(240.0)
    assert brain.readout(C.CS_BLUE_HUE)["LTM"] > 0.05


def test_reward_tag_decays_after_pam_subsides_and_ltm_needs_protein():
    naive = NextBrain(0, n_kc=512)
    rewarded = NextBrain(0, n_kc=512)
    blocked = NextBrain(0, n_kc=512, protein_synthesis=False)
    train_reward(rewarded)
    train_reward(blocked)
    for brain in (rewarded, blocked):
        brain.sense(None, 0.0)
        waited = 0.0
        while brain.pam > 0.05 and waited < 2000.0:
            brain.advance(10.0)
            waited += 10.0
        assert brain.pam <= 0.05
    pam_rows = rewarded.dan_of_comp == "PAM"
    tag_before = float(rewarded.mol.T[pam_rows].max())
    rewarded.advance(120.0)
    tag_after = float(rewarded.mol.T[pam_rows].max())
    assert tag_after < 0.5 * tag_before
    blocked.advance(24.0 * 60.0)
    rewarded.advance(24.0 * 60.0)
    base = naive.readout(C.CS_RED_HUE)
    intact = rewarded.readout(C.CS_RED_HUE)
    gone = blocked.readout(C.CS_RED_HUE)
    assert gone["LTM_pam"] < 0.02
    assert intact["LTM_pam"] > 0.2
    approach_blocked = (base["avoid_u"] - gone["avoid_u"]) / base["avoid_u"]
    approach_intact = (base["avoid_u"] - intact["avoid_u"]) / base["avoid_u"]
    assert approach_intact > 0.2
    assert approach_blocked < 0.05


def test_protein_block_removes_ltm_and_leaves_arm():
    intact = NextBrain(0, n_kc=512)
    blocked = NextBrain(0, n_kc=512, protein_synthesis=False)
    train_punish(intact, rest_min=15.0, cycles=3)
    train_punish(blocked, rest_min=15.0, cycles=3)
    for brain in (intact, blocked):
        brain.sense(None, 0.0)
        brain.advance(240.0)
    intact_r = intact.readout(C.CS_BLUE_HUE)
    blocked_r = blocked.readout(C.CS_BLUE_HUE)
    assert blocked_r["LTM"] < 0.02
    assert intact_r["LTM"] > blocked_r["LTM"]
    assert blocked_r["ARM"] > 0.02
    assert abs(blocked_r["ARM"] - intact_r["ARM"]) < 0.08


def test_diagnostic_controls_keep_default_wiring():
    real = build_network(n_kc=512, seed=0)
    again = build_network(n_kc=512, seed=0, shuffle_seed=7)
    assert np.allclose(real["pn_kc"], again["pn_kc"])
    assert np.allclose(real["kc_mbon"], again["kc_mbon"])
    dense = build_network(n_kc=512, seed=0, shuffle="pn_kc_dense")
    assert np.all(dense["pn_kc"] > 0)
    uniform = build_network(n_kc=512, seed=0, shuffle="apl_uniform")
    assert len(np.unique(np.round(uniform["apl_kc"], 6))) == 1
    shuffled = build_network(n_kc=512, seed=0, shuffle="mbon_valence", shuffle_seed=0)
    assert np.allclose(shuffled["kc_mbon"], real["kc_mbon"])
    assert not np.array_equal(shuffled["mbon_role"], real["mbon_role"])
    assert lobe_purity(real) > lobe_purity(build_network(n_kc=512, seed=0, shuffle="kc_mbon", shuffle_seed=0))
    leak = hemisphere_scores(real, True, 0)
    assert leak["kc_left_frac"] > leak["kc_right_frac"]
    silent = hemisphere_scores(dense, True, 0)
    assert silent["unilateral_frac_active"] == 0.0
    assert silent["hemisphere_leak"] is None


def test_naive_pam_stays_quiet_and_loop_cut_drops_reward_memory():
    naive = NextBrain(0, n_kc=512)
    naive.sense(C.CS_RED_HUE, 0.5)
    naive.advance(1.0)
    naive.sense(None, 0.0)
    naive.advance(30.0)
    assert naive.pam == 0.0

    rewarded = NextBrain(0, n_kc=512)
    train_reward(rewarded)
    rewarded.sense(None, 0.0)
    rewarded.advance(20.0)
    assert rewarded.pam > 0.2
    waited = 20.0
    while rewarded.pam > 0.05 and waited < 180.0:
        rewarded.advance(5.0)
        waited += 5.0
    assert rewarded.pam <= 0.05
    assert 40.0 <= waited <= 90.0

    cut = NextBrain(0, n_kc=512, loop_feedback=False)
    train_reward(cut)
    cut.sense(None, 0.0)
    cut.advance(20.0)
    assert cut.pam < 0.05
    cut.advance(24.0 * 60.0 - 20.0)
    rewarded.advance(24.0 * 60.0 - waited)
    base = naive.readout(C.CS_RED_HUE)
    intact = rewarded.readout(C.CS_RED_HUE)
    opened = cut.readout(C.CS_RED_HUE)
    approach_intact = (base["avoid_u"] - intact["avoid_u"]) / base["avoid_u"]
    approach_cut = (base["avoid_u"] - opened["avoid_u"]) / base["avoid_u"]
    assert approach_intact > 0.2
    assert approach_cut < 0.15
    assert approach_cut < 0.5 * approach_intact

    shuffled = NextBrain(0, n_kc=512, shuffle="mbon_valence", shuffle_seed=0)
    train_punish(shuffled, rest_min=15.0, cycles=1)
    assert shuffled.pam == 0.0


def test_diagnostic_ablation_defaults_match_frozen_step():
    dan = np.array(["PPL1", "PAM"])
    frozen = Molecular(4, 2, dan)
    copied = DiagnosticMolecular(Molecular(4, 2, dan))
    rate = np.array([0.2, 0.0, 0.1, 0.0], np.float32)
    for _ in range(8):
        frozen.step(0.05, rate, 0.4, 0.3, 0.2)
        copied.step(0.05, rate, 0.4, 0.3, 0.2)
    assert np.allclose(frozen.w, copied.w)
    assert np.allclose(frozen.T, copied.T)
    assert np.allclose(frozen.P, copied.P)
    linear = DiagnosticMolecular(Molecular(4, 2, dan), w_linear=True)
    held = DiagnosticMolecular(Molecular(4, 2, dan), pam_maint=False)
    for _ in range(8):
        linear.step(0.05, rate, 0.4, 0.3, 0.2)
        held.step(0.05, rate, 0.4, 0.3, 0.2)
    assert not np.allclose(linear.w, frozen.w)
    assert float(held.T[1].max()) <= float(frozen.T[1].max()) + 1e-6
