"""Next-generation mushroom body: inputs, sparseness, valence, protein block."""

import numpy as np

from brain.nextgen.brain import NextBrain
from brain.nextgen.connectome import build_network
from brain.nextgen.electrical import run_episode
from brain.nextgen.protocol import train_punish, train_reward
from brain.nextgen.sensory import pn_drive
from brain.nextgen import constants as C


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


def test_interval_oscillation_off_blocks_long_term_component():
    brain = NextBrain(0, n_kc=512, interval_oscillation=False)
    train_punish(brain, rest_min=15.0, cycles=2)
    brain.sense(None, 0.0)
    brain.advance(180.0)
    assert brain.readout(C.CS_BLUE_HUE)["LTM"] < 0.02


def test_protein_block_removes_ltm_and_leaves_arm():
    intact = NextBrain(0, n_kc=512)
    blocked = NextBrain(0, n_kc=512, protein_synthesis=False)
    train_punish(intact, rest_min=15.0, cycles=2)
    train_punish(blocked, rest_min=15.0, cycles=2)
    for brain in (intact, blocked):
        brain.sense(None, 0.0)
        brain.advance(180.0)
    intact_r = intact.readout(C.CS_BLUE_HUE)
    blocked_r = blocked.readout(C.CS_BLUE_HUE)
    assert blocked_r["LTM"] < 0.02
    assert intact_r["LTM"] > blocked_r["LTM"]
    assert blocked_r["ARM"] > 0.02
    assert abs(blocked_r["ARM"] - intact_r["ARM"]) < 0.08
