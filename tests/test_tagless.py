"""Qualitative checks for the tagless S x P model."""

import numpy as np

from brain.tagless import constants as C
from brain.tagless.model import TaglessBrain
from brain.tagless.ode import (
    baseline_params,
    improved_params,
    massed_intervals,
    once_intervals,
    run_protocol,
    spaced_intervals,
)
from brain.tagless.protocol import train_punish, train_reward
from sim.tagless.criteria import CXM_3H_MIN, RATIO_HI, RATIO_LO


def test_front_end_is_sparse_and_seeded():
    a = TaglessBrain(0)
    b = TaglessBrain(0)
    c = TaglessBrain(1)
    red_a = a.code.kenyon(C.CS_PLUS_HUE)
    red_b = b.code.kenyon(C.CS_PLUS_HUE)
    red_c = c.code.kenyon(C.CS_PLUS_HUE)
    assert int(red_a.sum()) == C.K_ACTIVE
    assert np.array_equal(red_a, red_b)
    assert not np.array_equal(a.code.idx, c.code.idx)
    blue = a.code.kenyon(C.CS_MINUS_HUE)
    assert int(blue.sum()) == C.K_ACTIVE


def test_baseline_spaced_beats_massed_and_cxm_halves_day_memory():
    p = baseline_params()
    spaced = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60)
    massed = run_protocol(massed_intervals(), params=p, hold_min=24 * 60)
    cxm = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=24 * 60,
    )
    once = run_protocol(once_intervals(), params=p, hold_min=24 * 60)
    assert spaced["L"] > 1.5 * massed["L"]
    assert RATIO_LO <= massed["avoid"] / spaced["avoid"] <= RATIO_HI
    assert RATIO_LO <= cxm["avoid"] / spaced["avoid"] <= RATIO_HI
    assert once["avoid"] < 0.3 * spaced["avoid"]
    assert cxm["L"] == 0.0


def test_baseline_cxm_ratio_is_already_low_at_3h():
    p = baseline_params()
    spaced = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60)
    cxm = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=3 * 60,
    )
    assert cxm["avoid"] / spaced["avoid"] < 0.70


def test_improved_cxm_leaves_3h_memory_and_halves_24h_memory():
    p = improved_params()
    spaced3 = run_protocol(spaced_intervals(), params=p, hold_min=3 * 60)
    cxm3 = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=3 * 60,
    )
    spaced = run_protocol(spaced_intervals(), params=p, hold_min=24 * 60)
    massed = run_protocol(massed_intervals(), params=p, hold_min=24 * 60)
    cxm = run_protocol(
        spaced_intervals(),
        params=p.copy(protein_synthesis=False),
        hold_min=24 * 60,
    )
    assert cxm3["avoid"] / spaced3["avoid"] >= CXM_3H_MIN
    assert RATIO_LO <= cxm["avoid"] / spaced["avoid"] <= RATIO_HI
    assert RATIO_LO <= massed["avoid"] / spaced["avoid"] <= RATIO_HI
    # 24 h readout is unchanged because the middle-term follower has decayed.
    base = run_protocol(spaced_intervals(), params=baseline_params(), hold_min=24 * 60)
    assert abs(spaced["avoid"] - base["avoid"]) < 0.01


def test_reward_block_early_hurts_and_late_block_does_not():
    p = improved_params()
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
    assert reward["approach"] > 0.05


def test_brain_punishment_avoids_trained_colour_more_than_the_other():
    brain = TaglessBrain(0, improved=True)
    train_punish(brain, C.CS_PLUS_HUE, C.N_TRIALS, C.REST_SPACED)
    brain.hold(24)
    trained = brain.readout(C.CS_PLUS_HUE)["avoid"]
    other = brain.readout(C.CS_MINUS_HUE)["avoid"]
    assert trained > 0.4
    assert other < 0.5 * trained


def test_brain_reward_approaches_after_one_trial():
    brain = TaglessBrain(1, improved=True)
    train_reward(brain, C.CS_PLUS_HUE)
    brain.hold(24)
    assert brain.readout(C.CS_PLUS_HUE)["approach"] > 0.05
