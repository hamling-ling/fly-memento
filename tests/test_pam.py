"""PAM appetitive memory and the neutral naive valence."""

import numpy as np
import pytest

from brain.brain import make_brain
from brain.coding import pn_code
from brain.constants import CS_MINUS_HUE, CS_PLUS_HUE, PAM
from sim.valence import run_valence, write_figures


def _red():
    return pn_code([0.5], [CS_PLUS_HUE])


def _blue():
    return pn_code([0.5], [CS_MINUS_HUE])


def _dark():
    return np.zeros(10, np.float32)


def _row(rows, horizon):
    for row in rows:
        if row["horizon"] == horizon:
            return row
    raise AssertionError(horizon)


def test_naive_colour_is_balanced_and_a_full_reward_approaches():
    brain = make_brain(0, compression=1.0)
    red = _red()
    step = brain.step(red, red, 0.02, bias=0.0)
    assert step.avoid_left == 0.0 and step.avoid_right == 0.0
    assert step.approach_left == 0.0 and step.approach_right == 0.0
    assert step.wheel_left == 0.0 and step.wheel_right == 0.0
    assert step.rewarded is False
    status = brain.status()
    assert status["mode"] == "wait"
    assert status["R_S"] == 0.0 and status["R_L"] == 0.0
    assert status["rewards"] == 0

    # Arena cruise is equal on both wheels, so the heading does not turn.
    cruise = brain.step(red, _blue(), 0.02, bias=None)
    assert cruise.wheel_left == pytest.approx(cruise.wheel_right)
    assert cruise.wheel_left > 0.0

    brain.mb.R_L[:] = 1.0
    learned = brain.step(red, red, 0.02, bias=0.0)
    assert learned.approach_left > 0.5
    assert learned.wheel_left > 0.0 and learned.wheel_right > 0.0
    assert brain.status()["mode"] == "approach"
    assert "approach" in brain.status()


def test_one_reward_writes_stm_and_skips_the_ppl1_gate():
    brain = make_brain(4, compression=1.0)
    brain.mb.eligibility[:] = 0.0
    brain.mb.eligibility[4] = 1.0
    brain.request_reward()
    step = brain.step(_dark(), _dark(), 0.02)
    assert step.rewarded is True
    assert brain.n_rewards == 1
    assert brain.n_shocks == 0
    assert brain.mb.R_S[4] == pytest.approx(PAM["eta_s"], abs=1e-3)
    assert brain.mb.R_tag[4] == pytest.approx(1.0, abs=1e-5)
    assert float(brain.mb.R_S[0]) == 0.0
    assert float(brain.mb.S.sum()) == 0.0
    assert float(brain.mb.L.sum()) == 0.0
    assert brain.mb.phi == 0.0
    assert brain.mb.win_until < 0.0
    assert brain.mb.reward_win_until == pytest.approx(PAM["win"], abs=0.05)
    assert brain.us_ext == 0.0

    brain.idle(PAM["win"])
    assert float(brain.mb.R_L[4]) > 0.5
    assert float(brain.mb.R_L[0]) == 0.0
    assert brain.mb.phi == 0.0
    assert float(brain.mb.L.sum()) == 0.0


def test_reward_refractory_is_separate_from_shock_and_learn_off_writes_nothing():
    brain = make_brain(1, compression=5.0)
    brain.mb.eligibility[:] = 1.0
    brain.request_shock()
    brain.request_reward()
    step = brain.step(_red(), _red(), 0.02)
    assert step.shocked is True and step.rewarded is True
    assert brain.n_shocks == 1 and brain.n_rewards == 1
    written = float(brain.mb.R_S.mean())

    brain.request_reward()
    brain.request_shock()
    blocked = brain.step(_red(), _red(), 0.02)
    assert blocked.shocked is False and blocked.rewarded is False
    assert brain.n_rewards == 1
    assert float(brain.mb.R_S.mean()) == pytest.approx(written, abs=0.02)

    quiet = make_brain(1, compression=1.0, learn=False)
    quiet.mb.eligibility[:] = 1.0
    quiet.request_reward()
    quiet.step(_red(), _red(), 0.02)
    assert quiet.n_rewards == 1
    assert float(quiet.mb.R_S.sum()) == 0.0
    assert quiet.mb.reward_win_until > 0.0


def test_reset_and_old_snapshot_drop_pam_to_zero():
    brain = make_brain(2, compression=5.0)
    red = _red()
    brain.mb.eligibility[:] = 1.0
    brain.request_reward()
    brain.step(red, red, 0.02, in_train=True)
    assert brain.n_rewards == 1
    assert float(brain.mb.R_S.sum()) > 0.0
    birth = brain.snapshot()
    # A file from before PAM has the PPL1 fields and nothing else.
    legacy = dict(birth)
    for key in (
        "R_S",
        "R_L",
        "R_tag",
        "reward_win_until",
        "reward_pending",
        "last_reward",
        "n_rewards",
        "reward_elig",
    ):
        legacy.pop(key)
    other = make_brain(0, compression=1.0)
    other.mb.R_S[:] = 1.0
    other.mb.R_L[:] = 1.0
    other.n_rewards = 9
    other.restore(legacy)
    assert float(other.mb.R_S.sum()) == 0.0
    assert float(other.mb.R_L.sum()) == 0.0
    assert float(other.mb.R_tag.sum()) == 0.0
    assert other.n_rewards == 0
    assert other.mb.reward_win_until == pytest.approx(-1.0)
    assert np.allclose(other.mb.S, brain.mb.S)
    assert other.n_shocks == brain.n_shocks

    third = make_brain(9, compression=1.0)
    third.restore(birth)
    assert np.allclose(third.mb.R_S, brain.mb.R_S)
    assert np.allclose(third.mb.R_tag, brain.mb.R_tag)
    assert third.n_rewards == 1
    assert third.mb.reward_win_until == pytest.approx(brain.mb.reward_win_until)

    brain.reset_naive()
    assert brain.n_rewards == 0
    assert float(brain.mb.R_S.sum()) == 0.0
    assert float(brain.mb.R_L.sum()) == 0.0
    assert brain.mb.reward_win_until < 0.0


def test_red_reward_and_blue_punishment_have_opposite_signs():
    brain = make_brain(0, compression=1.0)
    red_k, _s = brain.mb.kenyon(_red())
    blue_k, _s = brain.mb.kenyon(_blue())
    red_only = (red_k > 0) & (blue_k == 0)
    blue_only = (blue_k > 0) & (red_k == 0)
    assert int(red_only.sum()) > 0 and int(blue_only.sum()) > 0
    brain.mb.R_L[red_only] = 1.0
    brain.mb.S[:, blue_only] = 1.0
    avoid_red, approach_red, _k = brain.mb.valence(_red())
    avoid_blue, approach_blue, _k = brain.mb.valence(_blue())
    assert approach_red > 0.4 and avoid_red < 0.05
    assert avoid_blue > 0.4 and approach_blue < 0.05

    dark = _dark()
    _avoid_l, avoid_r, left, right = brain.sense(dark, _red(), bias=0.0)
    assert avoid_r < 0.05
    assert left > right  # right-eye reward speeds the left wheel
    _avoid_l, avoid_r, left, right = brain.sense(dark, _blue(), bias=0.0)
    assert avoid_r > 0.4
    assert right > left  # right-eye punishment turns away


def test_retention_and_arena_match_the_valence_plan(tmp_path):
    data = run_valence(seed=1, compression=5.0)
    curves = data["curves"]
    spaced0 = _row(curves["spaced"], 0.0)
    spaced24 = _row(curves["spaced"], 1440.0)
    massed0 = _row(curves["massed"], 0.0)
    massed24 = _row(curves["massed"], 1440.0)
    pam0 = _row(curves["pam"], 0.0)
    pam10 = _row(curves["pam"], 10.0)
    pam24 = _row(curves["pam"], 1440.0)

    assert spaced0["shocks"] == 80
    assert spaced0["LTM"] > 0.5
    assert spaced24["LTM"] > 0.5
    assert spaced24["phi"] < 0.05

    assert massed0["shocks"] == 80
    assert massed0["LTM"] == 0.0
    assert massed24["LTM"] == 0.0
    assert massed0["phi"] == pytest.approx(1.0)
    assert 0.2 < massed24["phi"] < 0.5
    assert massed24["ARM"] < massed0["ARM"]

    assert pam0["rewards"] == 1
    assert pam0["shocks"] == 0
    assert pam0["phi"] == 0.0
    assert pam24["LTM"] == 0.0
    assert pam0["R_S"] > 0.2
    assert pam0["R_L"] < 0.05
    assert pam10["R_L"] > 0.5
    assert pam24["R_L"] > 0.5
    assert pam24["R_S"] < 0.02
    assert pam24["phi"] == 0.0

    paths = data["paths"]
    assert abs(paths["naive"]["x"]) < 0.02
    assert abs(paths["naive"]["d_red"] - paths["naive"]["d_blue"]) < 0.02
    for key in ("reward", "reward_24h", "both", "both_24h"):
        assert paths[key]["x"] > 0.15, key
        assert paths[key]["d_red"] < paths[key]["d_blue"], key
    for key in ("punish", "punish_24h"):
        assert paths[key]["x"] < -0.15, key
        assert paths[key]["d_red"] > paths[key]["d_blue"], key

    retention, arena = write_figures(data, tmp_path)
    assert retention.stat().st_size > 5000
    assert arena.stat().st_size > 5000
