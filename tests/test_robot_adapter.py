"""NextBrain robot adapter: stereo readout, shocks, snapshots, cache latency."""

import json
import time

import numpy as np
import pytest

from brain import make_brain
from brain.brain import make_brain as make_v1_brain
from brain.coding import pn_code
from brain.constants import CS_MINUS_HUE, CS_PLUS_HUE
from brain.nextgen.connectome import data_candidates, find_data
from brain.nextgen.robot_adapter import (
    NextBrainAdapter,
    pn_to_view,
    quantize_view,
)
from brain.snapshot import SnapshotError
from brain.wheels import wheel_speeds
from protocol import AutoProtocol, phase_plan


def _red(fill=0.8):
    return pn_code([fill], [CS_PLUS_HUE])


def _blue(fill=0.8):
    return pn_code([fill], [CS_MINUS_HUE])


def _dark():
    return np.zeros(9, np.float32)


def _adapter(**kwargs):
    opts = dict(compression=1.0, train_compression=1.0, rest_compression=1.0)
    opts.update(kwargs)
    return make_brain(0, backend="nextgen", **opts)


def test_make_brain_selects_v1_and_nextgen():
    classic = make_brain(0, backend="v1")
    tagged = make_brain(0, backend="nextgen", compression=1.0)
    assert classic.backend == "v1"
    assert hasattr(classic, "mb")
    assert tagged.backend == "nextgen"
    assert isinstance(tagged, NextBrainAdapter)
    assert make_v1_brain(0).backend == "v1"


def test_pn_decode_and_quantize_hit_red_and_blue():
    hue, brightness = pn_to_view(_red(0.8))
    assert hue == pytest.approx(0.0, abs=20.0) or hue == pytest.approx(360.0, abs=20.0)
    assert brightness == pytest.approx(0.8)
    q_hue, q_bright = quantize_view(hue, brightness)
    assert q_hue in {0.0, 15.0, 345.0}
    assert q_bright == pytest.approx(0.8)
    blue_hue, _ = pn_to_view(_blue(0.5))
    assert blue_hue == pytest.approx(240.0, abs=25.0)
    assert pn_to_view(_dark()) == (None, 0.0)


def test_naive_colour_does_not_steer_and_stereo_maps_to_wheels():
    brain = _adapter()
    dark = brain.step(_dark(), _dark(), 0.02, bias=0.0)
    assert dark.wheel_left == 0.0 and dark.wheel_right == 0.0
    naive = brain.step(_red(), _blue(), 0.02, bias=0.0)
    assert naive.avoid_left == pytest.approx(0.0, abs=0.02)
    assert naive.avoid_right == pytest.approx(0.0, abs=0.02)
    assert naive.approach_left == pytest.approx(0.0, abs=0.02)
    # After punishment of blue, a blue left eye should reverse the right wheel.
    for i in range(80):
        if i % 8 == 0:
            brain.request_shock()
        brain.step(_blue(), _blue(), 0.02, bias=0.0)
    trained = brain.step(_blue(), _dark(), 0.02, bias=0.0)
    assert trained.avoid_left > 0.05
    left, right = wheel_speeds(
        _blue(),
        _dark(),
        trained.avoid_left,
        trained.avoid_right,
        bias=0.0,
        approach_left=trained.approach_left,
        approach_right=trained.approach_right,
    )
    assert right < left
    assert trained.wheel_right < trained.wheel_left or trained.avoid_left > trained.avoid_right


def test_queued_shock_and_reward_respect_refractory():
    brain = _adapter()
    brain.step(_red(), _red(), 0.02, bias=0.0)
    brain.request_shock()
    first = brain.step(_red(), _red(), 0.02, bias=0.0)
    assert first.shocked is True
    assert brain.n_shocks == 1
    brain.request_shock()
    blocked = brain.step(_red(), _red(), 0.02, bias=0.0)
    assert blocked.shocked is False
    assert brain.n_shocks == 1
    # One biological minute at compression 1 is 1 robot second; nextgen
    # refractory is 2 biological seconds.
    steps = int(round(brain.refractory_s / 0.02)) + 2
    for _ in range(steps):
        brain.step(_red(), _red(), 0.02, bias=0.0)
    brain.request_reward()
    rewarded = brain.step(_red(), _red(), 0.02, bias=0.0)
    assert rewarded.rewarded is True
    assert brain.n_rewards == 1
    assert brain.punish() is False or brain.t - brain.last_shock >= 0.0


def test_cycle_flag_does_not_change_learning():
    seen = _adapter()
    hidden = _adapter()
    for brain, cycle in ((seen, True), (hidden, False)):
        if cycle:
            brain.begin_cycle()
        for i in range(60):
            if i in {10, 25, 40}:
                brain.request_shock()
            brain.step(_blue(), _blue(), 0.02, in_train=cycle, bias=0.0)
        if cycle:
            brain.end_cycle()
    assert seen.in_cycle is False
    assert hidden.in_cycle is False
    assert seen.status()["S"] == pytest.approx(hidden.status()["S"], abs=1e-6)
    assert seen.status()["ARM"] == pytest.approx(hidden.status()["ARM"], abs=1e-6)
    assert seen.core.t_bio == pytest.approx(hidden.core.t_bio)
    assert not hasattr(seen.core, "end_cycle")


def test_status_snapshot_restore_and_reset():
    brain = _adapter()
    brain.begin_cycle()
    brain.request_shock()
    brain.step(_blue(), _blue(), 0.02, bias=0.0)
    status = brain.status()
    for key in (
        "mode",
        "cycle",
        "bio_min",
        "compression",
        "S",
        "ARM",
        "LTM",
        "tag",
        "creb",
        "mrna",
        "protein",
        "LTM_pam",
        "frac_active",
        "backend",
        "avoid",
        "approach",
        "wheels",
        "timings",
        "note",
        "pam",
        "mbon_a1",
        "pam_adapt",
    ):
        assert key in status
    assert status["backend"] == "nextgen"
    assert status["shocks"] == 1
    payload = json.loads(json.dumps(brain.snapshot()))
    assert payload["version"] == 3
    other = _adapter()
    other.restore(payload)
    assert other.n_shocks == 1
    assert other.core.t_bio == pytest.approx(brain.core.t_bio)
    assert np.allclose(other.core.mol.S, brain.core.mol.S)
    assert np.allclose(other.core.dan.D, brain.core.dan.D)
    other.core.mol.S[:] = 0
    other.reset_naive()
    assert other.n_shocks == 0
    assert float(other.core.mol.S.sum()) == 0.0
    assert other.core.pam == 0.0
    assert other.core.mbon_a1 == 0.0
    assert other.core.pam_adapt == 0.0
    v1 = make_v1_brain(1, compression=5.0)
    with pytest.raises(SnapshotError):
        brain.restore(v1.snapshot())
    with pytest.raises(SnapshotError):
        v1.restore(brain.snapshot())


def test_repeated_quantized_eyes_stay_under_five_milliseconds():
    brain = _adapter()
    red, blue = _red(), _blue()
    brain.step(red, blue, 0.02, bias=0.0)
    samples = []
    for _ in range(25):
        started = time.perf_counter()
        brain.step(red, blue, 0.02, bias=0.0)
        samples.append(time.perf_counter() - started)
    # Drop the first cached step; the rest must stay on the cache-hit path.
    typical = sorted(samples)[len(samples) // 2]
    assert typical < 0.005
    assert max(samples) < 0.012


def test_connectome_lookup_covers_checkout_and_vendored_brain(tmp_path, monkeypatch):
    found = find_data()
    assert found.is_file()
    names = [path.name for path in data_candidates()]
    assert names.count("malecns_mb_v1.npz") >= 1
    vendored = tmp_path / "python" / "brain" / "nextgen"
    vendored.mkdir(parents=True)
    data = tmp_path / "python" / "data"
    data.mkdir()
    target = data / "malecns_mb_v1.npz"
    target.write_bytes(found.read_bytes())
    monkeypatch.setattr(
        "brain.nextgen.connectome.data_candidates",
        lambda: [target],
    )
    assert find_data() == target


def test_nextgen_protocol_uses_one_minute_cs_and_dual_compression():
    brain = make_brain(
        0,
        backend="nextgen",
        train_compression=0.2,
        rest_compression=5.0,
    )
    plan = phase_plan(
        "spaced",
        2,
        brain.protocol_compression,
        rest_compression=brain.protocol_rest_compression,
        spec=brain.protocol_spec,
    )
    assert plan[0][0] == "red"
    assert plan[0][1] == pytest.approx(1.0 / 0.2)
    assert plan[2] == ("rest", pytest.approx(15.0 / 5.0))
    massed = phase_plan(
        "massed",
        2,
        brain.protocol_compression,
        rest_compression=brain.protocol_rest_compression,
        spec=brain.protocol_spec,
    )
    assert all(name != "rest" for name, _length in massed)
    proto = AutoProtocol(brain)
    proto.start("spaced", rounds=1, cue=False)
    assert proto.plan[0][1] == pytest.approx(5.0)
    proto.abort()
    # v1 plans stay on the historical 20-minute presentations.
    classic = phase_plan("spaced", 5, 5.0)
    assert classic[0][1] == pytest.approx(20.0 / 5.0)


def test_closed_pam_loop_follows_biological_time_under_robot_compression():
    brain = make_brain(0, backend="nextgen", train_compression=0.2, rest_compression=5.0)
    red = _red()
    dark = _dark()
    brain.request_reward()
    # 1 biological minute of the rewarded colour at train compression 0.2
    # is 5 real seconds.
    for _ in range(int(round(5.0 / 0.02))):
        brain.step(red, red, 0.02, bias=0.0)
    assert brain.n_rewards == 1
    assert brain.compression == pytest.approx(0.2)
    assert brain.core.pam > 0.2
    assert brain.core.mbon_a1 > 0.0
    held = json.loads(json.dumps(brain.snapshot()))
    twin = make_brain(0, backend="nextgen", train_compression=0.2, rest_compression=5.0)
    twin.restore(held)
    assert twin.core.pam == pytest.approx(brain.core.pam)
    assert twin.core.mbon_a1 == pytest.approx(brain.core.mbon_a1)
    assert twin.core.pam_adapt == pytest.approx(brain.core.pam_adapt)

    bio_after_cs = brain.bio_min
    robot_after_cs = brain.t
    # 20 biological minutes of darkness at rest compression 5 is 4 real seconds.
    for _ in range(int(round(4.0 / 0.02))):
        brain.step(dark, dark, 0.02, bias=0.0)
        twin.step(dark, dark, 0.02, bias=0.0)
    assert brain.compression == pytest.approx(5.0)
    assert brain.bio_min - bio_after_cs == pytest.approx(20.0, abs=0.05)
    assert brain.t - robot_after_cs == pytest.approx(4.0, abs=0.05)
    assert brain.core.pam > 0.2
    assert twin.core.pam == pytest.approx(brain.core.pam)
    assert twin.core.mbon_a1 == pytest.approx(brain.core.mbon_a1)
    assert twin.core.pam_adapt == pytest.approx(brain.core.pam_adapt)

    waited = 20.0
    while brain.core.pam > 0.05 and waited < 180.0:
        for _ in range(int(round(1.0 / 0.02))):
            brain.step(dark, dark, 0.02, bias=0.0)
        waited += 5.0
    assert brain.core.pam <= 0.05
    assert 40.0 <= waited <= 90.0
    # At rest compression 5, that 40–90 biological-minute bout is 8–18 real seconds.
    assert 8.0 <= waited / 5.0 <= 18.0

    stale = dict(held)
    stale["version"] = 2
    with pytest.raises(SnapshotError, match="版"):
        brain.restore(stale)
    brain.reset_naive()
    assert brain.core.pam == 0.0
    assert brain.core.mbon_a1 == 0.0
    assert brain.core.pam_adapt == 0.0


def test_v1_robot_interface_still_exposes_mbon_readout():
    brain = make_v1_brain(0)
    triple = brain.mbon_readout(_red())
    assert len(triple) == 3
    assert all(np.isfinite(triple))
