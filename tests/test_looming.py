"""The looming detector: a fast expansion, once, of one colour."""

import importlib

import config
from looming import LoomingDetector


def _fill(red=0.0, blue=0.0, red_r=None, blue_r=None):
    return {
        "red_l": red,
        "red_r": red if red_r is None else red_r,
        "blue_l": blue,
        "blue_r": blue if blue_r is None else blue_r,
    }


def _detector(**overrides):
    fields = dict(rate=2.0, minimum=0.20, cooldown=1.0, retreat_s=0.5, retreat_mps=0.18, enabled=True)
    fields.update(overrides)
    return LoomingDetector(**fields)


def test_a_rapid_expansion_fires_once_and_names_the_colour():
    red = _detector()
    assert red.update(0.0, _fill()) is None
    assert red.update(0.1, _fill(red=0.80)) == "red"
    assert red.count == 1
    assert red.color == "red"
    assert red.commanding() is True
    status = red.status()
    assert status["enabled"] is True
    assert status["count"] == 1
    assert status["active"] is True
    assert status["color"] == "red"
    # The same approach keeps growing. Cooldown holds it to one fire.
    assert red.update(0.3, _fill(red=1.0)) is None
    assert red.count == 1
    red.touch(0.7)
    assert red.commanding() is False
    assert red.status()["active"] is False
    assert red.status()["color"] == "red"
    assert red.retreat_velocity() == -0.18

    blue = _detector()
    assert blue.update(0.0, _fill(red=0.4, blue=0.0)) is None
    # Blue is the one that expanded. A steady red does not take the event.
    assert blue.update(0.1, _fill(red=0.4, blue=0.9)) == "blue"
    assert blue.color == "blue"


def test_steady_and_slow_presentation_does_not_fire():
    steady = _detector()
    assert steady.update(0.0, _fill(blue=0.8)) is None
    assert steady.update(0.5, _fill(blue=0.8)) is None
    assert steady.update(1.0, _fill(blue=0.82)) is None
    assert steady.count == 0
    assert steady.commanding() is False

    slow = _detector()
    assert slow.update(0.0, _fill()) is None
    # 0.5 fill over 1 s is under the 2.0 /s threshold, even though it clears the floor.
    assert slow.update(1.0, _fill(red=0.5)) is None
    assert slow.update(2.0, _fill(red=0.9)) is None
    assert slow.count == 0

    exact = _detector(rate=1.0, minimum=0.1)
    assert exact.update(0.0, _fill(red=0.30)) is None
    # 0.05 in 0.1 s is 0.5 /s, under the threshold of 1.
    assert exact.update(0.1, _fill(red=0.35)) is None
    assert exact.count == 0

    under_floor = _detector(rate=1.0, minimum=0.20)
    assert under_floor.update(0.0, _fill()) is None
    # Fast enough, but the panel is still smaller than the floor.
    assert under_floor.update(0.1, _fill(red=0.15)) is None
    assert under_floor.count == 0


def test_cooldown_and_the_disabled_switch():
    det = _detector(cooldown=1.0, retreat_s=0.4)
    assert det.update(0.0, _fill()) is None
    assert det.update(0.1, _fill(blue=0.7)) == "blue"
    assert det.commanding() is True
    # Still inside the second after the fire, even though the colour jumps again.
    assert det.update(0.4, _fill(blue=0.1)) is None
    assert det.update(0.5, _fill(blue=0.95)) is None
    assert det.count == 1
    # The quiet time ends at 1.1. A new approach can fire.
    assert det.update(1.1, _fill(blue=0.1)) is None
    assert det.update(1.2, _fill(blue=0.95)) == "blue"
    assert det.count == 2
    det.set_enabled(False)
    assert det.commanding() is False
    assert det.status()["enabled"] is False
    assert det.status()["active"] is False

    quiet = _detector()
    quiet.set_enabled(False)
    assert quiet.update(0.0, _fill()) is None
    assert quiet.update(0.1, _fill(blue=1.0)) is None
    assert quiet.count == 0
    assert quiet.commanding() is False
    # The baseline moved while it was off, so a held colour is not a new loom.
    quiet.set_enabled(True)
    assert quiet.update(0.2, _fill(blue=1.0)) is None
    assert quiet.update(0.3, _fill(red=0.9, blue=0.2)) == "red"
    assert quiet.count == 1
    assert quiet.color == "red"


def test_the_larger_eye_is_the_fill_and_the_faster_colour_wins():
    det = _detector()
    assert det.update(0.0, _fill()) is None
    # Only the left eye sees the panel. That is enough.
    assert det.update(0.1, _fill(red=0.85, red_r=0.0)) == "red"
    both = _detector()
    assert both.update(0.0, _fill(red=0.1, blue=0.1)) is None
    # Both clear the gates. Blue expanded faster, so the event is blue.
    assert both.update(0.1, _fill(red=0.45, blue=0.95)) == "blue"


def test_looming_defaults_and_env_overrides(monkeypatch):
    assert config.LOOMING_ENABLED is True
    assert config.LOOMING_RATE == 2.0
    assert config.LOOMING_MIN == 0.20
    assert config.LOOMING_COOLDOWN_S == 1.0
    assert config.LOOMING_RETREAT_S == 0.5
    assert config.LOOMING_RETREAT_MPS == 0.18
    assert config._env_bool("FLY_MEMENTO_LOOMING_ENABLED_UNSET", True) is True
    assert config._env_float("FLY_MEMENTO_LOOMING_RATE_UNSET", 2.0) == 2.0

    monkeypatch.setenv("FLY_MEMENTO_LOOMING_ENABLED", "0")
    monkeypatch.setenv("FLY_MEMENTO_LOOMING_RATE", "3.5")
    monkeypatch.setenv("FLY_MEMENTO_LOOMING_MIN", "0.4")
    monkeypatch.setenv("FLY_MEMENTO_LOOMING_COOLDOWN", "2")
    monkeypatch.setenv("FLY_MEMENTO_LOOMING_RETREAT_S", "0.4")
    monkeypatch.setenv("FLY_MEMENTO_LOOMING_RETREAT_MPS", "0.1")
    importlib.reload(config)
    try:
        assert config.LOOMING_ENABLED is False
        assert config.LOOMING_RATE == 3.5
        assert config.LOOMING_MIN == 0.4
        assert config.LOOMING_COOLDOWN_S == 2.0
        assert config.LOOMING_RETREAT_S == 0.4
        assert config.LOOMING_RETREAT_MPS == 0.1
    finally:
        for name in (
            "FLY_MEMENTO_LOOMING_ENABLED",
            "FLY_MEMENTO_LOOMING_RATE",
            "FLY_MEMENTO_LOOMING_MIN",
            "FLY_MEMENTO_LOOMING_COOLDOWN",
            "FLY_MEMENTO_LOOMING_RETREAT_S",
            "FLY_MEMENTO_LOOMING_RETREAT_MPS",
        ):
            monkeypatch.delenv(name, raising=False)
        importlib.reload(config)
    assert config.LOOMING_ENABLED is True
    assert config.LOOMING_RATE == 2.0
