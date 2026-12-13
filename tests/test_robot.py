"""Colour hooks, the punish page, and one dry step of the Linux-side loop."""

import importlib
import json
import urllib.error
import urllib.request
from types import SimpleNamespace

import cv2
import numpy as np

from brain.brain import make_brain
from brain.coding import pn_code
from brain.constants import CS_MINUS_HUE, CS_PLUS_HUE, DEFAULT_COMPRESSION, VMAX, WHEEL_BIAS
from brain.wheels import drive_name, wheel_speeds
from colors import (
    BLUE_H_HIGH,
    BLUE_H_LOW,
    FRACTION_FLOOR,
    RED_H_LOW,
    RED_H_WRAP,
    REGION_MIN_FRACTION,
    Eyes,
    _large_regions,
    eye_fractions,
    pn_from_fractions,
)
import config
from config import (
    EXPLORE_BIAS,
    OMEGA_SAFE,
    REAR_TRACK_M,
    SPEED_SCALE,
    STEER_GAIN,
    WHEEL_STOP_MPS,
    _env_bool,
    _env_float,
)
from main import run, wheel_command
from motors import ListMotors
from pulse import MAX_STEPS, command_speeds, settle_speeds, wheel_pulses
from train_ui import TrainUI


def _frame(left_bgr, right_bgr, width=64, height=24):
    image = np.zeros((height, width, 3), np.uint8)
    image[:, : width // 2] = left_bgr
    image[:, width // 2 :] = right_bgr
    return image


def _solid(bgr, width=64, height=24):
    image = np.zeros((height, width, 3), np.uint8)
    image[:] = bgr
    return image


def _bgr(hue: int, saturation: int = 255, value: int = 255) -> tuple[int, int, int]:
    """BGR for a hue in degrees. OpenCV stores half of that, so ``hue`` is even."""
    pixel = np.uint8([[[hue // 2, saturation, value]]])
    colour = cv2.cvtColor(pixel, cv2.COLOR_HSV2BGR)[0, 0]
    return int(colour[0]), int(colour[1]), int(colour[2])


# fly-car's paper. Red sits near 340°. Blue is inside 180°–220°.
PAPER_RED = _bgr(340, 220, 180)
PAPER_BLUE = _bgr(200, 220, 180)


def _owner_noise():
    return {"red_l": 0.01, "red_r": 0.03, "blue_l": 0.00, "blue_r": 0.01}


def test_flycar_gates_count_the_paper_and_not_hue_zero():
    assert RED_H_LOW == -1
    assert RED_H_WRAP == 322
    assert (BLUE_H_LOW, BLUE_H_HIGH) == (180, 220)
    assert FRACTION_FLOOR == 0.05
    # The fitted red window is the high side only. Hue 0 is not this paper.
    pure = eye_fractions(_solid(_bgr(0, 255, 255)))
    assert pure["red_l"] == 0.0
    paper = eye_fractions(_solid(PAPER_RED))
    assert paper["red_l"] == 1.0
    assert paper["blue_l"] == 0.0
    wide = np.zeros((36, 640, 3), np.uint8)
    wide[:] = PAPER_RED
    assert eye_fractions(wide)["red_r"] == 1.0
    # Hue 240 is the brain's CS− code, and it is outside fly-car's blue window.
    coded_blue = eye_fractions(_solid(_bgr(240, 255, 255)))
    assert coded_blue["blue_l"] == 0.0
    window = eye_fractions(_solid(PAPER_BLUE))
    assert window["blue_l"] == 1.0
    assert window["red_l"] == 0.0


def test_red_and_blue_land_in_the_matching_eye():
    frame = _frame(PAPER_RED, PAPER_BLUE)
    fractions = eye_fractions(frame)
    assert fractions["red_l"] > fractions["red_r"]
    assert fractions["blue_r"] > fractions["blue_l"]
    assert fractions["red_l"] > 0.5
    assert fractions["blue_r"] > 0.5
    # Eight columns, left four red: five columns sit in p <= 0.65, four of them red.
    narrow = np.zeros((4, 8, 3), np.uint8)
    narrow[:, :4] = PAPER_RED
    halves = eye_fractions(narrow)
    assert halves["red_l"] == 0.8
    assert halves["red_r"] == 0.2
    mirrored = eye_fractions(narrow, mirror=True)
    assert mirrored["red_l"] == 0.2
    assert mirrored["red_r"] == 0.8


def test_a_counted_colour_is_coded_at_the_fixed_hues():
    coded = pn_from_fractions({"red_l": 0.4, "red_r": 0.0, "blue_l": 0.0, "blue_r": 0.4})
    assert np.allclose(coded[0], pn_code([0.4, 0.0], [CS_PLUS_HUE, CS_MINUS_HUE]))
    assert np.allclose(coded[1], pn_code([0.0, 0.4], [CS_PLUS_HUE, CS_MINUS_HUE]))
    assert CS_PLUS_HUE == 0.0
    assert CS_MINUS_HUE == 240.0
    left, _right = pn_from_fractions({"red_l": 0.4, "red_r": 0.0, "blue_l": 0.0, "blue_r": 0.0})
    blank = pn_code([], [])
    # Hue 0 loads the 0° bin and, across the wrap, the 315° bin.
    assert left[0] > blank[0]
    assert left[7] > blank[7]


def test_floors_drop_gray_wood_skin_and_a_speck():
    assert eye_fractions(_solid((128, 128, 128))) == {
        "red_l": 0.0,
        "red_r": 0.0,
        "blue_l": 0.0,
        "blue_r": 0.0,
    }
    # fly-car's rejected room colours: orange screen, cream wall, skin, wood.
    for bgr in ((150, 224, 255), (124, 193, 246), (138, 149, 199), (29, 84, 137)):
        assert eye_fractions(_solid(bgr))["red_l"] == 0.0
    # Cyan at 170° is below the blue window. A book spine at 210° is inside it.
    assert eye_fractions(_solid(_bgr(170, 255, 255)))["blue_l"] == 0.0
    assert eye_fractions(_solid(_bgr(210, 180, 120)))["blue_l"] == 1.0
    # Saturation or value just under the red floors.
    assert eye_fractions(_solid(_bgr(340, 99, 180)))["red_l"] == 0.0
    assert eye_fractions(_solid(_bgr(340, 220, 119)))["red_l"] == 0.0
    assert eye_fractions(_solid(_bgr(200, 160, 70)))["blue_l"] == 1.0
    mask = np.zeros((100, 100), dtype=bool)
    mask[0:5, 0:5] = True
    mask[80, 80:84] = True
    kept = _large_regions(mask)
    assert int(kept[:5, :5].sum()) == 25
    assert int(kept[80, 80:84].sum()) == 0
    assert REGION_MIN_FRACTION * mask.size == 20


def test_green_and_yellow_are_not_conditioned_colours():
    frame = _frame((0, 200, 0), (0, 200, 200))
    fractions = eye_fractions(frame)
    assert fractions["red_l"] == 0.0
    assert fractions["blue_l"] == 0.0
    assert fractions["red_r"] == 0.0
    assert fractions["blue_r"] == 0.0


def test_owner_noise_plus_the_arena_bias_is_the_creep():
    """Ungated specks do not steer. Both wheels are the arena cruise.

    The cruise is 0.35 * 0.06 m/s, 456 steps/s on the STS3032 map. The
    robot gates the fractions and passes bias 0, which the next test checks.
    """
    raw_l = pn_code([0.01, 0.00], [CS_PLUS_HUE, CS_MINUS_HUE])
    raw_r = pn_code([0.03, 0.01], [CS_PLUS_HUE, CS_MINUS_HUE])
    left, right = wheel_speeds(raw_l, raw_r, 0.0, 0.0)
    assert abs(left - WHEEL_BIAS * VMAX) < 1e-9
    assert abs(right - WHEEL_BIAS * VMAX) < 1e-9
    assert wheel_pulses(left, right) == (456, 456)


def test_noise_fractions_do_not_reach_the_brain_or_the_wheels():
    assert EXPLORE_BIAS == 0.0
    left, right = pn_from_fractions(_owner_noise())
    assert np.all(left == 0.0)
    assert np.all(right == 0.0)
    step = make_brain(0).step(left, right, 0.02, bias=EXPLORE_BIAS)
    speeds = settle_speeds(step.wheel_left, step.wheel_right, WHEEL_STOP_MPS)
    assert speeds == (0.0, 0.0)
    assert wheel_pulses(*speeds) == (0, 0)


def test_no_target_holds_the_wheels():
    dark = np.zeros(10, np.float32)
    held = wheel_speeds(dark, dark, 0.0, 0.0, bias=0.0)
    assert held == (0.0, 0.0)
    # The arena cruise is 0.35 * 0.06 m/s. On the STS3032 map that is 456
    # steps/s. The FM90 map sent the same creep as pulse 17.
    creep = wheel_speeds(dark, dark, 0.0, 0.0)
    assert abs(creep[0] - WHEEL_BIAS * VMAX) < 1e-9
    assert abs(creep[1] - WHEEL_BIAS * VMAX) < 1e-9
    assert wheel_pulses(*creep) == (456, 456)
    step = make_brain(0).step(dark, dark, 0.02, bias=0.0)
    speeds = settle_speeds(step.wheel_left, step.wheel_right, WHEEL_STOP_MPS)
    assert speeds == (0.0, 0.0)
    assert wheel_pulses(*speeds) == (0, 0)


def test_a_real_target_is_neutral_until_valence_is_learned():
    # 0.2 of each eye is past the fraction floor. Naive valence is balanced,
    # so the wheels stay at 0. A PAM approach signal drives forward, and
    # avoidance on the left eye speeds that wheel (a turn away from it).
    left, right = pn_from_fractions({"red_l": 0.2, "red_r": 0.2, "blue_l": 0.0, "blue_r": 0.0})
    plain = wheel_speeds(left, right, 0.0, 0.0, bias=0.0)
    approached = wheel_speeds(
        left, right, 0.0, 0.0, bias=0.0, approach_left=0.8, approach_right=0.8
    )
    turned = wheel_speeds(left, right, 0.4, 0.0, bias=0.0)
    assert plain == (0.0, 0.0)
    assert approached[0] > 0.0 and approached[1] > 0.0
    assert wheel_pulses(*approached) != (0, 0)
    assert turned[0] > turned[1]
    assert drive_name(
        left, right, 0.0, 0.0, 0.0, approach_left=0.8, approach_right=0.8
    ) == "approach"
    assert drive_name(left, right, 0.4, 0.0, 0.0) == "avoid"


def test_steps_are_linear_and_have_no_deadband():
    # 0.01 m/s was pulse 8 on the FM90 map and was dropped (forward start 13).
    # 60 mm and 4096 steps/rev send it as 217 steps/s, both ways.
    assert wheel_pulses(0.0, 0.0) == (0, 0)
    assert wheel_pulses(0.01, 0.01) == (217, 217)
    assert wheel_pulses(0.06, 0.06) == (1304, 1304)
    # Arguments are (v_left, v_right). The pair comes back (right, left).
    assert wheel_pulses(-0.06, 0.06) == (1304, -1304)
    assert wheel_pulses(-1.0, 1.0) == (7000, -7000)


def _robot(v_left, v_right, drive, **overrides):
    """The robot command. Defaults are the knobs ``main`` passes."""
    params = dict(
        scale=SPEED_SCALE,
        steer_gain=STEER_GAIN,
        omega_safe=OMEGA_SAFE,
        track_m=REAR_TRACK_M,
        floor=WHEEL_STOP_MPS,
    )
    params.update(overrides)
    return command_speeds(v_left, v_right, drive, **params)


def test_speed_knobs_default_to_the_robot_retune(monkeypatch):
    assert _env_float("FLY_MEMENTO_SPEED_SCALE_UNSET", 3.0) == 3.0
    monkeypatch.setenv("FLY_MEMENTO_SPEED_SCALE", "  ")
    assert _env_float("FLY_MEMENTO_SPEED_SCALE", 3.0) == 3.0
    monkeypatch.setenv("FLY_MEMENTO_SPEED_SCALE", "4.5")
    assert _env_float("FLY_MEMENTO_SPEED_SCALE", 3.0) == 4.5
    monkeypatch.setenv("FLY_MEMENTO_STEER_GAIN", "0.25")
    assert _env_float("FLY_MEMENTO_STEER_GAIN", 0.5) == 0.25
    monkeypatch.setenv("FLY_MEMENTO_OMEGA_SAFE", "6.75")
    assert _env_float("FLY_MEMENTO_OMEGA_SAFE", 1.0) == 6.75
    # Import reads the env once. This process has the defaults.
    assert SPEED_SCALE == 5.0
    assert STEER_GAIN == 0.5
    assert OMEGA_SAFE == 6.75
    assert REAR_TRACK_M == 0.0975
    assert WHEEL_STOP_MPS == 0.0


def test_speed_scale_keeps_idle_and_scales_approach_and_avoid():
    assert _robot(0.0, 0.0, "none") == (0.0, 0.0)
    assert _robot(0.0, 0.0, "approach") == (0.0, 0.0)
    assert _robot(0.0, 0.0, "avoid") == (0.0, 0.0)
    assert wheel_pulses(*_robot(0.0, 0.0, "none")) == (0, 0)

    dark = np.zeros(10, np.float32)
    held = wheel_speeds(dark, dark, 0.0, 0.0, bias=0.0)
    assert held == (0.0, 0.0)
    assert _robot(*held, "none") == (0.0, 0.0)

    # Equal learned approach: the difference is 0, so steer and the yaw cap do nothing.
    # Naive colour (approach 0) is not this command.
    red_l, red_r = pn_from_fractions({"red_l": 1.0, "red_r": 1.0, "blue_l": 0.0, "blue_r": 0.0})
    naive_l, naive_r = wheel_speeds(red_l, red_r, 0.0, 0.0, bias=0.0)
    assert naive_l == 0.0 and naive_r == 0.0
    eq_l, eq_r = wheel_speeds(
        red_l, red_r, 0.0, 0.0, bias=0.0, approach_left=1.0, approach_right=1.0
    )
    assert drive_name(
        red_l, red_r, 0.0, 0.0, 0.0, approach_left=1.0, approach_right=1.0
    ) == "approach"
    assert abs(eq_l - 0.06) < 1e-9 and abs(eq_r - 0.06) < 1e-9
    out_l, out_r = _robot(eq_l, eq_r, "approach")
    assert abs(out_l - eq_l * SPEED_SCALE) < 1e-12
    assert abs(out_r - eq_r * SPEED_SCALE) < 1e-12
    assert abs(out_l - 0.30) < 1e-12

    blue_l, blue_r = pn_from_fractions({"red_l": 0.0, "red_r": 0.0, "blue_l": 0.5, "blue_r": 0.5})
    blue_eq_l, blue_eq_r = wheel_speeds(
        blue_l, blue_r, 0.0, 0.0, bias=0.0, approach_left=1.0, approach_right=1.0
    )
    assert drive_name(
        blue_l, blue_r, 0.0, 0.0, 0.0, approach_left=1.0, approach_right=1.0
    ) == "approach"
    scaled_l, scaled_r = _robot(blue_eq_l, blue_eq_r, "approach")
    assert abs(scaled_l - blue_eq_l * SPEED_SCALE) < 1e-12
    assert abs(scaled_r - blue_eq_r * SPEED_SCALE) < 1e-12

    # Avoidance is not steer-shaped. At scale 5 the brain clip (±VMAX)
    # peaks near 6.2 rad/s, still under the yaw cap.
    view_l, view_r = pn_from_fractions({"red_l": 0.2, "red_r": 0.2, "blue_l": 0.0, "blue_r": 0.0})
    av_l, av_r = wheel_speeds(view_l, view_r, 0.8, 0.1, bias=0.0)
    assert drive_name(view_l, view_r, 0.8, 0.1, 0.0) == "avoid"
    assert abs(av_r - av_l) > 1e-3
    got_l, got_r = _robot(av_l, av_r, "avoid")
    assert abs(got_l - av_l * SPEED_SCALE) < 1e-9
    assert abs(got_r - av_r * SPEED_SCALE) < 1e-9
    assert abs(got_r - got_l) / REAR_TRACK_M < OMEGA_SAFE

    # The floor is applied to the commanded speed, after the scale.
    assert _robot(0.001, 0.001, "approach", floor=0.02) == (0.0, 0.0)
    kept_l, kept_r = _robot(0.02, 0.02, "avoid", floor=0.02)
    assert abs(kept_l - 0.10) < 1e-12 and abs(kept_r - 0.10) < 1e-12
    dropped_l, dropped_r = _robot(0.001, 0.06, "avoid", floor=0.02)
    assert dropped_l == 0.0
    assert abs(dropped_r - 0.30) < 1e-12
    assert wheel_pulses(dropped_l, dropped_r) == wheel_pulses(0.0, 0.30)


def test_approach_shrinks_the_difference_and_avoid_does_not():
    left_pn, right_pn = pn_from_fractions(
        {"red_l": 0.0, "red_r": 0.0, "blue_l": 0.15, "blue_r": 0.8}
    )
    brain_l, brain_r = wheel_speeds(
        left_pn, right_pn, 0.0, 0.0, bias=0.0, approach_left=0.3, approach_right=0.9
    )
    assert drive_name(
        left_pn, right_pn, 0.0, 0.0, 0.0, approach_left=0.3, approach_right=0.9
    ) == "approach"
    assert abs(brain_r - brain_l) > 1e-3
    scaled_mean = 0.5 * (brain_l + brain_r) * SPEED_SCALE
    scaled_diff = (brain_r - brain_l) * SPEED_SCALE

    app_l, app_r = _robot(brain_l, brain_r, "approach")
    assert abs(0.5 * (app_l + app_r) - scaled_mean) < 1e-9
    assert abs((app_r - app_l) - scaled_diff * STEER_GAIN) < 1e-9

    # Same pair, labelled avoid: the difference is scaled and not shrunk.
    avoid_l, avoid_r = _robot(brain_l, brain_r, "avoid")
    assert abs(0.5 * (avoid_l + avoid_r) - scaled_mean) < 1e-9
    assert abs((avoid_r - avoid_l) - scaled_diff) < 1e-9

    # Retreat plus the held spin, labelled avoid. The difference is not
    # shrunk. The robot's own command drops this yaw unless AVOID_SPIN.
    # 0.35 keeps one wheel inside the clip, so the spin is still a difference.
    red_l, red_r = pn_from_fractions({"red_l": 1.0, "red_r": 1.0, "blue_l": 0.0, "blue_r": 0.0})
    spin_l, spin_r = wheel_speeds(red_l, red_r, 0.35, 0.35, bias=0.0, spin=1.0)
    assert spin_l < 0.0 and spin_r < 0.0
    assert abs(spin_r - spin_l) > 1e-3
    assert drive_name(red_l, red_r, 0.35, 0.35, 0.0) == "avoid"
    got_l, got_r = _robot(spin_l, spin_r, "avoid")
    assert abs(0.5 * (got_l + got_r) - 0.5 * (spin_l + spin_r) * SPEED_SCALE) < 1e-9
    assert abs((got_r - got_l) - (spin_r - spin_l) * SPEED_SCALE) < 1e-9
    # An approach label on this reversing pair would have halved the difference.
    shaped_l, shaped_r = _robot(spin_l, spin_r, "approach")
    assert abs((shaped_r - shaped_l) - (spin_r - spin_l) * SPEED_SCALE * STEER_GAIN) < 1e-9


def _filled(colour):
    fractions = {"red_l": 0.0, "red_r": 0.0, "blue_l": 0.0, "blue_r": 0.0}
    fractions[f"{colour}_l"] = 1.0
    fractions[f"{colour}_r"] = 1.0
    return pn_from_fractions(fractions)


def _avoid_step(colour, avoid_left, avoid_right, spin, approach_left=0.0, approach_right=0.0):
    """The brain pair, including the held spin the robot may then drop."""
    pn_left, pn_right = _filled(colour)
    step_left, step_right = wheel_speeds(
        pn_left,
        pn_right,
        avoid_left,
        avoid_right,
        bias=EXPLORE_BIAS,
        spin=spin,
        approach_left=approach_left,
        approach_right=approach_right,
    )
    step = SimpleNamespace(
        avoid_left=avoid_left,
        avoid_right=avoid_right,
        approach_left=approach_left,
        approach_right=approach_right,
        wheel_left=step_left,
        wheel_right=step_right,
    )
    return pn_left, pn_right, step


def test_avoid_spin_defaults_off(monkeypatch):
    assert config.AVOID_SPIN is False
    assert _env_bool("FLY_MEMENTO_AVOID_SPIN_UNSET", False) is False
    monkeypatch.setenv("FLY_MEMENTO_AVOID_SPIN", "  ")
    assert _env_bool("FLY_MEMENTO_AVOID_SPIN", False) is False
    monkeypatch.setenv("FLY_MEMENTO_AVOID_SPIN", "1")
    assert _env_bool("FLY_MEMENTO_AVOID_SPIN", False) is True
    monkeypatch.setenv("FLY_MEMENTO_AVOID_SPIN", "true")
    assert _env_bool("FLY_MEMENTO_AVOID_SPIN", False) is True
    monkeypatch.setenv("FLY_MEMENTO_AVOID_SPIN", "TRUE")
    assert _env_bool("FLY_MEMENTO_AVOID_SPIN", False) is True
    monkeypatch.setenv("FLY_MEMENTO_AVOID_SPIN", "0")
    assert _env_bool("FLY_MEMENTO_AVOID_SPIN", False) is False
    monkeypatch.setenv("FLY_MEMENTO_AVOID_SPIN", "false")
    assert _env_bool("FLY_MEMENTO_AVOID_SPIN", False) is False


def test_centred_avoidance_reverses_straight():
    """A punished colour filling both eyes backs up with no held spin."""
    assert config.AVOID_SPIN is False
    for colour in ("red", "blue"):
        # Saturated avoidance clips the brain's held spin as well.
        pn_left, pn_right, step = _avoid_step(colour, 0.9, 0.9, spin=1.0)
        assert step.wheel_left == step.wheel_right
        assert step.wheel_left < 0.0
        v_left, v_right, source = wheel_command(pn_left, pn_right, step, 1.0)
        plain_l, plain_r = wheel_speeds(
            pn_left, pn_right, 0.9, 0.9, bias=EXPLORE_BIAS, spin=0.0
        )
        assert plain_l == plain_r and plain_l < 0.0
        assert (v_left, v_right) == _robot(plain_l, plain_r, "avoid")
        assert v_left == v_right
        assert v_left < 0.0
        assert source == "avoid"
        # A milder match still yaws in the brain. The robot drops that yaw.
        pn_left, pn_right, step = _avoid_step(colour, 0.35, 0.35, spin=1.0)
        assert step.wheel_right > step.wheel_left
        v_left, v_right, source = wheel_command(pn_left, pn_right, step, 1.0)
        plain_l, plain_r = wheel_speeds(
            pn_left, pn_right, 0.35, 0.35, bias=EXPLORE_BIAS, spin=0.0
        )
        assert plain_l == plain_r and plain_l < 0.0
        assert (v_left, v_right) == _robot(plain_l, plain_r, "avoid")
        assert v_left == v_right
        assert source == "avoid"


def test_off_centre_avoidance_turns_away_from_the_stronger_eye():
    """A stronger right eye reverses the left wheel more.

    A faster right wheel is a left turn, away from the right eye. Both
    wheels stay in reverse. The levels stay under the clip, so the cross
    is not flattened to ``-VMAX`` on both sides.
    """
    assert config.AVOID_SPIN is False
    for colour in ("red", "blue"):
        for avoid_left, avoid_right in ((0.30, 0.40), (0.40, 0.30)):
            # The brain would hold a spin here (|right - left| < 0.25).
            held = 1.0 if avoid_right >= avoid_left else -1.0
            pn_left, pn_right, step = _avoid_step(colour, avoid_left, avoid_right, spin=held)
            assert step.wheel_left != step.wheel_right
            v_left, v_right, source = wheel_command(pn_left, pn_right, step, held)
            plain_l, plain_r = wheel_speeds(
                pn_left, pn_right, avoid_left, avoid_right, bias=EXPLORE_BIAS, spin=0.0
            )
            assert (v_left, v_right) == _robot(plain_l, plain_r, "avoid")
            assert v_left < 0.0 and v_right < 0.0
            assert source == "avoid"
            if avoid_right > avoid_left:
                assert v_right > v_left
            else:
                assert v_left > v_right


def test_approach_and_idle_are_unchanged_without_the_held_spin(monkeypatch):
    pn_left, pn_right = _filled("red")
    step_l, step_r = wheel_speeds(
        pn_left, pn_right, 0.0, 0.0, bias=EXPLORE_BIAS, spin=0.0, approach_left=1.0, approach_right=1.0
    )
    step = SimpleNamespace(
        avoid_left=0.0,
        avoid_right=0.0,
        approach_left=1.0,
        approach_right=1.0,
        wheel_left=step_l,
        wheel_right=step_r,
    )
    forward = wheel_command(pn_left, pn_right, step, 0.0)
    assert forward[0] == forward[1]
    assert forward[0] > 0.0
    assert forward[2] == "approach"
    assert (forward[0], forward[1]) == _robot(step_l, step_r, "approach")

    dark = np.zeros(10, np.float32)
    idle = SimpleNamespace(avoid_left=0.0, avoid_right=0.0, wheel_left=0.0, wheel_right=0.0)
    assert wheel_command(dark, dark, idle, 0.0) == (0.0, 0.0, "none")

    # The brain applies no spin on approach or idle, so the flag changes nothing.
    monkeypatch.setattr(config, "AVOID_SPIN", True)
    assert wheel_command(pn_left, pn_right, step, 0.0) == forward
    assert wheel_command(dark, dark, idle, 0.0) == (0.0, 0.0, "none")


def test_avoid_spin_env_restores_the_held_turn(monkeypatch):
    for raw in ("1", "true"):
        monkeypatch.setenv("FLY_MEMENTO_AVOID_SPIN", raw)
        importlib.reload(config)
        try:
            assert config.AVOID_SPIN is True
            # Full avoidance clips both wheels, so the held spin does not show.
            pn_left, pn_right, step = _avoid_step("red", 0.9, 0.9, spin=1.0)
            v_left, v_right, source = wheel_command(pn_left, pn_right, step, 1.0)
            assert v_left == v_right
            assert v_left < 0.0
            assert source == "avoid"
            assert (v_left, v_right) == _robot(step.wheel_left, step.wheel_right, "avoid")

            # Mild unrewarded avoidance still reverses. The held yaw turns
            # the pair, and retreat plus that yaw are scored as avoidance.
            mild_l, mild_r, mild = _avoid_step("blue", 0.35, 0.35, spin=1.0)
            mild_v_l, mild_v_r, mild_source = wheel_command(mild_l, mild_r, mild, 1.0)
            assert mild_v_l != mild_v_r
            assert mild_source == "avoid"
            assert (mild_v_l, mild_v_r) == _robot(mild.wheel_left, mild.wheel_right, "avoid")
        finally:
            monkeypatch.delenv("FLY_MEMENTO_AVOID_SPIN", raising=False)
            importlib.reload(config)
        assert config.AVOID_SPIN is False

    # Same mild pair with the flag off is straight retreat: nothing has been
    # rewarded, so there is no approach term for the avoidance to beat.
    pn_left, pn_right, step = _avoid_step("blue", 0.35, 0.35, spin=1.0)
    v_left, v_right, source = wheel_command(pn_left, pn_right, step, 1.0)
    assert v_left == v_right
    assert v_left < 0.0
    assert source == "avoid"
    # A learned approach that outweighs that avoidance stays forward and straight.
    # Avoidance of 0.2 leaves room: the cross is 2.5*0.2, the pull is 0.8.
    pn_left, pn_right, step = _avoid_step(
        "blue", 0.2, 0.2, spin=1.0, approach_left=1.0, approach_right=1.0
    )
    v_left, v_right, source = wheel_command(pn_left, pn_right, step, 1.0)
    assert v_left == v_right
    assert v_left > 0.0
    assert source == "approach"


def test_yaw_cap_keeps_the_mean_and_enforces_omega_safe():
    # 0.30 m/s and 0, times SPEED_SCALE, is a 1.50 m/s difference: about
    # 15.4 rad/s on the 0.0975 m track. Avoidance is not steer-shrunk,
    # so the cap is what brings it back to OMEGA_SAFE.
    raw_l, raw_r = 0.0, 0.30
    mean = 0.5 * (raw_l + raw_r) * SPEED_SCALE
    avoid_l, avoid_r = _robot(raw_l, raw_r, "avoid")
    assert abs(0.5 * (avoid_l + avoid_r) - mean) < 1e-9
    omega = (avoid_r - avoid_l) / REAR_TRACK_M
    assert omega > 0.0
    assert abs(omega - OMEGA_SAFE) < 1e-9

    other_l, other_r = _robot(0.30, 0.0, "avoid")
    assert abs(0.5 * (other_l + other_r) - mean) < 1e-9
    assert abs((other_r - other_l) / REAR_TRACK_M + OMEGA_SAFE) < 1e-9

    # That same pair, halved for approach, is still over the cap at
    # scale 5. A milder pair stays under it, so the steer shrink is
    # what this assertion sees.
    mild_l, mild_r = 0.0, 0.20
    app_l, app_r = _robot(mild_l, mild_r, "approach")
    app_mean = 0.5 * (mild_l + mild_r) * SPEED_SCALE
    assert abs(0.5 * (app_l + app_r) - app_mean) < 1e-9
    app_omega = (app_r - app_l) / REAR_TRACK_M
    expect = (mild_r - mild_l) * SPEED_SCALE * STEER_GAIN / REAR_TRACK_M
    assert abs(app_omega - expect) < 1e-9
    assert abs(app_omega) < OMEGA_SAFE

    # A pair already inside the cap is scaled and otherwise left alone.
    inside_l, inside_r = _robot(0.01, 0.02, "avoid")
    assert abs(inside_l - 0.05) < 1e-12
    assert abs(inside_r - 0.10) < 1e-12


def test_scaled_wheel_pulses_stay_inside_the_sts3032_limit():
    pairs = (
        (0.0, 0.0, "none"),
        (0.06, 0.06, "approach"),
        (0.06, 0.06, "avoid"),
        (-0.06, 0.06, "avoid"),
        (0.06, -0.06, "avoid"),
        (-0.06, -0.06, "avoid"),
        (0.06, 0.018, "approach"),
        (0.0, 0.30, "avoid"),
        (0.0, 0.30, "approach"),
        (-1.0, 1.0, "avoid"),
    )
    for v_left, v_right, drive in pairs:
        commanded = _robot(v_left, v_right, drive)
        pulses = wheel_pulses(*commanded)
        assert abs(pulses[0]) <= MAX_STEPS
        assert abs(pulses[1]) <= MAX_STEPS
        assert abs(commanded[1] - commanded[0]) / REAR_TRACK_M <= OMEGA_SAFE + 1e-9
    # Brain max, scaled by 5, rounds to 6519 steps/s. The map's ceiling is 7000.
    # 0.18 m/s is the looming retreat, not the learned top speed.
    assert wheel_pulses(*_robot(0.06, 0.06, "avoid")) == (6519, 6519)
    assert wheel_pulses(*_robot(-0.06, 0.06, "avoid")) == (6519, -6519)
    assert wheel_pulses(0.30, 0.30) == (6519, 6519)
    assert wheel_pulses(0.18, 0.18) == (3911, 3911)
    assert 6519 < MAX_STEPS


def test_punish_page_sets_a_shock_and_the_switches():
    brain = make_brain(1)
    page = TrainUI(brain, host="127.0.0.1", port=0).start()
    try:
        base = f"http://127.0.0.1:{page.port}"
        page_bytes = urllib.request.urlopen(base + "/", timeout=2).read()
        assert "バツ".encode() in page_bytes
        assert "赤".encode() in page_bytes
        assert "青".encode() in page_bytes
        urllib.request.urlopen(urllib.request.Request(base + "/punish", method="POST"), timeout=2)
        assert brain.shock_pending
        body = json.dumps({"eps": False, "osc": False}).encode()
        urllib.request.urlopen(
            urllib.request.Request(
                base + "/flags",
                data=body,
                method="POST",
                headers={"Content-Type": "application/json"},
            ),
            timeout=2,
        )
        assert brain.dan.eps == 0.0
        assert brain.dan.osc is False
        urllib.request.urlopen(urllib.request.Request(base + "/cycle", method="POST"), timeout=2)
        assert brain.in_cycle
        state = json.loads(urllib.request.urlopen(base + "/state", timeout=2).read())
        assert state["cycle"] == "cycle"
        assert state["eps"] is False
        brain.mb.eligibility[:] = 1.0
        brain.step(pn_code([0.5], [CS_PLUS_HUE]), pn_code([0.5], [CS_PLUS_HUE]), 0.02, in_train=True)
        assert brain.n_shocks == 1
        assert float(brain.mb.S.mean()) > 0.1
    finally:
        page.close()


class _Clock:
    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    def sleep(self, dt):
        self.t += float(dt)


def _drive(brain, eyes, events, duration):
    """The Linux loop, with a virtual clock and the phone buttons."""
    pending = list(events)
    phase = []

    def on_tick(elapsed):
        while pending and pending[0][0] <= elapsed + 1e-9:
            _when, action, payload = pending.pop(0)
            if action == "frame":
                eyes.frame = _solid((0, 0, 0) if payload is None else payload)
            elif action == "punish":
                brain.request_shock()
            elif action == "cycle":
                brain.toggle_cycle()
        if not phase or elapsed - phase[-1][0] >= 0.5:
            phase.append((elapsed, float(brain.dan.D[0]), float(brain.mb.L.mean()), float(brain.mb.S.mean()), float(brain.mb.A.mean()), float(brain.mb.phi)))

    run(
        brain=brain,
        eyes=eyes,
        motors=ListMotors(),
        port=0,
        duration=duration,
        dry=True,
        clock=_Clock(),
        on_tick=on_tick,
        # A paper swap is a step in the fill. Leave the reflex off so this
        # stays a test of the button and the round.
        looming=False,
    )
    return phase


def _rounds(gap):
    """Five rounds. Red is punished, blue is shown and not punished.

    gap is None when the round button is never pressed. Otherwise it is the
    rest, in robot seconds, after 周を終えて休む.
    """
    events = []
    t = 0.0
    for _ in range(5):
        if gap is not None:
            events.append((t, "cycle", None))
        events.append((t, "frame", PAPER_RED))
        events.append((t + 1.0, "punish", None))
        events.append((t + 1.5, "frame", PAPER_BLUE))
        if gap is None:
            events.append((t + 3.0, "frame", None))
            t += 3.5
        else:
            events.append((t + 3.0, "frame", None))
            events.append((t + 3.0, "cycle", None))
            t += 3.0 + gap
    return events, t


def test_punish_outside_a_round_is_not_ignored():
    brain = make_brain(1, compression=1.0)
    page = TrainUI(brain, host="127.0.0.1", port=0).start()
    try:
        base = f"http://127.0.0.1:{page.port}"
        html = urllib.request.urlopen(base + "/", timeout=2).read().decode()
        assert "周の外でも効く" in html
        assert "赤" in html and "青" in html
        assert brain.in_cycle is False
        brain.mb.eligibility[:] = 1.0
        urllib.request.urlopen(urllib.request.Request(base + "/punish", method="POST"), timeout=2)
        brain.step(pn_code([0.5], [CS_PLUS_HUE]), pn_code([0.5], [CS_PLUS_HUE]), 0.02, in_train=brain.in_cycle)
        state = json.loads(urllib.request.urlopen(base + "/state", timeout=2).read())
    finally:
        page.close()
    assert state["cycle"] == "rest"
    assert state["rounds"] == 0
    assert state["shocks"] == 1
    assert state["S"] > 0.1
    assert state["LTM"] == 0.0
    assert "休息中でもバツは効く" in state["note"]
    assert "mp1" in state and "mv1" in state


def test_paper_red_without_a_round_writes_arm_and_not_ltm():
    # 5x (red paper 1.5 s, バツ at 1 s, blue 1.5 s). No round button.
    fill = eye_fractions(_solid(PAPER_RED))
    assert fill["red_l"] == 1.0
    assert fill["red_l"] >= FRACTION_FLOOR
    assert eye_fractions(_solid(_bgr(0, 255, 255)))["red_l"] == 0.0
    brain = make_brain(1, compression=1.0)
    events, end = _rounds(None)
    phase = _drive(brain, Eyes(), events, end + 12.0)
    status = brain.status()
    assert brain.n_shocks == 5
    assert status["cycle"] == "rest"
    assert status["mode"] == "wait"
    assert status["S"] > 0.01
    assert status["ARM"] > 0.005
    assert status["LTM"] == 0.0
    assert status["phi"] == 0.0
    assert status["shock_elig"] >= 0.05
    assert "休息中でもバツは効く" in status["note"]
    swing = max(sample[1] for sample in phase) - min(sample[1] for sample in phase)
    assert swing > 1.0


def test_spaced_red_writes_ltm_and_a_short_rest_does_not():
    spaced = make_brain(1, compression=1.0)
    spaced_events, _end = _rounds(15.0)
    early = {"ltm": None}
    pending = list(spaced_events)
    phase = []

    def on_tick(elapsed, brain=spaced, eyes=None):
        while pending and pending[0][0] <= elapsed + 1e-9:
            _when, action, payload = pending.pop(0)
            if action == "frame":
                eyes.frame = _solid((0, 0, 0) if payload is None else payload)
            elif action == "punish":
                brain.request_shock()
            elif action == "cycle":
                brain.toggle_cycle()
        # Still in the first rest: round 2 has not started, so no window yet.
        if elapsed >= 17.0 and early["ltm"] is None:
            early["ltm"] = float(brain.mb.L.mean())
        if not phase or elapsed - phase[-1][0] >= 0.5:
            phase.append((elapsed, float(brain.dan.D[0]), float(brain.mb.L.mean())))

    eyes = Eyes()
    run(
        brain=spaced,
        eyes=eyes,
        motors=ListMotors(),
        port=0,
        duration=90.0,
        dry=True,
        clock=_Clock(),
        on_tick=lambda elapsed: on_tick(elapsed, eyes=eyes),
        looming=False,
    )
    assert early["ltm"] == 0.0
    status = spaced.status()
    assert status["rounds"] == 5
    assert status["LTM"] > 0.003
    assert status["phi"] < 0.01
    assert "長期記憶の窓" in status["note"] or status["LTM"] > 0.003
    assert max(sample[1] for sample in phase) - min(sample[1] for sample in phase) > 1.0

    massed = make_brain(1, compression=1.0)
    massed_events, massed_end = _rounds(2.0)
    _drive(massed, Eyes(), massed_events, massed_end + 1.0)
    massed_status = massed.status()
    assert massed_status["rounds"] == 5
    assert massed_status["LTM"] == 0.0
    assert massed_status["phi"] > 0.9
    assert massed_status["S"] > 0.01
    assert "疲労" in massed_status["note"]


def test_dry_loop_logs_a_shock_with_traces_and_pulses(capsys):
    brain = make_brain(0, compression=1.0)
    brain.mb.eligibility[:] = 1.0
    brain.request_shock()
    eyes = Eyes()
    eyes.frame = _solid(PAPER_RED)
    motors = ListMotors()
    run(brain=brain, eyes=eyes, motors=motors, port=0, duration=0.2, dry=True)
    text = capsys.readouterr().out
    assert brain.n_shocks == 1
    assert "punish yes" in text
    assert "red " in text
    assert "blue " in text
    assert "mbon L:" in text
    assert "ARM" in text and "LTM" in text
    assert "pulse R:" in text
    assert "drive " in text
    assert motors.commands[-1] == (0, 0)
    assert any(right != 0 or left != 0 for right, left in motors.commands[:-1])


def test_dry_loop_sends_wheel_commands_for_a_red_frame():
    """Naive red is balanced, so the loop holds the wheels."""
    brain = make_brain(0, compression=1.0)
    eyes = Eyes()
    eyes.frame = _solid(PAPER_RED)
    motors = ListMotors()
    run(brain=brain, eyes=eyes, motors=motors, port=0, duration=0.25, dry=True)
    assert motors.commands
    assert all(command == (0, 0) for command in motors.commands)


def test_dry_loop_logs_the_scaled_command_in_metres_and_steps(capsys):
    brain = make_brain(0, compression=1.0)
    eyes = Eyes()
    eyes.frame = _solid(PAPER_RED)
    motors = ListMotors()
    run(
        brain=brain,
        eyes=eyes,
        motors=motors,
        port=0,
        duration=0.25,
        dry=True,
        clock=_Clock(),
    )
    text = capsys.readouterr().out
    # Naive red: balanced MBONs, bias 0, wheels stay at 0.
    assert "wheel R:0.000 L:0.000" in text
    assert "drive none" in text
    assert all(command == (0, 0) for command in motors.commands)

    # A fully depressed avoidance MBON (R_L = 1) is approach at VMAX,
    # then × SPEED_SCALE. The log is that command, not the brain's 0.06 m/s.
    rewarded = make_brain(0, compression=1.0)
    rewarded.mb.R_L[:] = 1.0
    eyes = Eyes()
    eyes.frame = _solid(PAPER_RED)
    motors = ListMotors()
    run(
        brain=rewarded,
        eyes=eyes,
        motors=motors,
        port=0,
        duration=0.25,
        dry=True,
        clock=_Clock(),
    )
    text = capsys.readouterr().out
    assert "wheel R:0.300 L:0.300" in text
    assert "wheel R:0.060" not in text
    assert "pulse R:6519 L:6519" in text
    assert "drive approach" in text
    assert (6519, 6519) in motors.commands
    assert motors.commands[-1] == (0, 0)


def test_dry_loop_stands_still_with_no_target_and_with_noise(capsys):
    from colors import Eyes

    blank = Eyes()
    blank.frame = np.zeros((24, 64, 3), np.uint8)
    motors = ListMotors()
    run(brain=make_brain(0), eyes=blank, motors=motors, port=0, duration=0.25, dry=True)
    assert motors.commands
    assert all(command == (0, 0) for command in motors.commands)
    text = capsys.readouterr().out
    assert "wheel R:0.000 L:0.000" in text
    assert "pulse R:0 L:0" in text
    assert "drive none" in text

    # One blob the region cut keeps, still under the 0.05 eye floor.
    speck = np.zeros((50, 50, 3), np.uint8)
    speck[:8, :8] = PAPER_RED
    noisy = Eyes()
    noisy.frame = speck
    motors = ListMotors()
    run(brain=make_brain(0), eyes=noisy, motors=motors, port=0, duration=0.25, dry=True)
    assert all(command == (0, 0) for command in motors.commands)
    seen = eye_fractions(speck)
    assert 0.0 < seen["red_l"] < FRACTION_FLOOR


def _expected_auto_shocks(duration, compression):
    """Shocks once the punished colour has been in view for 1 biological minute."""
    first = 1.0 / compression
    interval = 1.2 / compression
    expected = 0
    t = first
    while t <= duration + 1e-9:
        expected += 1
        t += interval
    return expected


def _run_auto(color, duration, compression, punish=None):
    brain = make_brain(1, compression=compression)
    page = TrainUI(brain, host="127.0.0.1", port=0)
    if punish is None:
        page.protocol.start("spaced", rounds=1, cue=False)
    else:
        page.protocol.start("spaced", rounds=1, cue=False, punish=punish)
    eyes = Eyes()
    eyes.frame = _solid(color)
    try:
        run(
            brain=brain,
            eyes=eyes,
            motors=ListMotors(),
            page=page,
            duration=duration,
            dry=True,
            clock=_Clock(),
        )
    finally:
        page.close()
    return brain


def test_robot_loop_punishes_blue_in_view_and_not_red(tmp_path, monkeypatch):
    monkeypatch.setenv("FLY_MEMENTO_DATA", str(tmp_path))
    blue = eye_fractions(_solid(PAPER_BLUE))
    red = eye_fractions(_solid(PAPER_RED))
    assert blue["blue_l"] >= FRACTION_FLOOR
    assert blue["red_l"] < FRACTION_FLOOR
    assert red["red_l"] >= FRACTION_FLOOR
    assert red["blue_l"] < FRACTION_FLOOR
    comp = DEFAULT_COMPRESSION
    duration = 1.0
    expected = _expected_auto_shocks(duration, comp)
    assert expected >= 1

    punished = _run_auto(PAPER_BLUE, duration, comp, punish="blue")
    assert punished.n_shocks == expected
    assert float(punished.mb.S.mean()) > 0.0

    spared = _run_auto(PAPER_RED, duration, comp, punish="blue")
    assert spared.n_shocks == 0

    # Omitting punish is still the historical red protocol.
    historical = _run_auto(PAPER_RED, duration, comp)
    assert historical.n_shocks == expected
    quiet = _run_auto(PAPER_BLUE, duration, comp)
    assert quiet.n_shocks == 0


def test_start_api_defaults_to_red_and_rejects_unknown_colours():
    brain = make_brain(1, compression=DEFAULT_COMPRESSION)
    page = TrainUI(brain, host="127.0.0.1", port=0).start()
    try:
        base = f"http://127.0.0.1:{page.port}"
        html = urllib.request.urlopen(base + "/", timeout=2).read().decode()
        assert 'id="punish-color"' in html
        assert "罰する色" in html
        assert 'value="red"' in html and 'value="blue"' in html
        assert "punish: punishColor.value" in html
        state = json.loads(urllib.request.urlopen(base + "/state", timeout=2).read())
        assert state["protocol"]["punish"] == "red"
        assert state["protocol"]["phase"] == "idle"
        default = _post_json(base + "/protocol/start", {"protocol": "single", "rounds": 1, "cue": False})
        assert default["ok"] is True
        assert default["protocol"]["punish"] == "red"
        assert default["protocol"]["prompt"] == "赤を見せて"
        chosen = _post_json(base + "/protocol/start", {"protocol": "single", "rounds": 1, "punish": "blue"})
        assert chosen["ok"] is True
        assert chosen["protocol"]["punish"] == "blue"
        assert chosen["protocol"]["phase"] == "blue"
        assert chosen["protocol"]["prompt"] == "青を見せて"
        state = json.loads(urllib.request.urlopen(base + "/state", timeout=2).read())
        assert state["protocol"]["punish"] == "blue"
        assert state["protocol"]["prompt"] == "青を見せて"
        for name in ("green", "赤", "RED", ""):
            rejected = _post_json(base + "/protocol/start", {"protocol": "single", "rounds": 1, "punish": name})
            assert rejected["ok"] is False
            assert "罰" in rejected["error"]
        rejected = _post_json(base + "/protocol/start", {"protocol": "single", "rounds": 1, "punish": True})
        assert rejected["ok"] is False
        assert "罰" in rejected["error"]
        state = json.loads(urllib.request.urlopen(base + "/state", timeout=2).read())
        assert state["protocol"]["running"] is True
        assert state["protocol"]["punish"] == "blue"
        assert state["protocol"]["prompt"] == "青を見せて"
    finally:
        page.close()


class ScriptEyes:
    """Eye fills the test sets by hand. Nothing opens a camera."""

    def __init__(self):
        self.red = 0.0
        self.blue = 0.0
        self.fractions = {"red_l": 0.0, "red_r": 0.0, "blue_l": 0.0, "blue_r": 0.0}

    def read(self):
        self.fractions = {
            "red_l": self.red,
            "red_r": self.red,
            "blue_l": self.blue,
            "blue_r": self.blue,
        }
        left, right = pn_from_fractions(self.fractions)
        return left, right, dict(self.fractions)

    def close(self):
        return None


def _one_blue_jump(elapsed):
    """A held blue panel, then one jump. The jump is the loom."""
    if elapsed < 0.35:
        return 0.0, 0.30
    return 0.0, 0.95


def _follow(eyes, levels):
    def on_tick(elapsed):
        eyes.red, eyes.blue = levels(elapsed)
    return on_tick


def _teach_levels(elapsed):
    """Repeated blue looms, a steady blue, then a slow red that must not loom."""
    if elapsed < 7.5:
        cycle = elapsed % 1.2
        return 0.0, (0.90 if cycle >= 0.7 else 0.25)
    if elapsed < 8.5:
        return 0.0, 0.80
    if elapsed < 9.5:
        return min(0.80, (elapsed - 8.5) * 0.80), 0.0
    return 0.80, 0.0


def test_reward_page_exposes_pam_and_the_looming_switch():
    brain = make_brain(1, compression=1.0)
    page = TrainUI(brain, host="127.0.0.1", port=0).start()
    try:
        base = f"http://127.0.0.1:{page.port}"
        html = urllib.request.urlopen(base + "/", timeout=2).read().decode()
        assert "報酬" in html
        assert 'id="reward"' in html
        assert "罰" in html
        assert "R_S" in html and "R_L" in html
        assert 'id="looming"' in html
        assert "/reward" in html and "/looming" in html
        urllib.request.urlopen(urllib.request.Request(base + "/reward", method="POST"), timeout=2)
        assert brain.reward_pending
        assert brain.shock_pending is False
        brain.mb.eligibility[:] = 1.0
        view = pn_code([0.5], [CS_PLUS_HUE])
        brain.step(view, view, 0.02, bias=0.0)
        brain.step(view, view, 0.02, bias=0.0)
        state = json.loads(urllib.request.urlopen(base + "/state", timeout=2).read())
        assert state["rewards"] == 1
        assert state["shocks"] == 0
        assert state["R_S"] > 0.2
        assert state["R_L"] >= 0.0
        assert state["approach"][0] > 0.1 and state["approach"][1] > 0.1
        assert "avoid" in state and "S" in state and "ARM" in state and "LTM" in state
        loom = state["looming"]
        assert loom["enabled"] is True
        assert loom["count"] == 0
        assert loom["active"] is False
        assert loom["color"] == ""
        off = _post_json(base + "/looming", {"enabled": False})
        assert off["ok"] is True
        assert off["looming"]["enabled"] is False
        state = json.loads(urllib.request.urlopen(base + "/state", timeout=2).read())
        assert state["looming"]["enabled"] is False
        toggled = _post_json(base + "/looming", {})
        assert toggled["looming"]["enabled"] is True
    finally:
        page.close()


def test_dry_loop_logs_a_reward(capsys):
    brain = make_brain(0, compression=1.0)
    brain.mb.eligibility[:] = 1.0
    brain.request_reward()
    eyes = Eyes()
    eyes.frame = _solid(PAPER_RED)
    motors = ListMotors()
    run(brain=brain, eyes=eyes, motors=motors, port=0, duration=0.2, dry=True, looming=False)
    text = capsys.readouterr().out
    assert brain.n_rewards == 1
    assert "rewarded yes" in text
    assert "reward 1" in text
    assert "loom -" in text


def test_looming_retreat_shocks_when_enabled_and_stays_quiet_when_off():
    retreat = wheel_pulses(-config.LOOMING_RETREAT_MPS, -config.LOOMING_RETREAT_MPS)
    assert retreat[0] == retreat[1] < 0

    brain = make_brain(0, compression=DEFAULT_COMPRESSION)
    eyes = ScriptEyes()
    motors = ListMotors()
    page = TrainUI(brain, host="127.0.0.1", port=0)
    try:
        run(
            brain=brain,
            eyes=eyes,
            motors=motors,
            page=page,
            duration=0.85,
            dry=True,
            clock=_Clock(),
            on_tick=_follow(eyes, _one_blue_jump),
            looming=True,
        )
    finally:
        page.close()
    moving = [command for command in motors.commands if command != (0, 0)]
    assert moving
    assert all(command == retreat for command in moving)
    assert brain.n_shocks == 1
    assert page.looming.count == 1
    assert page.looming.color == "blue"
    assert float(brain.mb.S.sum()) > 0.0

    quiet = make_brain(0, compression=DEFAULT_COMPRESSION)
    eyes = ScriptEyes()
    motors = ListMotors()
    page = TrainUI(quiet, host="127.0.0.1", port=0)
    try:
        run(
            brain=quiet,
            eyes=eyes,
            motors=motors,
            page=page,
            duration=0.85,
            dry=True,
            clock=_Clock(),
            on_tick=_follow(eyes, _one_blue_jump),
            looming=False,
        )
    finally:
        page.close()
    assert quiet.n_shocks == 0
    assert page.looming.count == 0
    assert page.looming.color == ""
    assert all(command == (0, 0) for command in motors.commands)


def test_looming_blue_teaches_avoidance_and_reward_teaches_red_approach():
    """Repeated looms punish blue. A later slow blue is still avoided.

    A slow red is not a loom. The reward button then makes that red an
    approach, and R_L consolidates in the single-trial window.
    """
    brain = make_brain(0, compression=DEFAULT_COMPRESSION)
    eyes = ScriptEyes()
    motors = ListMotors()
    page = TrainUI(brain, host="127.0.0.1", port=0)
    base = f"http://127.0.0.1:{page.port}"
    seen = {}

    def on_tick(elapsed):
        eyes.red, eyes.blue = _teach_levels(elapsed)
        if 8.15 <= elapsed < 8.22 and "blue_avoid" not in seen and motors.commands:
            status = brain.status()
            seen["blue_avoid"] = max(status["avoid"])
            seen["blue_approach"] = max(status["approach"])
            seen["blue_wheel"] = motors.commands[-1]
            seen["reflex"] = page.looming.commanding()
            seen["shocks"] = brain.n_shocks
            seen["looms"] = page.looming.count
        if elapsed >= 9.6 and "rewarded" not in seen:
            urllib.request.urlopen(
                urllib.request.Request(base + "/reward", method="POST"), timeout=2
            )
            seen["rewarded"] = True
        if 10.4 <= elapsed < 10.48 and "red_wheel" not in seen and motors.commands:
            status = brain.status()
            seen["red_approach"] = max(status["approach"])
            seen["red_avoid"] = max(status["avoid"])
            seen["red_wheel"] = motors.commands[-1]
            seen["red_reflex"] = page.looming.commanding()

    try:
        run(
            brain=brain,
            eyes=eyes,
            motors=motors,
            page=page,
            duration=12.6,
            dry=True,
            clock=_Clock(),
            on_tick=on_tick,
            looming=True,
        )
    finally:
        page.close()

    assert seen["looms"] >= 4
    assert seen["shocks"] == seen["looms"]
    assert seen["reflex"] is False
    assert seen["blue_avoid"] > 0.15
    assert seen["blue_approach"] < seen["blue_avoid"]
    assert seen["blue_wheel"][0] < 0 and seen["blue_wheel"][1] < 0
    assert brain.n_rewards == 1
    assert seen["red_reflex"] is False
    assert seen["red_approach"] > 0.1
    assert seen["red_avoid"] < seen["red_approach"]
    assert seen["red_wheel"][0] > 0 and seen["red_wheel"][1] > 0
    # The red ramp was slow, so the last loom is still the blue one.
    assert page.looming.color == "blue"
    assert page.looming.count == seen["looms"]
    status = brain.status()
    assert status["rewards"] == 1
    assert status["R_S"] > 0.01
    assert status["R_L"] > 0.02
    assert status["shocks"] == seen["shocks"]


def _post_json(url, payload):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        response = urllib.request.urlopen(request, timeout=2)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        return json.loads(response.read().decode())
