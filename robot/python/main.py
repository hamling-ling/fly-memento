"""UNO Q Linux side. Camera to the shared brain, brain to the motor bridge.

The phone page is served here too. A shock or a reward pressed there is
applied on the next 20 ms step, and only onto Kenyon cells that were
recently active, so the button has to be pressed while the colour is in
view. A colour that expands quickly is the same shock, plus a short
straight retreat, unless the page has turned looming off.

Run from a checkout, with ``brain/`` next to ``robot/``:

    python3 robot/python/main.py

On the board, ``scripts/deploy_fly-memento.sh`` copies this app to
``~/ArduinoApps/fly-memento`` and puts ``brain`` in ``python/brain``.
The sketch drives the wheels; this process does not. State lines go to
stdout about once a second, and faster while the robot is moving.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import bootstrap

bootstrap.install()

import numpy as np

import config
from brain import make_brain
from brain.wheels import drive_name, update_avoid_spin, wheel_speeds
from colors import FRACTION_FLOOR, Eyes
from config import (
    BRAIN_BACKEND,
    COLOR_GAIN,
    COMPRESSION,
    COUNT_S,
    REST_COMPRESSION,
    TRAIN_COMPRESSION,
    DETAIL_S,
    EXPLORE_BIAS,
    LOG_S,
    MAX_CATCHUP_S,
    MIRROR,
    OMEGA_SAFE,
    PORT,
    REAR_TRACK_M,
    SPEED_SCALE,
    STEER_GAIN,
    TICK_S,
    WHEEL_STOP_MPS,
)
from motors import open_motors
from pulse import command_speeds, wheel_pulses
from schedule import Next
from trace import trace_line, trace_mark
from train_ui import TrainUI

_DARK = np.zeros(9, np.float32)


def _mbon_triple(brain, pn) -> tuple[float, float, float]:
    """Compartment readout for one eye, before this step writes memory."""
    return brain.mbon_readout(pn)


def _open_brain():
    if BRAIN_BACKEND in {"nextgen", "next", "membrane"}:
        return make_brain(
            0,
            backend="nextgen",
            train_compression=TRAIN_COMPRESSION,
            rest_compression=REST_COMPRESSION,
        )
    return make_brain(0, backend="v1", compression=COMPRESSION)


def wheel_command(pn_left, pn_right, step, stored_spin):
    """Metres per second for the sketch, and the drive name.

    ``step.wheel_left`` and ``step.wheel_right`` already include the held
    symmetric-avoidance spin. Unless ``config.AVOID_SPIN`` is set, the
    robot recomputes the pair with that yaw at 0, so a centred punished
    colour reverses straight. The name uses the same spin the wheels
    used. Retreat then stays ``avoid``, and the held turn is not labelled
    as approach.
    """
    approach_left = float(getattr(step, "approach_left", 0.0))
    approach_right = float(getattr(step, "approach_right", 0.0))
    if config.AVOID_SPIN:
        brain_left = float(step.wheel_left)
        brain_right = float(step.wheel_right)
        # ``stored_spin`` is what this step remembered. Asking again does
        # not write the brain. It returns the yaw this step actually added,
        # which is 0 when the eyes disagree enough to leave the turn to
        # the differential.
        _stored, spin = update_avoid_spin(stored_spin, step.avoid_left, step.avoid_right)
    else:
        brain_left, brain_right = wheel_speeds(
            pn_left,
            pn_right,
            step.avoid_left,
            step.avoid_right,
            bias=EXPLORE_BIAS,
            spin=0.0,
            approach_left=approach_left,
            approach_right=approach_right,
        )
        spin = 0.0
    if brain_left == 0.0 and brain_right == 0.0:
        source = "none"
    else:
        source = drive_name(
            pn_left,
            pn_right,
            step.avoid_left,
            step.avoid_right,
            EXPLORE_BIAS,
            spin,
            approach_left=approach_left,
            approach_right=approach_right,
        )
    # Robot only. The brain pair stays inside VMAX. Scale it, shrink
    # an approach's wheel difference, then cap yaw on the measured
    # rear track. The log and the sketch both see this pair.
    v_left, v_right = command_speeds(
        brain_left,
        brain_right,
        source,
        SPEED_SCALE,
        STEER_GAIN,
        OMEGA_SAFE,
        REAR_TRACK_M,
        WHEEL_STOP_MPS,
    )
    if v_left == 0.0 and v_right == 0.0:
        source = "none"
    return v_left, v_right, source


def _busy(step, pulses, fractions, punished, mode) -> bool:
    seen = max(
        float(fractions.get("red_l", 0.0)),
        float(fractions.get("red_r", 0.0)),
        float(fractions.get("blue_l", 0.0)),
        float(fractions.get("blue_r", 0.0)),
    )
    return bool(
        punished
        or mode != "wait"
        or pulses != (0, 0)
        or seen >= 0.05
        or max(
            step.avoid_left,
            step.avoid_right,
            getattr(step, "approach_left", 0.0),
            getattr(step, "approach_right", 0.0),
        )
        >= 0.05
    )


def run(
    brain=None,
    eyes=None,
    motors=None,
    port=PORT,
    duration=None,
    dry=False,
    clock=None,
    on_tick=None,
    page=None,
    looming=None,
):
    """Step until ``duration`` seconds have passed, or until interrupted.

    ``clock`` and ``on_tick`` are for tests. ``on_tick(elapsed)`` runs at the
    start of each pass, before the camera read and the brain step. ``page``
    is an already built TrainUI on this same brain; the loop starts it if
    its thread is not running, and does not close a page the caller passed in.
    ``looming`` forces the page reflex on or off. ``None`` keeps the value
    the page was built with (the ``FLY_MEMENTO_LOOMING_ENABLED`` default).
    """
    clock = time if clock is None else clock
    brain = _open_brain() if brain is None else brain
    eyes = Eyes(mirror=MIRROR, gain=COLOR_GAIN) if eyes is None else eyes
    if motors is None:
        motors = open_motors(dry=dry or _dry_requested())
    own_page = page is None
    if page is None:
        lock = threading.Lock()
        page = TrainUI(brain, lock=lock, host="0.0.0.0", port=port).start()
    else:
        lock = page.lock
        if not page._thread.is_alive():
            page.start()
    if looming is not None:
        page.looming.set_enabled(bool(looming))
    next_count = 0.0
    next_tick = clock.monotonic()
    pn_left = _DARK
    pn_right = _DARK
    fractions = dict(eyes.fractions)
    started = next_tick
    next_log = Next(LOG_S, start=started)
    next_detail = Next(DETAIL_S, start=started)
    last_mark = None
    try:
        while True:
            now = clock.monotonic()
            if duration is not None and now - started >= duration:
                break
            if on_tick is not None:
                on_tick(now - started)
            if now < next_tick:
                clock.sleep(min(0.002, next_tick - now))
                continue
            if now >= next_count:
                pn_left, pn_right, fractions = eyes.read()
                with lock:
                    page.seeing = fractions
                    # One sample of the fill. A loom asks for a shock now,
                    # so this same pass can deliver it onto the cells that
                    # were already eligible.
                    if page.looming.update(now, fractions):
                        brain.request_shock()
                next_count = now + COUNT_S
            late = now - next_tick
            steps = min(int(MAX_CATCHUP_S / TICK_S), max(1, int(round(late / TICK_S)) if late > TICK_S else 1))
            next_tick += steps * TICK_S
            if next_tick < now:
                next_tick = now + TICK_S
            red_seen = max(float(fractions.get("red_l", 0.0)), float(fractions.get("red_r", 0.0))) >= FRACTION_FLOOR
            blue_seen = max(float(fractions.get("blue_l", 0.0)), float(fractions.get("blue_r", 0.0))) >= FRACTION_FLOOR
            loom_speed = None
            loom_name = "-"
            with lock:
                page.looming.touch(now)
                step = None
                punished = False
                rewarded = False
                # Sample MBON before the step. sense() reads it before punish
                # writes S, and that is the avoid the wheels are about to use.
                mbon_left = (1.0, 1.0, 1.0)
                mbon_right = (1.0, 1.0, 1.0)
                for _ in range(steps):
                    # The protocol may open or close the round before this step.
                    # Shocks fire only while the selected punished color is in view.
                    page.protocol.tick(TICK_S, red_seen, blue_seen)
                    mbon_left = _mbon_triple(brain, pn_left)
                    mbon_right = _mbon_triple(brain, pn_right)
                    step = brain.step(
                        pn_left, pn_right, TICK_S, in_train=brain.in_cycle, bias=EXPLORE_BIAS
                    )
                    punished = punished or bool(step.shocked)
                    rewarded = rewarded or bool(step.rewarded)
                status = None if step is None else brain.status()
                # The flinch replaces the learned pair for a short pulse.
                # Both wheels get the same backward speed.
                if page.looming.commanding():
                    loom_speed = page.looming.retreat_velocity()
                    loom_name = page.looming.color or "-"
            if step is None or status is None:
                continue
            v_left, v_right, source = wheel_command(
                pn_left, pn_right, step, brain.avoid_spin
            )
            if loom_speed is not None:
                v_left = loom_speed
                v_right = loom_speed
                source = "loom"
            pulses = wheel_pulses(v_left, v_right)
            motors.send(*pulses)
            heartbeat = next_log.tick(now)
            detail = next_detail.tick(now)
            mark = trace_mark(
                (step.avoid_left, step.avoid_right),
                pulses,
                punished,
                status["cycle"],
                status["mode"],
                status["ARM"],
                status["LTM"],
                rewarded,
                loom_name,
            )
            due = heartbeat or punished or rewarded or mark != last_mark
            busy = _busy(step, pulses, fractions, punished, status["mode"])
            if due or (detail and busy):
                last_mark = mark
                line = trace_line(
                    (float(fractions["red_l"]), float(fractions["red_r"])),
                    (float(fractions["blue_l"]), float(fractions["blue_r"])),
                    (step.avoid_left, step.avoid_right),
                    mbon_left,
                    mbon_right,
                    status["S"],
                    status["ARM"],
                    status["LTM"],
                    status["phi"],
                    int(status["shocks"]),
                    punished,
                    (v_right, v_left),
                    pulses,
                    status["cycle"],
                    status["mode"],
                    source,
                    rewards=int(status["rewards"]),
                    rewarded=rewarded,
                    loom=loom_name,
                )
                if heartbeat:
                    line += f"  n {steps}"
                print(line, flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        motors.send(0, 0)
        motors.close()
        eyes.close()
        if own_page:
            page.close()
    return brain


def _dry_requested() -> bool:
    return os.environ.get("FLY_MEMENTO_DRY") == "1" or "--dry" in sys.argv


def _under_app_lab() -> bool:
    if os.environ.get("FLY_MEMENTO_STANDALONE") == "1":
        return False
    try:
        import arduino.app_utils  # noqa: F401
    except ImportError:
        return False
    return "--dry" not in sys.argv and os.environ.get("FLY_MEMENTO_DRY") != "1"


def main():
    if _under_app_lab():
        from arduino.app_utils import App

        App.run(user_loop=run)
        return
    run(dry=_dry_requested())


if __name__ == "__main__":
    main()
