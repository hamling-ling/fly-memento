"""Robot-facing Brain interface around NextBrain.

The adapter converts the robot's per-eye PN codes into quantized
``(hue, brightness)``, reads left and right valence, and advances
NextBrain with sensory input, punishment, reward, and elapsed time.
Trial boundaries stay on this object for the phone page. They are
never passed into NextBrain.
"""

from __future__ import annotations

import copy
import os

import numpy as np

from brain.brain import Step
from brain.constants import CS_MINUS_HUE, CS_PLUS_HUE, HUES, robot_seconds
from brain.nextgen import constants as C
from brain.nextgen.brain import NextBrain
from brain.nextgen.electrical import mbon_from_rates
from brain.snapshot import APP_NAME, SnapshotError
from brain.wheels import update_avoid_spin, wheel_speeds

BACKEND = "nextgen"
SNAPSHOT_VERSION = 3
HUE_BIN_DEG = 15.0
BRIGHTNESS_BIN = 0.10
BRIGHTNESS_FLOOR = 0.05

# Next-generation protocol lengths, in biological minutes. The robot
# converts them with the live compression knobs.
PROTOCOL = dict(
    red=C.CS_MIN,
    blue=C.CS_MIN,
    punish_every=C.SHOCK_INTERVAL_MIN,
    in_view=4.0 / 60.0,
    rest_spaced=C.ITI_SPACED_MIN,
    rest_massed=C.ITI_MASSED_MIN,
    rest_single=0.0,
    test=2.0,
    next_day=24.0 * 60.0,
)

# 1 biological minute in 5 real seconds, so a 12-shock card is holdable.
DEFAULT_TRAIN_COMPRESSION = 0.2
# Same rest pace as the first model: 15 biological minutes in 3 real minutes.
DEFAULT_REST_COMPRESSION = 5.0

_MOL_VECTORS = ("e", "w", "X", "R", "M", "P")
_MOL_MATRICES = ("q", "S", "T", "A", "L")
_MOL_SCALARS = ("z", "r_bar", "sigma")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return float(default)
    return float(raw)


def train_compression_default() -> float:
    return _env_float("FLY_MEMENTO_TRAIN_COMPRESSION", DEFAULT_TRAIN_COMPRESSION)


def rest_compression_default() -> float:
    return _env_float("FLY_MEMENTO_REST_COMPRESSION", DEFAULT_REST_COMPRESSION)


def pn_to_view(pn) -> tuple[float | None, float]:
    """Decode one eye's 9-PN code into ``(hue, brightness)``.

    ``pn[:8]`` are hue bins and ``pn[8]`` is total brightness, matching
    ``brain.coding.pn_code``. Darkness, or a fill under the robot floor,
    returns ``(None, 0.0)``.
    """
    coded = np.asarray(pn, dtype=np.float64).reshape(-1)
    if coded.size < 9:
        return None, 0.0
    brightness = float(coded[8])
    if brightness < BRIGHTNESS_FLOOR:
        return None, 0.0
    weights = np.maximum(coded[:8], 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return None, 0.0
    angles = np.deg2rad(HUES)
    hue = float(np.rad2deg(np.arctan2(np.dot(weights, np.sin(angles)), np.dot(weights, np.cos(angles)))))
    hue = (hue + 360.0) % 360.0
    return hue, min(1.0, brightness)


def quantize_view(hue: float | None, brightness: float) -> tuple[float | None, float]:
    """Snap hue and brightness onto coarse bins so the KC cache hits."""
    if hue is None or brightness < BRIGHTNESS_FLOOR:
        return None, 0.0
    hue_q = (round(float(hue) / HUE_BIN_DEG) * HUE_BIN_DEG) % 360.0
    bright_q = round(float(brightness) / BRIGHTNESS_BIN) * BRIGHTNESS_BIN
    bright_q = min(1.0, max(BRIGHTNESS_BIN, bright_q))
    return float(hue_q), float(bright_q)


def _floats(array) -> list:
    return np.asarray(array, dtype=np.float64).tolist()


class NextBrainAdapter:
    """``Brain`` methods the UNO Q loop, page, protocol, and memory store call."""

    backend = BACKEND

    def __init__(
        self,
        seed: int = 0,
        compression: float | None = None,
        train_compression: float | None = None,
        rest_compression: float | None = None,
        n_kc: int | None = C.N_KC_PROTOTYPE,
        **kwargs,
    ):
        del kwargs
        self.seed = int(seed)
        train = train_compression_default() if train_compression is None else float(train_compression)
        rest = rest_compression_default() if rest_compression is None else float(rest_compression)
        if compression is not None and train_compression is None and rest_compression is None:
            # A single compression argument locks both clocks, which is what
            # unit tests that pass compression=1.0 expect.
            train = float(compression)
            rest = float(compression)
        if not train > 0.0 or not rest > 0.0:
            raise ValueError("compression must be positive")
        self.train_compression = train
        self.rest_compression = rest
        self.protocol_compression = train
        self.protocol_rest_compression = rest
        self.protocol_spec = dict(PROTOCOL)
        self._clock = "rest"
        self._protocol_clock = False
        self.compression = rest
        self.core = NextBrain(seed=self.seed, n_kc=n_kc, compression=rest)
        self.t = 0.0
        self.shock_pending = False
        self.reward_pending = False
        self.last_shock = -1.0e9
        self.last_reward = -1.0e9
        self.n_shocks = 0
        self.n_rewards = 0
        self.shock_elig = -1.0
        self.reward_elig = -1.0
        self.in_cycle = False
        self.cycle_start = 0.0
        self.cycle_ends: list[float] = []
        self.eps_on = True
        self._eps_value = 0.1
        self.avoid_spin = 0.0
        self.last: Step | None = None
        self._seen = None
        self._naive_cache: dict[tuple, dict] = {}
        self._warm_cache()
        self._naive = self.snapshot()

    def _warm_cache(self) -> None:
        for hue in (None, CS_PLUS_HUE, CS_MINUS_HUE, 0.0, 240.0):
            brightness = 0.0 if hue is None else 0.5
            view = quantize_view(hue, brightness)
            self.core.sense(view[0], view[1] if view[0] is not None else 0.0)
            self._naive_readout(view[0], view[1])
        self.core.sense(None, 0.0)

    @property
    def bio_min(self) -> float:
        return float(self.core.t_bio)

    @property
    def dan(self):
        return self.core.dan

    @property
    def refractory_s(self) -> float:
        """Shock refractory in robot seconds at the live compression."""
        comp = self.compression if self.compression > 0.0 else 1.0
        return float(C.REFRACTORY_MIN) / comp

    def use_train_clock(self) -> None:
        self._clock = "train"
        self._protocol_clock = True
        self.compression = self.train_compression

    def use_rest_clock(self) -> None:
        self._clock = "rest"
        self._protocol_clock = True
        self.compression = self.rest_compression

    def release_clock(self) -> None:
        """Leave protocol pacing. Interactive steps infer the clock from the view."""
        self._protocol_clock = False

    def _choose_clock(self, seeing: bool) -> None:
        if self._protocol_clock:
            self.compression = (
                self.train_compression if self._clock == "train" else self.rest_compression
            )
            return
        if seeing or self.in_cycle:
            self._clock = "train"
            self.compression = self.train_compression
        else:
            self._clock = "rest"
            self.compression = self.rest_compression

    def request_shock(self) -> None:
        self.shock_pending = True

    def request_reward(self) -> None:
        self.reward_pending = True

    def punish(self) -> bool:
        if self.t - self.last_shock < self.refractory_s:
            self.shock_pending = False
            return False
        delivered = self.core.punish()
        self.shock_pending = False
        if not delivered:
            return False
        self.last_shock = self.t
        self.n_shocks = int(self.core.n_shocks)
        self.shock_elig = float(np.max(self.core.mol.e)) if self.core.mol.e.size else 0.0
        return True

    def reward(self) -> bool:
        if self.t - self.last_reward < self.refractory_s:
            self.reward_pending = False
            return False
        delivered = self.core.reward()
        self.reward_pending = False
        if not delivered:
            return False
        self.last_reward = self.t
        self.n_rewards = int(self.core.n_rewards)
        self.reward_elig = float(np.max(self.core.mol.e)) if self.core.mol.e.size else 0.0
        return True

    def set_eps(self, on: bool) -> None:
        self.eps_on = bool(on)
        self.core.dan.eps = self._eps_value if self.eps_on else 0.0

    def set_oscillator(self, on: bool) -> None:
        self.core.dan.osc = bool(on)

    def begin_cycle(self) -> None:
        """UI/protocol marker only. NextBrain is not told a trial started."""
        self.in_cycle = True
        self.cycle_start = self.bio_min
        if not self._protocol_clock:
            self._clock = "train"
            self.compression = self.train_compression

    def end_cycle(self) -> None:
        """UI/protocol marker only. NextBrain is not told a trial ended."""
        if not self.in_cycle:
            return
        self.cycle_ends.append(self.bio_min)
        self.in_cycle = False
        if not self._protocol_clock:
            self._clock = "rest"
            self.compression = self.rest_compression

    def toggle_cycle(self) -> str:
        if self.in_cycle:
            self.end_cycle()
            return "rest"
        self.begin_cycle()
        return "cycle"

    def mbon_readout(self, pn) -> tuple[float, float, float]:
        hue, brightness = quantize_view(*pn_to_view(pn))
        if hue is None:
            return (0.0, 0.0, 0.0)
        got = self.core.readout(hue, brightness)
        return (float(got["avoid_u"]), float(got["approach_u"]), float(got["valence"]))

    def _naive_readout(self, hue: float | None, brightness: float) -> dict:
        key = (None if hue is None else round(float(hue), 3), round(float(brightness), 4))
        cached = self._naive_cache.get(key)
        if cached is not None:
            return cached
        previous = (self.core.hue, self.core.brightness)
        self.core.sense(hue, brightness if hue is not None else 0.0)
        depression = np.zeros_like(self.core.mol.depression())
        u = mbon_from_rates(self.core.net, self.core.kc_rate, depression)
        role = self.core.net["mbon_role"]
        approach_u = float(u[role == "approach"].mean()) if np.any(role == "approach") else 0.0
        avoid_u = float(u[role == "avoid"].mean()) if np.any(role == "avoid") else 0.0
        cached = {"approach_u": approach_u, "avoid_u": avoid_u, "valence": approach_u - avoid_u}
        self._naive_cache[key] = cached
        self.core.sense(previous[0], previous[1] if previous[0] is not None else 0.0)
        return cached

    def _eye_valence(self, pn) -> tuple[float, float, dict, tuple[float | None, float]]:
        hue, brightness = quantize_view(*pn_to_view(pn))
        if hue is None:
            empty = {
                "valence": 0.0,
                "approach_u": 0.0,
                "avoid_u": 0.0,
                "frac_active": 0.0,
                "S": 0.0,
                "ARM": 0.0,
                "LTM": 0.0,
                "S_pam": 0.0,
                "ARM_pam": 0.0,
                "LTM_pam": 0.0,
                "tag": 0.0,
                "protein": 0.0,
                "mrna": 0.0,
                "creb": 0.0,
                "z": float(self.core.mol.z),
                "phi": float(self.core.phi_mean()),
            }
            return 0.0, 0.0, empty, (None, 0.0)
        got = self.core.readout(hue, brightness)
        naive = self._naive_readout(hue, brightness)
        avoid = 0.0
        approach = 0.0
        if naive["approach_u"] > 1e-9:
            avoid = (naive["approach_u"] - got["approach_u"]) / naive["approach_u"]
        if naive["avoid_u"] > 1e-9:
            approach = (naive["avoid_u"] - got["avoid_u"]) / naive["avoid_u"]
        return (
            float(min(1.0, max(0.0, avoid))),
            float(min(1.0, max(0.0, approach))),
            got,
            (hue, brightness),
        )

    def sense(self, pn_left, pn_right, bias=None):
        avoid_left, approach_left, left_read, left_view = self._eye_valence(pn_left)
        avoid_right, approach_right, right_read, right_view = self._eye_valence(pn_right)
        stored, applied = update_avoid_spin(self.avoid_spin, avoid_left, avoid_right)
        self.avoid_spin = stored
        left, right = wheel_speeds(
            pn_left,
            pn_right,
            avoid_left,
            avoid_right,
            bias=bias,
            spin=applied,
            approach_left=approach_left,
            approach_right=approach_right,
        )
        self._seen = (
            pn_left,
            pn_right,
            avoid_left,
            avoid_right,
            approach_left,
            approach_right,
            left_read,
            right_read,
            left_view,
            right_view,
            left,
            right,
        )
        return avoid_left, avoid_right, left, right

    def _drive_view(self, left_view, right_view) -> tuple[float | None, float]:
        left_hue, left_b = left_view
        right_hue, right_b = right_view
        if left_hue is None and right_hue is None:
            return None, 0.0
        if left_hue is None:
            return right_view
        if right_hue is None:
            return left_view
        if left_b >= right_b:
            return left_view
        return right_view

    def integrate(self, dt, in_train=False) -> Step:
        del in_train  # NextBrain never receives a trial label.
        (
            pn_left,
            pn_right,
            avoid_left,
            avoid_right,
            approach_left,
            approach_right,
            left_read,
            right_read,
            left_view,
            right_view,
            left,
            right,
        ) = self._seen
        del pn_left, pn_right, left_read, right_read
        hue, brightness = self._drive_view(left_view, right_view)
        seeing = hue is not None
        self._choose_clock(seeing)
        self.core.sense(hue, brightness if seeing else 0.0)
        shocked = self.punish() if self.shock_pending else False
        rewarded = self.reward() if self.reward_pending else False
        bio = float(dt) * float(self.compression)
        if bio > 0.0:
            self.core.advance(bio)
        self.t += float(dt)
        self.n_shocks = int(self.core.n_shocks)
        self.n_rewards = int(self.core.n_rewards)
        forgetting = np.zeros(3, np.float32)
        self.last = Step(
            avoid_left,
            avoid_right,
            left,
            right,
            shocked,
            forgetting,
            float(self.core.mol.z),
            approach_left,
            approach_right,
            rewarded,
        )
        return self.last

    def step(self, pn_left, pn_right, dt, in_train=False, bias=None) -> Step:
        self.sense(pn_left, pn_right, bias=bias)
        return self.integrate(dt, in_train=in_train)

    def idle(self, seconds, dt=0.02, sub=20) -> None:
        del sub
        dark = np.zeros(9, np.float32)
        steps = int(round(float(seconds) / float(dt))) if dt > 0.0 else 0
        for _ in range(max(0, steps)):
            self.step(dark, dark, dt, bias=0.0)

    def traces(self) -> dict[str, float]:
        hue = self.core.hue
        brightness = self.core.brightness if hue is not None else 0.5
        got = self.core.readout(hue, brightness if hue is not None else 0.0)
        return {
            "S": float(got["S"]),
            "ARM": float(got["ARM"]),
            "LTM": float(got["LTM"]),
            "R_S": float(got["S_pam"]),
            "R_L": float(got["LTM_pam"]),
            "phi": float(got["phi"]),
            "bio_min": float(self.bio_min),
            "shocks": int(self.n_shocks),
            "rewards": int(self.n_rewards),
            "tag": float(got["tag"]),
            "creb": float(got["creb"]),
            "mrna": float(got["mrna"]),
            "protein": float(got["protein"]),
            "LTM_pam": float(got["LTM_pam"]),
            "frac_active": float(got["frac_active"]),
        }

    def timings(self) -> dict:
        train = self.train_compression if self.train_compression > 0.0 else 1.0
        rest = self.rest_compression if self.rest_compression > 0.0 else 1.0
        spec = self.protocol_spec
        return {
            "compression": self.compression,
            "train_compression": train,
            "rest_compression": rest,
            "red_s": robot_seconds(spec["red"], train),
            "blue_s": robot_seconds(spec["blue"], train),
            "punish_every_s": robot_seconds(spec["punish_every"], train),
            "in_view_s": robot_seconds(spec["in_view"], train),
            "rest_spaced_s": robot_seconds(spec["rest_spaced"], rest),
            "rest_massed_s": robot_seconds(spec["rest_massed"], rest),
            "test_s": robot_seconds(spec["test"], train),
            "day_s": robot_seconds(spec["next_day"], rest),
            "gate_s": robot_seconds(spec["rest_spaced"], rest),
            "win_s": robot_seconds(spec["test"], train),
            "refractory_s": float(C.REFRACTORY_MIN) / train,
        }

    def status(self) -> dict:
        traces = self.traces()
        last = self.last
        if last is None:
            mode = "wait"
            avoid = (0.0, 0.0)
            approach = (0.0, 0.0)
            wheels = (0.0, 0.0)
            rewarded = False
        else:
            avoid = (last.avoid_left, last.avoid_right)
            approach = (last.approach_left, last.approach_right)
            wheels = (last.wheel_left, last.wheel_right)
            rewarded = bool(last.rewarded)
            if max(avoid) > 0.15:
                mode = "avoid"
            elif max(approach) > 0.05:
                mode = "approach"
            else:
                mode = "wait"
        schedule = self._schedule()
        return {
            "mode": mode,
            "cycle": "cycle" if self.in_cycle else "rest",
            "bio_min": traces["bio_min"],
            "compression": self.compression,
            "eps": bool(self.eps_on),
            "osc": bool(self.core.dan.osc),
            "shocks": traces["shocks"],
            "S": traces["S"],
            "ARM": traces["ARM"],
            "LTM": traces["LTM"],
            "R_S": traces["R_S"],
            "R_L": traces["R_L"],
            "rewards": traces["rewards"],
            "phi": traces["phi"],
            "ltm_window": False,
            "rounds": schedule["rounds"],
            "rest_s": schedule["rest_s"],
            "gate_s": schedule["gate_s"],
            "win_s": schedule["win_s"],
            "win_left_s": 0.0,
            "gap_ready": schedule["gap_ready"],
            "timings": self.timings(),
            "mp1": float(self.core.dan.D[0]),
            "mv1": float(self.core.dan.D[1]),
            "shock_elig": float(self.shock_elig),
            "reward_elig": float(self.reward_elig),
            "rewarded": rewarded,
            "note": self.operator_note(schedule),
            "avoid": avoid,
            "approach": approach,
            "wheels": wheels,
            "robot_s": self.t,
            "backend": BACKEND,
            "tag": traces["tag"],
            "creb": traces["creb"],
            "mrna": traces["mrna"],
            "protein": traces["protein"],
            "LTM_pam": traces["LTM_pam"],
            "frac_active": traces["frac_active"],
            "train_compression": self.train_compression,
            "rest_compression": self.rest_compression,
            "pam": float(self.core.pam),
            "mbon_a1": float(self.core.mbon_a1),
            "pam_adapt": float(self.core.pam_adapt),
        }

    def _schedule(self) -> dict:
        rest = self.rest_compression if self.rest_compression > 0.0 else 1.0
        rounds = len(self.cycle_ends)
        if rounds and not self.in_cycle:
            rest_bio = self.bio_min - self.cycle_ends[-1]
        else:
            rest_bio = 0.0
        gate_bio = float(self.protocol_spec["rest_spaced"])
        return {
            "rounds": rounds,
            "rest_s": rest_bio / rest,
            "gate_s": gate_bio / rest,
            "win_s": robot_seconds(self.protocol_spec["test"], self.train_compression),
            "gap_ready": rest_bio >= gate_bio,
        }

    def operator_note(self, schedule=None) -> str:
        schedule = self._schedule() if schedule is None else schedule
        if self.in_cycle:
            return (
                "訓練の周。色を見せて罰か報酬を押す。"
                "タグと CREB は間隔のあいだに重なると長期成分が増える。"
            )
        if schedule["rounds"] == 0:
            return "休息中でも罰と報酬は効く。分散の休息はタグが残っているあいだに供給が届く長さにする。"
        if schedule["gap_ready"]:
            return (
                f"休息{schedule['rest_s']:.0f}秒、完了{schedule['rounds']}周。"
                "間隔は足りている。次の提示でタグと供給が重なりやすい。"
            )
        left = max(0.0, schedule["gate_s"] - schedule["rest_s"])
        return (
            f"休息{schedule['rest_s']:.0f}秒、完了{schedule['rounds']}周。"
            f"推奨の間隔まであと{left:.0f}秒。"
        )

    def snapshot(self) -> dict:
        mol = self.core.mol
        dan = self.core.dan
        payload = {
            "app": APP_NAME,
            "version": SNAPSHOT_VERSION,
            "backend": BACKEND,
            "seed": int(self.seed),
            "n_kc": int(self.core.net["n_kc"]),
            "n_comp": int(self.core.net["n_comp"]),
            "compression": float(self.compression),
            "train_compression": float(self.train_compression),
            "rest_compression": float(self.rest_compression),
            "clock": self._clock,
            "t": float(self.t),
            "bio_min": float(self.bio_min),
            "t_bio": float(self.core.t_bio),
            "us_ext": float(self.core.us_ext),
            "pam": float(self.core.pam),
            "mbon_a1": float(self.core.mbon_a1),
            "pam_adapt": float(self.core.pam_adapt),
            "loop_feedback": bool(self.core.loop_feedback),
            "loop_adapt_min": float(self.core.loop_adapt_min),
            "shock_pending": bool(self.shock_pending),
            "reward_pending": bool(self.reward_pending),
            "last_shock": float(self.last_shock),
            "last_reward": float(self.last_reward),
            "core_last_shock": float(self.core.last_shock),
            "core_last_reward": float(self.core.last_reward),
            "n_shocks": int(self.n_shocks),
            "n_rewards": int(self.n_rewards),
            "shock_elig": float(self.shock_elig),
            "reward_elig": float(self.reward_elig),
            "in_cycle": bool(self.in_cycle),
            "cycle_start": float(self.cycle_start),
            "cycle_ends": [float(value) for value in self.cycle_ends],
            "eps_on": bool(self.eps_on),
            "eps_value": float(self._eps_value),
            "avoid_spin": float(self.avoid_spin),
            "hue": None if self.core.hue is None else float(self.core.hue),
            "brightness": float(self.core.brightness),
            "D": _floats(dan.D),
            "a": _floats(dan.a),
            "off": float(dan.off),
            "eps": float(dan.eps),
            "osc": bool(dan.osc),
            "phi": _floats(mol.phi),
        }
        for name in _MOL_VECTORS + _MOL_MATRICES:
            payload[name] = _floats(getattr(mol, name))
        for name in _MOL_SCALARS:
            payload[name] = float(getattr(mol, name))
        parse_snapshot(payload, self)
        return payload

    def restore(self, payload: dict) -> None:
        apply_snapshot(self, parse_snapshot(payload, self))

    def reset_naive(self) -> None:
        apply_snapshot(self, parse_snapshot(copy.deepcopy(self._naive), self))
        self.last = None
        self._seen = None
        self.core.sense(None, 0.0)
        self.use_rest_clock()


def make_next_adapter(seed: int = 0, **kwargs) -> NextBrainAdapter:
    return NextBrainAdapter(seed, **kwargs)


def parse_snapshot(payload, brain: NextBrainAdapter) -> dict:
    if not isinstance(payload, dict):
        raise SnapshotError("記憶ファイルがオブジェクトではありません。")
    if payload.get("app") != APP_NAME:
        raise SnapshotError("このファイルは fly-memento の記憶ではありません。")
    if payload.get("backend") != BACKEND:
        raise SnapshotError("この記憶は nextgen の脳ではありません。")
    version = payload.get("version")
    if version != SNAPSHOT_VERSION:
        raise SnapshotError(
            f"記憶ファイルの版が違います（ファイルは {version}、このアプリは {SNAPSHOT_VERSION}）。"
        )
    n_kc = int(brain.core.net["n_kc"])
    n_comp = int(brain.core.net["n_comp"])
    if int(payload.get("n_kc", n_kc)) != n_kc or int(payload.get("n_comp", n_comp)) != n_comp:
        raise SnapshotError("ケニヨン細胞か区画の数が、この脳と合いません。")
    parsed = {
        "seed": int(payload.get("seed", brain.seed)),
        "compression": _finite(payload, "compression"),
        "train_compression": _finite(payload, "train_compression"),
        "rest_compression": _finite(payload, "rest_compression"),
        "clock": payload.get("clock", "rest"),
        "t": _finite(payload, "t"),
        "t_bio": _finite(payload, "t_bio"),
        "us_ext": _finite(payload, "us_ext"),
        "pam": _finite(payload, "pam"),
        "mbon_a1": _finite(payload, "mbon_a1"),
        "pam_adapt": _finite(payload, "pam_adapt"),
        "loop_feedback": bool(payload.get("loop_feedback", True)),
        "loop_adapt_min": _finite(payload, "loop_adapt_min"),
        "shock_pending": bool(payload.get("shock_pending", False)),
        "reward_pending": bool(payload.get("reward_pending", False)),
        "last_shock": _finite(payload, "last_shock"),
        "last_reward": _finite(payload, "last_reward"),
        "core_last_shock": _finite(payload, "core_last_shock"),
        "core_last_reward": _finite(payload, "core_last_reward"),
        "n_shocks": int(payload.get("n_shocks", 0)),
        "n_rewards": int(payload.get("n_rewards", 0)),
        "shock_elig": _finite(payload, "shock_elig"),
        "reward_elig": _finite(payload, "reward_elig"),
        "in_cycle": bool(payload.get("in_cycle", False)),
        "cycle_start": _finite(payload, "cycle_start"),
        "cycle_ends": [float(value) for value in payload.get("cycle_ends", [])],
        "eps_on": bool(payload.get("eps_on", True)),
        "eps_value": _finite(payload, "eps_value"),
        "avoid_spin": _finite(payload, "avoid_spin"),
        "hue": payload.get("hue"),
        "brightness": _finite(payload, "brightness"),
        "D": _array(payload, "D", (2,)),
        "a": _array(payload, "a", (2,)),
        "off": _finite(payload, "off"),
        "eps": _finite(payload, "eps"),
        "osc": bool(payload.get("osc", True)),
        "phi": _array(payload, "phi", (2,)),
    }
    if parsed["t"] < 0.0 or parsed["t_bio"] < 0.0:
        raise SnapshotError("時刻が不正です。")
    if parsed["n_shocks"] < 0 or parsed["n_rewards"] < 0:
        raise SnapshotError("罰か報酬の回数が不正です。")
    for name in _MOL_VECTORS:
        parsed[name] = _array(payload, name, (n_kc,))
    for name in _MOL_MATRICES:
        parsed[name] = _array(payload, name, (n_comp, n_kc))
    for name in _MOL_SCALARS:
        parsed[name] = _finite(payload, name)
    if parsed["hue"] is not None:
        parsed["hue"] = float(parsed["hue"])
    return parsed


def apply_snapshot(brain: NextBrainAdapter, parsed: dict) -> None:
    mol = brain.core.mol
    dan = brain.core.dan
    brain.seed = int(parsed["seed"])
    brain.train_compression = float(parsed["train_compression"])
    brain.rest_compression = float(parsed["rest_compression"])
    brain.protocol_compression = brain.train_compression
    brain.protocol_rest_compression = brain.rest_compression
    brain._clock = "train" if parsed["clock"] == "train" else "rest"
    brain.compression = float(parsed["compression"])
    brain.t = float(parsed["t"])
    brain.core.t_bio = float(parsed["t_bio"])
    brain.core.us_ext = float(parsed["us_ext"])
    brain.core.pam = float(parsed["pam"])
    brain.core.mbon_a1 = float(parsed["mbon_a1"])
    brain.core.pam_adapt = float(parsed["pam_adapt"])
    brain.core.loop_feedback = bool(parsed["loop_feedback"])
    brain.core.loop_adapt_min = float(parsed["loop_adapt_min"])
    brain.shock_pending = bool(parsed["shock_pending"])
    brain.reward_pending = bool(parsed["reward_pending"])
    brain.last_shock = float(parsed["last_shock"])
    brain.last_reward = float(parsed["last_reward"])
    brain.core.last_shock = float(parsed["core_last_shock"])
    brain.core.last_reward = float(parsed["core_last_reward"])
    brain.n_shocks = int(parsed["n_shocks"])
    brain.n_rewards = int(parsed["n_rewards"])
    brain.core.n_shocks = brain.n_shocks
    brain.core.n_rewards = brain.n_rewards
    brain.shock_elig = float(parsed["shock_elig"])
    brain.reward_elig = float(parsed["reward_elig"])
    brain.in_cycle = bool(parsed["in_cycle"])
    brain.cycle_start = float(parsed["cycle_start"])
    brain.cycle_ends = [float(value) for value in parsed["cycle_ends"]]
    brain.eps_on = bool(parsed["eps_on"])
    brain._eps_value = float(parsed["eps_value"])
    brain.avoid_spin = float(parsed["avoid_spin"])
    dan.D = np.array(parsed["D"], np.float32, copy=True)
    dan.a = np.array(parsed["a"], np.float32, copy=True)
    dan.off = float(parsed["off"])
    dan.eps = float(parsed["eps"])
    dan.osc = bool(parsed["osc"])
    mol.phi = np.array(parsed["phi"], np.float32, copy=True)
    for name in _MOL_VECTORS + _MOL_MATRICES:
        setattr(mol, name, np.array(parsed[name], np.float32, copy=True))
    for name in _MOL_SCALARS:
        setattr(mol, name, float(parsed[name]))
    hue = parsed["hue"]
    brightness = float(parsed["brightness"])
    brain.core.sense(None if hue is None else float(hue), brightness if hue is not None else 0.0)
    brain.last = None
    brain._seen = None


def _finite(payload, key) -> float:
    if key not in payload:
        raise SnapshotError(f"記憶に {key} がありません。")
    try:
        number = float(payload[key])
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"{key} の数値が読めません。") from exc
    if not np.isfinite(number):
        raise SnapshotError(f"{key} に不正な数があります。")
    return number


def _array(payload, key, shape):
    if key not in payload:
        raise SnapshotError(f"記憶に {key} がありません。")
    try:
        value = np.asarray(payload[key], dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise SnapshotError(f"{key} の数値が読めません。") from exc
    if value.shape != shape:
        raise SnapshotError(f"{key} の形が違います（{list(value.shape)}、必要なのは {list(shape)}）。")
    if not np.isfinite(value).all():
        raise SnapshotError(f"{key} に不正な数があります。")
    return value
