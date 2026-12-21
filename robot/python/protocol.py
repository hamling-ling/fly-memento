"""Automatic spaced, massed, or single training.

The human still holds the papers up. This drives the round state machine,
the on-screen prompt, and the shocks while the punished color is actually
in view. Red is punished unless the page asks for blue. Durations are
biological minutes divided by the brain's compression.
"""

from __future__ import annotations

from brain.constants import PROTOCOL, robot_seconds

KINDS = {
    "spaced": {"rest": "rest_spaced", "label": "分散"},
    "massed": {"rest": "rest_massed", "label": "集中"},
    "single": {"rest": "rest_single", "label": "1回"},
}

PROMPTS = {
    "red": "赤を見せて",
    "blue": "青を見せて",
    "rest": "休憩中、何も見せないで",
    "test": "直後テスト。赤と青を左右に置いて",
    "next_day": "翌日まで待機。何も見せないで",
    "test_next": "翌日テスト。赤と青を左右に置いて",
    "done": "終了",
    "idle": "",
    "abort": "中断しました",
}


class ProtocolError(ValueError):
    """The requested protocol is not one this page can run."""


PUNISH_COLORS = ("red", "blue")


def punish_color(value: object) -> str:
    """Return ``red`` or ``blue``. Any other name is rejected."""
    if isinstance(value, str) and value in PUNISH_COLORS:
        return value
    raise ProtocolError("罰の色は赤か青です。")


def phase_plan(
    kind: str,
    rounds: int,
    compression: float,
    punish: str = "red",
    rest_compression: float | None = None,
    spec: dict | None = None,
) -> list[tuple[str, float]]:
    """Phase name and robot-seconds, including the immediate and next-day tests.

    The punished color is shown first. Omitting ``punish`` keeps the historical
    red-then-blue order. ``spec`` defaults to the first-model protocol.
    ``rest_compression`` paces rest and the overnight wait when it differs
    from the presentation compression.
    """
    if kind not in KINDS:
        raise ProtocolError("手順は分散、集中、1回のいずれかです。")
    if isinstance(rounds, bool) or not isinstance(rounds, int):
        raise ProtocolError("周の数は 1 から 20 です。")
    if rounds < 1 or rounds > 20:
        raise ProtocolError("周の数は 1 から 20 です。")
    chosen = punish_color(punish)
    safe = "blue" if chosen == "red" else "red"
    lengths = PROTOCOL if spec is None else spec
    rest_comp = compression if rest_compression is None else rest_compression
    hot = robot_seconds(lengths[chosen], compression)
    cold = robot_seconds(lengths[safe], compression)
    rest = robot_seconds(lengths[KINDS[kind]["rest"]], rest_comp)
    test = robot_seconds(lengths["test"], compression)
    day = robot_seconds(lengths["next_day"], rest_comp)
    plan: list[tuple[str, float]] = []
    for index in range(rounds):
        plan.append((chosen, hot))
        plan.append((safe, cold))
        if index < rounds - 1 and rest > 0.0:
            plan.append(("rest", rest))
    plan.append(("test", test))
    plan.append(("next_day", day))
    plan.append(("test_next", test))
    plan.append(("done", 0.0))
    return plan


def total_robot_s(kind: str, rounds: int, compression: float) -> dict[str, float]:
    """Wall-clock seconds for the training half and for the whole protocol."""
    plan = phase_plan(kind, rounds, compression)
    train_names = {"red", "blue", "rest"}
    train = sum(length for name, length in plan if name in train_names)
    whole = sum(length for _name, length in plan)
    day = next(length for name, length in plan if name == "next_day")
    return {"train_s": train, "total_s": whole, "day_s": day}


class AutoProtocol:
    """Tick once per brain step. ``save(brain, kind)`` runs when it finishes."""

    def __init__(self, brain, save=None):
        self.brain = brain
        self.save = save
        self.running = False
        self.kind = ""
        self.punish = "red"
        self.rounds = 0
        self.round_index = 0
        self.phase = "idle"
        self.left = 0.0
        self.cue = False
        self.cue_seq = 0
        self.in_view = 0.0
        self.next_punish = 0.0
        self.clock = 0.0
        self.auto_shocks = 0
        self.plan: list[tuple[str, float]] = []
        self.index = 0
        self.saved = ""
        self.error = ""

    def start(
        self, kind: str, rounds: int = 5, cue: bool = False, plan=None, punish: str = "red"
    ) -> None:
        # Reject a bad color before halting a run that is already going.
        chosen = punish_color(punish)
        if self.running:
            self.halt()
        if plan is None:
            plan = phase_plan(
                kind,
                int(rounds),
                _presentation_compression(self.brain),
                punish=chosen,
                rest_compression=_rest_compression(self.brain),
                spec=_protocol_spec(self.brain),
            )
            rounds = int(rounds)
        else:
            if kind not in KINDS:
                raise ProtocolError("手順は分散、集中、1回のいずれかです。")
            plan = list(plan)
            rounds = int(rounds)
        self.kind = kind
        self.punish = chosen
        self.rounds = rounds
        self.plan = plan
        self.index = 0
        self.running = True
        self.cue = bool(cue)
        self.in_view = 0.0
        self.clock = 0.0
        self.auto_shocks = 0
        self.saved = ""
        self.error = ""
        self.round_index = 0
        self.phase = "idle"
        self._enter(plan[0][0], plan[0][1])

    def abort(self) -> None:
        """Stop, close an open round, and say so."""
        if not self.running and self.phase in {"idle", "abort", "done"}:
            self.running = False
            return
        if self.brain.in_cycle:
            self.brain.end_cycle()
        self.running = False
        self.plan = []
        self.left = 0.0
        self.in_view = 0.0
        self.phase = "abort"
        self.cue_seq += 1
        _release_clock(self.brain)
        print(f"protocol {self.kind or '-'} -> abort", flush=True)

    def halt(self) -> None:
        """Stop the prompts without touching the brain. Used before load or reset."""
        self.running = False
        self.plan = []
        self.left = 0.0
        self.in_view = 0.0
        self.phase = "idle"
        _release_clock(self.brain)

    def tick(self, dt: float, red_seen: bool, blue_seen: bool = False) -> None:
        if not self.running:
            return
        dt = float(dt)
        if dt <= 0.0:
            return
        self.clock += dt
        if self.phase == self.punish:
            seen = red_seen if self.punish == "red" else blue_seen
            self._maybe_punish(dt, bool(seen))
        self.left -= dt
        if self.left <= 1e-8:
            self._advance()

    def status(self) -> dict:
        return {
            "running": bool(self.running),
            "kind": self.kind,
            "punish": self.punish,
            "label": KINDS.get(self.kind, {}).get("label", ""),
            "phase": self.phase,
            "prompt": PROMPTS.get(self.phase, ""),
            "left_s": max(0.0, float(self.left)),
            "round": int(self.round_index),
            "rounds": int(self.rounds),
            "cue": bool(self.cue),
            "cue_seq": int(self.cue_seq),
            "auto_shocks": int(self.auto_shocks),
            "saved": self.saved,
            "error": self.error,
        }

    def _maybe_punish(self, dt: float, seen: bool) -> None:
        if not seen:
            self.in_view = 0.0
            return
        self.in_view += dt
        spec = _protocol_spec(self.brain)
        comp = _presentation_compression(self.brain)
        need = robot_seconds(spec["in_view"], comp)
        interval = robot_seconds(spec["punish_every"], comp)
        if self.in_view + 1e-6 < need:
            return
        if self.clock + 1e-9 < self.next_punish:
            return
        if self.brain.t - self.brain.last_shock + 1e-9 < self.brain.refractory_s:
            return
        self.brain.request_shock()
        self.next_punish = self.clock + interval
        self.auto_shocks += 1

    def _advance(self) -> None:
        self.index += 1
        if self.index >= len(self.plan):
            self._finish()
            return
        name, length = self.plan[self.index]
        if name == "done":
            self._finish()
            return
        self._enter(name, length)

    def _finish(self) -> None:
        if self.brain.in_cycle:
            self.brain.end_cycle()
        self.running = False
        self.phase = "done"
        self.left = 0.0
        self.cue_seq += 1
        _release_clock(self.brain)
        print(
            f"protocol {self.kind} -> done rounds {self.rounds} shocks {self.auto_shocks}",
            flush=True,
        )
        if self.save is None:
            return
        try:
            self.saved = str(self.save(self.brain, self.kind))
        except Exception as exc:
            self.error = str(exc)
            print(f"protocol save failed {exc}", flush=True)

    def _enter(self, name: str, length: float) -> None:
        previous = self.phase
        if name == self.punish:
            # A new round, on whichever color is punished. Close the previous
            # one first so the gap is the rest (or ~0 when the protocol has no rest).
            if self.brain.in_cycle:
                self.brain.end_cycle()
            self.brain.begin_cycle()
            self.round_index = 1 + sum(
                1 for phase, _length in self.plan[: self.index] if phase == self.punish
            )
            self.in_view = 0.0
            self.next_punish = self.clock
        elif name in PUNISH_COLORS:
            self.in_view = 0.0
        else:
            if self.brain.in_cycle:
                self.brain.end_cycle()
            self.in_view = 0.0
        self.phase = name
        self.left = float(length)
        self.cue_seq += 1
        if name in {"red", "blue", "test", "test_next"}:
            _use_train_clock(self.brain)
        else:
            _use_rest_clock(self.brain)
        print(
            f"protocol {self.kind} {previous} -> {name} "
            f"round {self.round_index}/{self.rounds} left {float(length):.2f}s "
            f"{PROMPTS.get(name, '')} punish {self.punish}",
            flush=True,
        )


def _protocol_spec(brain) -> dict:
    spec = getattr(brain, "protocol_spec", None)
    return PROTOCOL if spec is None else spec


def _presentation_compression(brain) -> float:
    value = getattr(brain, "protocol_compression", None)
    if value is None:
        return float(brain.compression)
    return float(value)


def _rest_compression(brain) -> float:
    value = getattr(brain, "protocol_rest_compression", None)
    if value is None:
        return float(brain.compression)
    return float(value)


def _use_train_clock(brain) -> None:
    setter = getattr(brain, "use_train_clock", None)
    if setter is not None:
        setter()


def _use_rest_clock(brain) -> None:
    setter = getattr(brain, "use_rest_clock", None)
    if setter is not None:
        setter()


def _release_clock(brain) -> None:
    release = getattr(brain, "release_clock", None)
    if release is not None:
        release()
