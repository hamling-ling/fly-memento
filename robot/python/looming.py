"""Looming from the colour fill. One rapid expansion, one reflex.

The camera already counts red and blue as a fraction of each eye. This
watches the larger of the two eyes. When that fraction grows faster
than ``rate`` per second and the current fraction is above ``minimum``,
it fires once. Further growth inside ``cooldown`` does not fire again.
The first sample only stores a baseline, so a colour that is already
filling the frame at startup is not a loom.

A fire starts an innate retreat: both wheels straight back for
``retreat_s`` seconds. The caller also asks the brain for a shock, so
the same expansion is the aversive US. This module does not import the
brain. Time is whatever clock the caller passes in.
"""

from __future__ import annotations

_COLOURS = ("red", "blue")


def _level(fractions: dict, colour: str) -> float:
    """Larger eye fill for one colour. Missing keys are dark."""
    try:
        left = float(fractions.get(f"{colour}_l", 0.0) or 0.0)
        right = float(fractions.get(f"{colour}_r", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, left, right)


class LoomingDetector:
    """Fire when a colour expands, then hold a straight retreat.

    ``rate`` is the threshold on d(fraction)/dt, in fraction per second.
    ``minimum`` is the fill the colour must already have reached.
    ``cooldown`` is the quiet time after a fire, in seconds.
    ``retreat_s`` and ``retreat_mps`` are the innate flinch. The speed is
    a magnitude; the command is always backward.
    """

    def __init__(
        self,
        rate: float,
        minimum: float,
        cooldown: float,
        retreat_s: float,
        retreat_mps: float,
        enabled: bool = True,
    ):
        self.rate = float(rate)
        self.minimum = float(minimum)
        self.cooldown = float(cooldown)
        self.retreat_s = float(retreat_s)
        self.retreat_mps = float(retreat_mps)
        self.enabled = bool(enabled)
        self.count = 0
        self.color = ""
        self._prev = {colour: 0.0 for colour in _COLOURS}
        self._prev_t: float | None = None
        self._ready = float("-inf")
        self._retreat_until = float("-inf")
        self._now = 0.0

    def set_enabled(self, enabled: bool) -> None:
        """Turn the reflex on or off. Off cancels a retreat already running."""
        self.enabled = bool(enabled)
        if not self.enabled:
            self._retreat_until = float("-inf")

    def update(self, now: float, fractions: dict) -> str | None:
        """Return ``red`` or ``blue`` when a loom starts, else None.

        The baseline advances even while disabled, so turning the reflex
        back on does not treat the whole gap as one expansion.
        """
        now = float(now)
        levels = {colour: _level(fractions, colour) for colour in _COLOURS}
        self._now = now
        if self._prev_t is None:
            self._prev = levels
            self._prev_t = now
            return None
        dt = now - self._prev_t
        fired = None
        if dt > 0.0 and self.enabled and now >= self._ready:
            best = self.rate
            for colour in _COLOURS:
                rate = (levels[colour] - self._prev[colour]) / dt
                if rate > best and levels[colour] > self.minimum:
                    best = rate
                    fired = colour
            if fired is not None:
                self.count += 1
                self.color = fired
                self._ready = now + self.cooldown
                self._retreat_until = now + self.retreat_s
        if dt > 0.0:
            self._prev = levels
            self._prev_t = now
        return fired

    def touch(self, now: float) -> None:
        """Advance the clock between camera samples so the retreat can end."""
        self._now = float(now)

    def commanding(self) -> bool:
        """True while the innate retreat should replace the brain's wheels."""
        return self._now < self._retreat_until

    def retreat_velocity(self) -> float:
        """Signed metres per second. Negative is straight backward."""
        return -abs(self.retreat_mps)

    def status(self) -> dict:
        """``enabled``, how many looms have fired, whether the flinch is on, and the last colour."""
        return {
            "enabled": bool(self.enabled),
            "count": int(self.count),
            "active": self.commanding(),
            "color": self.color,
        }
