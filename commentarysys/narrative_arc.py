"""
Narrative Arc v13 — short-window narrative arc

Maintains a rolling window of the last 12 seconds and computes:
- Momentum: PUSH / RECOVER / SURVIVE / CRUISE
- Trend: STABILIZING / DESTABILIZING / STEADY
- Storyline: text label for the current narrative thread
- Intensity: EMA of event severity
- CommentaryMode: commentary mode (play_by_play / technical / mistake_focus / ...)
- DensityLevel: information density (elaborate / brief / compress / silent)

update() is called once per frame, taking < 0.05ms.
"""

import random
import time as _time

from collections import deque
from dataclasses import dataclass
from enum import Enum


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Momentum(Enum):
    PUSH = "PUSH"
    RECOVER = "RECOVER"
    SURVIVE = "SURVIVE"
    CRUISE = "CRUISE"


class Trend(Enum):
    STABILIZING = "STABILIZING"
    DESTABILIZING = "DESTABILIZING"
    STEADY = "STEADY"


class CommentaryMode(Enum):
    PLAY_BY_PLAY = "play_by_play"
    TECHNICAL = "technical"
    MISTAKE_FOCUS = "mistake_focus"
    CHASE_NARRATIVE = "chase_narrative"
    RECOVERY = "recovery"
    RHYTHM_SUMMARY = "rhythm_summary"


class DensityLevel(Enum):
    ELABORATE = "elaborate"
    BRIEF = "brief"
    COMPRESS = "compress"
    SILENT = "silent"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ArcEvent:
    """Lightweight event record stored in the rolling window."""
    timestamp: float
    category: str
    severity: str
    quality: str        # "good" / "bad" / "neutral"
    score: float


@dataclass(frozen=True)
class ArcSnapshot:
    """Immutable per-frame computed snapshot."""
    momentum: Momentum
    trend: Trend
    storyline: str
    intensity: float
    mode: CommentaryMode
    density: DensityLevel
    mode_set_time: float
    event_count_window: int
    bad_ratio: float
    good_ratio: float


# ---------------------------------------------------------------------------
# Phrase tables
# ---------------------------------------------------------------------------

_TREND_PHRASES = {
    Trend.STABILIZING: [
        "cleaner than before",
        "settling down now",
        "building confidence",
        "finding a rhythm",
        "getting tidier",
    ],
    Trend.DESTABILIZING: [
        "still struggling",
        "losing composure",
        "the mistakes keep coming",
        "things are unraveling",
        "it's getting worse",
    ],
    Trend.STEADY: [
        "consistent so far",
        "maintaining the pace",
        "steady as she goes",
        "no change in the pattern",
    ],
}

_MOMENTUM_PHRASES = {
    Momentum.PUSH: [
        "in the zone",
        "pushing hard",
        "on the attack",
        "in full flow",
    ],
    Momentum.RECOVER: [
        "getting it back together",
        "recovering well",
        "back on track",
        "composure returning",
    ],
    Momentum.SURVIVE: [
        "just trying to survive",
        "hanging on",
        "damage limitation",
        "barely keeping it together",
    ],
    Momentum.CRUISE: [
        "cruising through",
        "in a comfortable rhythm",
        "taking it easy",
        "smooth running",
    ],
}

_STORYLINE_TABLE = {
    (Momentum.PUSH, Trend.STABILIZING): "building pace",
    (Momentum.PUSH, Trend.STEADY): "in the groove",
    (Momentum.PUSH, Trend.DESTABILIZING): "pushing too hard",
    (Momentum.RECOVER, Trend.STABILIZING): "recovering from mistakes",
    (Momentum.RECOVER, Trend.STEADY): "finding composure again",
    (Momentum.RECOVER, Trend.DESTABILIZING): "struggling to recover",
    (Momentum.SURVIVE, Trend.STABILIZING): "starting to settle",
    (Momentum.SURVIVE, Trend.STEADY): "in survival mode",
    (Momentum.SURVIVE, Trend.DESTABILIZING): "under pressure, losing composure",
    (Momentum.CRUISE, Trend.STABILIZING): "easing into a groove",
    (Momentum.CRUISE, Trend.STEADY): "smooth running",
    (Momentum.CRUISE, Trend.DESTABILIZING): "quiet but getting untidy",
}

_SEVERITY_WEIGHT = {"HIGH": 0.15, "MED": 0.08, "LOW": 0.04}


def get_trend_phrase(trend):
    """Return a random trend phrase."""
    return random.choice(_TREND_PHRASES.get(trend, _TREND_PHRASES[Trend.STEADY]))


def get_momentum_phrase(momentum):
    """Return a random momentum phrase."""
    return random.choice(_MOMENTUM_PHRASES.get(momentum, _MOMENTUM_PHRASES[Momentum.CRUISE]))


# ---------------------------------------------------------------------------
# NarrativeArc
# ---------------------------------------------------------------------------

_DEFAULT_SNAPSHOT = ArcSnapshot(
    momentum=Momentum.CRUISE,
    trend=Trend.STEADY,
    storyline="smooth running",
    intensity=0.0,
    mode=CommentaryMode.PLAY_BY_PLAY,
    density=DensityLevel.BRIEF,
    mode_set_time=0.0,
    event_count_window=0,
    bad_ratio=0.0,
    good_ratio=0.0,
)


class NarrativeArc:
    """Short-window narrative arc — call update() once per frame to maintain the last N seconds of narrative state."""

    INTENSITY_DECAY = 0.97

    def __init__(self, window_sec=12.0, mode_decay_sec=12.0):
        self._window_sec = window_sec
        self._mode_decay_sec = mode_decay_sec

        self._events = deque(maxlen=60)
        self._intensity_ema = 0.0
        self._mode = CommentaryMode.PLAY_BY_PLAY
        self._mode_set_time = 0.0
        self._density = DensityLevel.BRIEF
        self._density_set_time = 0.0
        self._last_speech_times = deque(maxlen=20)
        self._prev_momentum = Momentum.CRUISE
        self._snapshot = _DEFAULT_SNAPSHOT

    # ---- Public API ----

    def record_event(self, category, severity, quality, score, now):
        """Called by director._realize() on every speech event. O(1)."""
        self._events.append(ArcEvent(now, category, severity, quality, score))
        self._intensity_ema += _SEVERITY_WEIGHT.get(severity, 0.05)

    def record_speech(self, now):
        """Record speech timestamp, used for density calculation."""
        self._last_speech_times.append(now)

    def set_mode(self, mode, now):
        """Set by window LLM or external caller."""
        self._mode = mode
        self._mode_set_time = now

    def set_density(self, density, now):
        """Set by window LLM or external caller."""
        self._density = density
        self._density_set_time = now

    def update(self, now, battle_state="ALONE"):
        """Called every frame. < 0.05ms. Returns ArcSnapshot."""
        # 1. Trim old events
        cutoff = now - self._window_sec
        while self._events and self._events[0].timestamp < cutoff:
            self._events.popleft()

        # 2. Decay intensity EMA
        self._intensity_ema *= self.INTENSITY_DECAY

        # 3. Window statistics
        n = len(self._events)
        bad_count = 0
        good_count = 0
        for e in self._events:
            if e.quality == "bad":
                bad_count += 1
            elif e.quality == "good":
                good_count += 1
        bad_ratio = bad_count / max(n, 1)
        good_ratio = good_count / max(n, 1)

        # 4. Compute momentum
        momentum = self._compute_momentum(bad_ratio, good_ratio, n)

        # 5. Compute trend
        trend = self._compute_trend()

        # 6. storyline
        storyline = _STORYLINE_TABLE.get(
            (momentum, trend), "smooth running"
        )

        # 7. intensity
        intensity = min(1.0, self._intensity_ema)

        # 8. Mode decay
        if now - self._mode_set_time > self._mode_decay_sec:
            self._mode = CommentaryMode.PLAY_BY_PLAY

        # 9. Auto mode (fallback when no LLM)
        if now - self._mode_set_time > self._mode_decay_sec:
            self._auto_mode(battle_state, bad_ratio, momentum)

        # 10. Auto density
        density = self._auto_density(now)

        # Update prev_momentum
        self._prev_momentum = momentum

        self._snapshot = ArcSnapshot(
            momentum=momentum,
            trend=trend,
            storyline=storyline,
            intensity=round(intensity, 3),
            mode=self._mode,
            density=density,
            mode_set_time=self._mode_set_time,
            event_count_window=n,
            bad_ratio=round(bad_ratio, 3),
            good_ratio=round(good_ratio, 3),
        )
        return self._snapshot

    @property
    def snapshot(self):
        return self._snapshot

    # ---- Internal ----

    def _compute_momentum(self, bad_ratio, good_ratio, n):
        if n < 2:
            return Momentum.CRUISE

        # Quality of the last 3 events
        recent_3 = list(self._events)[-3:] if n >= 3 else list(self._events)
        recent_bad = sum(1 for e in recent_3 if e.quality == "bad")
        recent_good = sum(1 for e in recent_3 if e.quality == "good")
        all_recent_bad = recent_bad == len(recent_3) and len(recent_3) >= 3

        # SURVIVE: overall or recent events are bad
        if bad_ratio > 0.5 or all_recent_bad:
            return Momentum.SURVIVE

        # Recovering from SURVIVE/RECOVER
        if self._prev_momentum in (Momentum.SURVIVE, Momentum.RECOVER):
            # Recent events mostly good → RECOVER
            if recent_good >= 2 and recent_bad == 0:
                if bad_ratio < 0.15:
                    return Momentum.PUSH
                return Momentum.RECOVER
            # Still has bad events → stay in SURVIVE
            if recent_bad >= 2:
                return Momentum.SURVIVE
            return Momentum.RECOVER

        if good_ratio > 0.5 and bad_ratio < 0.15:
            return Momentum.PUSH

        return Momentum.CRUISE

    def _compute_trend(self):
        events = list(self._events)
        n = len(events)
        if n < 4:
            return Trend.STEADY

        mid = n // 2
        first_half = events[:mid]
        second_half = events[mid:]

        first_bad = sum(1 for e in first_half if e.quality == "bad") / max(len(first_half), 1)
        second_bad = sum(1 for e in second_half if e.quality == "bad") / max(len(second_half), 1)

        diff = second_bad - first_bad
        if diff < -0.15:
            return Trend.STABILIZING
        if diff > 0.15:
            return Trend.DESTABILIZING
        return Trend.STEADY

    def _auto_mode(self, battle_state, bad_ratio, momentum):
        """Auto-set commentary mode (fallback when no LLM)."""
        if battle_state in ("CHASING", "SIDE_BY_SIDE"):
            self._mode = CommentaryMode.CHASE_NARRATIVE
        elif bad_ratio > 0.5:
            self._mode = CommentaryMode.MISTAKE_FOCUS
        elif momentum == Momentum.RECOVER:
            self._mode = CommentaryMode.RECOVERY
        else:
            self._mode = CommentaryMode.PLAY_BY_PLAY

    def _auto_density(self, now):
        """Auto-compute density based on speech frequency."""
        # Externally set density is valid for 5 seconds
        if now - self._density_set_time < 5.0:
            return self._density

        speeches_8s = sum(1 for t in self._last_speech_times if now - t < 8.0)
        speeches_10s = sum(1 for t in self._last_speech_times if now - t < 10.0)

        if speeches_8s >= 6:
            return DensityLevel.SILENT
        if speeches_8s >= 4:
            return DensityLevel.BRIEF
        if speeches_10s == 0 and now > 15.0:
            return DensityLevel.ELABORATE
        return DensityLevel.BRIEF
