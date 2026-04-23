"""
Event Tracker v12 — event lifecycle state machine

Each tracked event category goes through five phases:
  IDLE → EMERGING → ACTIVE → RESOLVED → COOLDOWN → IDLE

Layer A calls tick() every frame; a Candidate is emitted only when
should_emit() or should_emit_resolved() returns True, preventing
frame-level jitter and duplicate triggers.
"""

from enum import IntEnum
from dataclasses import dataclass


class Phase(IntEnum):
    IDLE = 0
    EMERGING = 1
    ACTIVE = 2
    RESOLVED = 3
    COOLDOWN = 4


@dataclass
class TrackerConfig:
    emerge_frames: int      # frames condition must hold → EMERGING
    active_frames: int      # frames condition must hold → ACTIVE (only then emit candidate)
    clear_frames: int       # frames condition must be absent → RESOLVED
    cooldown_sec: float     # cooldown seconds after RESOLVED


@dataclass
class TrackedEvent:
    phase: Phase = Phase.IDLE
    frame_count: int = 0
    clear_count: int = 0
    peak_value: float = 0.0
    start_time: float = 0.0
    active_time: float = 0.0
    resolve_time: float = 0.0
    _just_activated: bool = False
    _just_resolved: bool = False


class EventTracker:
    """Manages lifecycle state machines for multiple event categories."""

    def __init__(self):
        self._configs: dict[str, TrackerConfig] = {}
        self._events: dict[str, TrackedEvent] = {}

    def configure(self, category: str,
                  emerge_frames: int, active_frames: int,
                  clear_frames: int, cooldown_sec: float):
        self._configs[category] = TrackerConfig(
            emerge_frames=emerge_frames,
            active_frames=active_frames,
            clear_frames=clear_frames,
            cooldown_sec=cooldown_sec,
        )
        if category not in self._events:
            self._events[category] = TrackedEvent()

    def tick(self, category: str, condition: bool,
             value: float, now: float) -> Phase:
        """Called every frame. Updates state machine, returns current phase."""
        cfg = self._configs.get(category)
        if cfg is None:
            return Phase.IDLE

        ev = self._events[category]
        ev._just_activated = False
        ev._just_resolved = False

        if ev.phase == Phase.IDLE:
            if condition:
                ev.frame_count += 1
                ev.peak_value = max(ev.peak_value, value)
                if ev.frame_count >= cfg.emerge_frames:
                    ev.phase = Phase.EMERGING
                    ev.start_time = now
            else:
                ev.frame_count = 0
                ev.peak_value = 0.0

        elif ev.phase == Phase.EMERGING:
            if condition:
                ev.frame_count += 1
                ev.clear_count = 0
                ev.peak_value = max(ev.peak_value, value)
                if ev.frame_count >= cfg.active_frames:
                    ev.phase = Phase.ACTIVE
                    ev.active_time = now
                    ev._just_activated = True
            else:
                ev.clear_count += 1
                if ev.clear_count >= cfg.clear_frames:
                    # false positive, reset to IDLE
                    self._reset(ev)

        elif ev.phase == Phase.ACTIVE:
            if condition:
                ev.frame_count += 1
                ev.clear_count = 0
                ev.peak_value = max(ev.peak_value, value)
            else:
                ev.clear_count += 1
                if ev.clear_count >= cfg.clear_frames:
                    ev.phase = Phase.RESOLVED
                    ev.resolve_time = now
                    ev._just_resolved = True

        elif ev.phase == Phase.RESOLVED:
            # Wait for should_emit_resolved() to be read before entering COOLDOWN;
            # also allow direct timeout into COOLDOWN
            if now - ev.resolve_time >= 0.5:
                ev.phase = Phase.COOLDOWN

        elif ev.phase == Phase.COOLDOWN:
            if now - ev.resolve_time >= cfg.cooldown_sec:
                self._reset(ev)

        return ev.phase

    def should_emit(self, category: str) -> bool:
        """Returns True the first time ACTIVE is reached (fires once per episode)."""
        ev = self._events.get(category)
        if ev is None:
            return False
        if ev._just_activated:
            ev._just_activated = False
            return True
        return False

    def should_emit_resolved(self, category: str) -> bool:
        """Returns True the first time RESOLVED is reached (action ended, can emit recovery/summary)."""
        ev = self._events.get(category)
        if ev is None:
            return False
        if ev._just_resolved:
            ev._just_resolved = False
            # Enter COOLDOWN
            ev.phase = Phase.COOLDOWN
            return True
        return False

    def get_peak(self, category: str) -> float:
        """Peak value recorded during the EMERGING+ACTIVE window."""
        ev = self._events.get(category)
        return ev.peak_value if ev else 0.0

    def get_phase(self, category: str) -> Phase:
        ev = self._events.get(category)
        return ev.phase if ev else Phase.IDLE

    def is_active_or_emerging(self, category: str) -> bool:
        """True if the event is currently in progress (used for lockup_detected flags etc.)."""
        ev = self._events.get(category)
        if ev is None:
            return False
        return ev.phase in (Phase.EMERGING, Phase.ACTIVE)

    @staticmethod
    def _reset(ev: TrackedEvent):
        ev.phase = Phase.IDLE
        ev.frame_count = 0
        ev.clear_count = 0
        ev.peak_value = 0.0
        ev.start_time = 0.0
        ev.active_time = 0.0
        ev.resolve_time = 0.0
        ev._just_activated = False
        ev._just_resolved = False
