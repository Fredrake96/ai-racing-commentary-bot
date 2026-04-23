"""
Scene Context v12 — unified scene model

A SceneContext is built once per frame, before all event detection.
Provides semantic labels for segment_type / phase / visibility / risk / grip / battle,
so that event scoring, template selection, and LLM routing are all aware of
"what scene this event is happening in".
"""

import time as _time

from dataclasses import dataclass
from enum import Enum


class CornerPhase(Enum):
    ENTRY = "ENTRY"
    MID = "MID"
    EXIT = "EXIT"
    STRAIGHT = "STRAIGHT"


class Visibility(Enum):
    BLIND = "BLIND"         # fwd < 40
    LIMITED = "LIMITED"     # fwd < 80
    OPEN = "OPEN"           # fwd >= 80


class GripState(Enum):
    STABLE = "STABLE"
    LIMIT = "LIMIT"         # 2+ slips within 10s
    BROKEN = "BROKEN"       # 5+ slips within 10s


class BattleState(Enum):
    ALONE = "ALONE"
    CHASING = "CHASING"
    CHASED = "CHASED"
    SIDE_BY_SIDE = "SIDE_BY_SIDE"


@dataclass(frozen=True)
class SceneContext:
    segment_type: str           # "FAST_LEFT_GENTLE", "NARROW_SLOW_RIGHT_HAIRPIN_DOWNHILL"
    phase: CornerPhase
    visibility: Visibility
    risk: float                 # 0.0 ~ 1.0
    grip_state: GripState
    battle_state: BattleState
    curvature: float
    est_width: float
    slope: str
    fwd: float


def build_scene_context(S, R_out, terrain, slip_timestamps, prev_steer):
    """Build a SceneContext from sensor data and the terrain dict.

    Parameters
    ----------
    S : dict          — sensor state
    R_out : dict      — control outputs
    terrain : dict    — return value of _classify_segment_v2(S)
    slip_timestamps : deque  — recent slip event timestamps
    prev_steer : float       — steering value from the previous frame
    """
    v = float(S.get('speedX', 0.0)) * 3.6       # m/s → km/h
    steer = float(R_out.get('steer', 0.0))
    accel = float(R_out.get('accel', 0.0))
    brake = float(R_out.get('brake', 0.0))

    turn_label = terrain["turn"]
    direction = terrain["direction"]
    slope = terrain["slope"]
    width_class = terrain["width_class"]
    curvature = terrain["curvature"]
    est_width = terrain["est_width"]
    fwd = terrain["fwd"]

    # ---- segment_type ----
    speed_label = "FAST" if v > 130 else ("MED" if v > 80 else "SLOW")
    dir_label = direction if direction != "NONE" else ""
    modifiers = []
    if width_class == "NARROW":
        modifiers.append("NARROW")
    if slope != "FLAT":
        modifiers.append(slope)
    parts = modifiers + [speed_label]
    if dir_label:
        parts.append(dir_label)
    parts.append(turn_label)
    segment_type = "_".join(parts)

    # ---- phase ----
    if turn_label == "STRAIGHT":
        phase = CornerPhase.STRAIGHT
    else:
        steer_abs = abs(steer)
        prev_abs = abs(prev_steer)
        steer_increasing = steer_abs > prev_abs + 0.02
        steer_decreasing = steer_abs < prev_abs - 0.02
        if steer_increasing or brake > 0.1:
            phase = CornerPhase.ENTRY
        elif steer_decreasing and accel > 0.3:
            phase = CornerPhase.EXIT
        else:
            phase = CornerPhase.MID

    # ---- visibility ----
    if fwd < 40:
        visibility = Visibility.BLIND
    elif fwd < 80:
        visibility = Visibility.LIMITED
    else:
        visibility = Visibility.OPEN

    # ---- risk ----
    speed_factor = min(v / 200.0, 1.5)
    inv_width = 15.0 / max(est_width, 5.0)
    slope_factor = 1.3 if slope == "DOWNHILL" else 1.0
    risk_raw = curvature * speed_factor * inv_width * slope_factor * 8.0
    risk = max(0.0, min(1.0, risk_raw))

    # ---- grip_state ----
    now = _time.time()
    recent_slips = sum(1 for t in slip_timestamps if now - t < 10.0)
    if recent_slips >= 5:
        grip_state = GripState.BROKEN
    elif recent_slips >= 2:
        grip_state = GripState.LIMIT
    else:
        grip_state = GripState.STABLE

    # ---- battle_state ----
    opponents = S.get('opponents', [200] * 36)
    opp_min = 200.0
    opp_side_min = 200.0
    opp_behind_min = 200.0
    # opponents: 36 elements, index 0 = directly behind, 18 = directly ahead
    # front sector: indices 15-21 (~±30° of ahead)
    for i in range(15, 22):
        d = float(opponents[i]) if i < len(opponents) else 200.0
        opp_min = min(opp_min, d)
    # side sectors: indices 6-14 (left) and 22-30 (right)
    for i in list(range(6, 15)) + list(range(22, 31)):
        d = float(opponents[i]) if i < len(opponents) else 200.0
        opp_side_min = min(opp_side_min, d)
    # behind sector: indices 0-5 and 31-35
    for i in list(range(0, 6)) + list(range(31, 36)):
        d = float(opponents[i]) if i < len(opponents) else 200.0
        opp_behind_min = min(opp_behind_min, d)

    if opp_side_min < 8:
        battle_state = BattleState.SIDE_BY_SIDE
    elif opp_min < 30:
        battle_state = BattleState.CHASING
    elif opp_behind_min < 20:
        battle_state = BattleState.CHASED
    else:
        battle_state = BattleState.ALONE

    return SceneContext(
        segment_type=segment_type,
        phase=phase,
        visibility=visibility,
        risk=round(risk, 3),
        grip_state=grip_state,
        battle_state=battle_state,
        curvature=curvature,
        est_width=est_width,
        slope=slope,
        fwd=fwd,
    )
