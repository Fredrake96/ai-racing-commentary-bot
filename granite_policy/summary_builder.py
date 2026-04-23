"""
Structured scene summary builder for Granite LLM.
Outputs band-processed decision features instead of raw sensors.
Format: [Speed/Forward/Turn] [Align] [Stability] [Memory]
"""


def _safe_mean(seq):
    """Mean of a sequence; returns 0.0 if empty."""
    if not seq:
        return 0.0
    return sum(seq) / len(seq)


def _steer_oscillation(buf):
    """Mean absolute delta between consecutive steer values."""
    s = buf["steer"]
    if len(s) < 2:
        return 0.0
    diffs = [abs(s[i] - s[i - 1]) for i in range(1, len(s))]
    return sum(diffs) / len(diffs)


def _progress_gain(buf):
    """Distance gained over the buffer window (meters)."""
    d = buf["dist"]
    if len(d) < 2:
        return 0.0
    return d[-1] - d[0]


# ---------------------------------------------------------------------------
# Band classifiers
# ---------------------------------------------------------------------------

def _speed_band(v):
    if v < 80:   return "LOW"
    if v < 140:  return "MID"
    return "HIGH"

def _forward_band(fwd):
    if fwd < 30:  return "CLOSE"
    if fwd < 80:  return "MID"
    return "FAR"

def _angle_state(ang_abs):
    if ang_abs < 0.025:  return "ALIGNED"
    if ang_abs < 0.080:  return "SMALL"
    return "LARGE"

def _tp_state(tp_abs):
    if tp_abs < 0.15:  return "CENTERED"
    if tp_abs < 0.35:  return "DRIFTING"
    return "WIDE"

def _slip_state(slip):
    if slip < 2.0:   return "STABLE"
    if slip < 3.5:   return "MODERATE"
    return "HIGH"

def _osc_level(osc):
    if osc < 0.02:  return "LOW"
    if osc < 0.04:  return "MED"
    return "HIGH"


# ---------------------------------------------------------------------------
# Memory context
# ---------------------------------------------------------------------------

def build_memory_context(scene, turn):
    """Query RaceMemory for negative-memory signals relevant to this scene."""
    try:
        from commentarysys import director
        mem = director.memory
    except Exception:
        return None

    corner_type = scene if scene in ("SHARP", "HAIRPIN", "UTURN") else turn
    error_cats = ("SLIP", "OFF_TRACK", "OVERSTEER", "UNDERSTEER", "LOCK_UP")
    recent_errors = sum(mem.corner_count(corner_type, cat) for cat in error_cats)
    bad_count = sum(
        1 for cat in error_cats
        if mem.last_quality(corner_type, cat) == "bad"
    )
    return {
        "recent_same_scene_errors": recent_errors,
        "session_slip_count": mem.session_count("SLIP"),
        "session_off_track_count": mem.session_count("OFF_TRACK"),
        "corner_repeat_bad": bad_count >= 2,
        "consecutive_clean_exits": mem.consecutive_clean_exits(),
    }


# ---------------------------------------------------------------------------
# Main builder
# ---------------------------------------------------------------------------

def build_scene_summary(c, S, scene, turn, direction, forward,
                        curve_abs, urgency, v_target, mode, recover,
                        memory_ctx=None):
    """
    Build a band-feature summary string for Granite LLM.
    Uses discrete labels (HIGH/MID/LOW etc.) rather than raw sensor values.
    """
    speedX  = float(S.get('speedX',   0.0))
    trackPos = float(S.get('trackPos', 0.0))
    angle    = float(S.get('angle',    0.0))

    # --- Stability metrics from rolling buffer ---
    buf = getattr(c, "_hist_buf", None)
    if buf and len(buf.get("slip", [])) > 0:
        slip_mean  = _safe_mean(buf["slip"])
        steer_osc  = _steer_oscillation(buf)
        brake_mean = _safe_mean(buf["brake"])
    else:
        slip_mean = steer_osc = brake_mean = 0.0

    # --- Band labels ---
    spd   = _speed_band(speedX)
    fwd_b = _forward_band(forward)
    ang_s = _angle_state(abs(angle))
    tp_s  = _tp_state(abs(trackPos))
    slip_s = _slip_state(slip_mean)
    osc_l  = _osc_level(steer_osc)
    braking = "YES" if brake_mean > 0.10 else "NO"

    # --- Line 1: Speed / Forward / Turn ---
    line1 = (
        f"[Speed] {spd}   "
        f"[Forward] {fwd_b}({forward:.0f}m)   "
        f"[Turn] {turn}   vt={v_target:.0f}"
    )

    # --- Line 2: Alignment state ---
    line2 = (
        f"[Align] angle={ang_s}   tp={tp_s}   braking={braking}"
    )

    # --- Line 3: Stability ---
    err = memory_ctx["recent_same_scene_errors"] if memory_ctx else 0
    line3 = (
        f"[Stability] slip={slip_s}   osc={osc_l}   err={err}"
    )

    # --- Line 4: Memory ---
    if memory_ctx:
        repeat = "YES" if memory_ctx["corner_repeat_bad"] else "NO"
        clean  = memory_ctx["consecutive_clean_exits"]
        line4 = f"[Memory] repeat_bad={repeat}   clean_exits={clean}"
    else:
        line4 = "[Memory] unavailable"

    return f"{line1}\n{line2}\n{line3}\n{line4}"
