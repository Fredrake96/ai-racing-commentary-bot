_UPHILL_ZV   =  1.5
_DOWNHILL_ZV = -1.5

# Sensor curvature pairs (kept in sync with torcs_jm_par.py)
_CURV_PAIRS = [
    (0, 18, 0.20),   # ±45°
    (1, 17, 0.30),   # ±19°
    (2, 16, 0.30),   # ±12°
    (3, 15, 0.20),   # ±7°
]
_TRACKPOS_BIAS_K = 0.35


def _estimate_curvature(track, trackPos):
    """Estimate corner curvature from left/right sensor asymmetry (stateless)."""
    num, den = 0.0, 0.0
    for Li, Ri, w in _CURV_PAIRS:
        L, R = float(track[Li]), float(track[Ri])
        pair_sum = L + R
        if pair_sum > 2.0:
            num += w * (L - R) / pair_sum
            den += w
    if den < 0.1:
        return 0.0, 0.0
    raw = num / den
    raw -= _TRACKPOS_BIAS_K * trackPos
    return raw, abs(raw)


def _classify_turn(curv_a, fwd):
    """Infer corner type from absolute curvature and forward visibility."""
    if fwd < 30:
        return "UTURN"
    elif fwd < 50 and curv_a > 0.35:
        return "HAIRPIN"
    elif fwd < 70 and curv_a > 0.25:
        return "UTURN"
    elif curv_a < 0.05 and fwd > 140:
        return "STRAIGHT"
    elif curv_a < 0.12:
        return "GENTLE"
    elif curv_a < 0.25:
        return "SHARP"
    else:
        return "UTURN"


def _classify_segment_v2(S):
    """Enhanced terrain classification — returns a dict with width/curvature/distance."""
    track = S.get('track', [100] * 19)
    tp = float(S.get('trackPos', 0.0))

    curv_s, curv_a = _estimate_curvature(track, tp)
    fwd = min(float(track[i]) for i in range(7, 12))

    turn = _classify_turn(curv_a, fwd)
    direction = "LEFT" if curv_s > 0.03 else ("RIGHT" if curv_s < -0.03 else "NONE")

    vz = float(S.get('speedZ', 0.0))
    slope = "UPHILL" if vz > _UPHILL_ZV else ("DOWNHILL" if vz < _DOWNHILL_ZV else "FLAT")

    # Track width estimate (sensor 0=left~90°, 18=right~90°)
    est_width = float(track[0]) + float(track[18])
    est_width = max(5.0, min(est_width, 40.0))
    width_class = "NARROW" if est_width < 10 else ("WIDE" if est_width > 20 else "NORMAL")

    # Distance from start
    dist_from_start = float(S.get('distFromStart', 0.0))

    return {
        "turn": turn,
        "direction": direction,
        "slope": slope,
        "fwd": fwd,
        "curvature": round(curv_a, 3),
        "est_width": round(est_width, 1),
        "width_class": width_class,
        "dist_from_start": round(dist_from_start, 1),
    }


def _classify_segment(S):
    """Backward-compatibility wrapper — returns (turn, direction, slope, fwd) tuple."""
    info = _classify_segment_v2(S)
    return info["turn"], info["direction"], info["slope"], info["fwd"]
