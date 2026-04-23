_PRIORITY = {
    "CONTACT": 1, "OFF_TRACK": 1,
    "SLIP": 2, "EDGE_SAVE": 2, "OVERTAKE": 2, "WHEEL_TO_WHEEL": 2,
    "LOCK_UP": 2, "OVERSTEER": 2,
    # Severity-tiered priorities
    "SLIP_LOW": 6, "SLIP_MED": 4, "SLIP_HIGH": 2,
    "LOCK_UP_LOW": 5, "LOCK_UP_MED": 3, "LOCK_UP_HIGH": 2,
    "EDGE_SAVE_LOW": 6, "EDGE_SAVE_MED": 4, "EDGE_SAVE_HIGH": 2,
    "BRAKE_hard": 3, "ACCEL_hard": 3, "ACCEL_top_speed": 3,
    "LAUNCH": 3, "PERSONAL_BEST": 3,
    "UNDERSTEER": 3, "LATE_BRAKING": 3, "AIRBORNE": 3,
    "POSITION_GAINED": 3, "FUEL_CRITICAL": 3, "WHEELSPIN_LAUNCH": 3,
    "CORNER_fast": 4, "CORNER_tight": 4,
    "CHICANE": 4, "BLIND_CREST": 4, "POSITION_LOST": 4, "FUEL_LOW": 4,
    "BRAKE_mild": 5, "BRAKE_trail": 5,
    "CORNER_entry": 5, "CORNER_mid": 5, "CORNER_exit": 5,
    "ACCEL_mild": 5, "STRAIGHT": 5,
    "LAP_COMPLETE": 5, "CHASING": 5, "RECOVERY": 5,
    "APEX_PERFECT": 5, "APEX_MISSED": 5, "FIGHTING_WHEEL": 5,
    "DOWNSHIFTS": 6, "UPSHIFTS": 6, "GRIP_WARNING": 6,
    "SMOOTH_STEERING": 6, "LIFT_AND_COAST": 6,
    "MISTAKE_first": 5, "MISTAKE_repeat": 4,
    "BETTER_THAN_LAST": 5, "WORSE_THAN_LAST": 5,
    "CLEAN_STREAK": 5, "SESSION_SLIP_HIGH": 6,
    # v8: aggregation + narrative
    "SLIP_AGG": 5, "LOCK_UP_AGG": 5, "EDGE_SAVE_AGG": 5,
    "UNDERSTEER_AGG": 5, "OFF_TRACK_AGG": 5,
    "LAP_TREND_IMPROVING": 5, "LAP_TREND_DEGRADING": 5, "STYLE_COMMENT": 6,
    # v13: window-level summary
    "WINDOW_SUMMARY": 5,
    "IDLE": 8,
}

_BAD_EVENTS = {"SLIP", "OFF_TRACK", "CONTACT", "EDGE_SAVE"}
_GOOD_EVENTS = {"CORNER_exit", "ACCEL_hard", "RECOVERY", "BRAKE_trail", "OVERTAKE"}


def _event_quality(category):
    if category in _BAD_EVENTS:
        return "bad"
    if category in _GOOD_EVENTS:
        return "good"
    return "neutral"


# ---- v11: three-layer director architecture constants ----

_URGENT = {"SLIP", "OFF_TRACK", "CONTACT", "EDGE_SAVE", "LOCK_UP", "OVERSTEER"}

_AGG_MAP = {
    "SLIP": "SLIP_AGG", "LOCK_UP": "LOCK_UP_AGG",
    "EDGE_SAVE": "EDGE_SAVE_AGG", "UNDERSTEER": "UNDERSTEER_AGG",
    "OFF_TRACK": "OFF_TRACK_AGG",
}

_SUPPRESSION = {
    "LOCK_UP": {"BRAKE_hard", "BRAKE_mild", "BRAKE_trail"},
    "OVERSTEER": {"SLIP"},
    "OFF_TRACK": {"EDGE_SAVE"},
    "OVERTAKE": {"CHASING"},
    "CONTACT": {"EDGE_SAVE", "OFF_TRACK"},
    "AIRBORNE": {"BLIND_CREST"},
    "PERSONAL_BEST": {"LAP_COMPLETE"},
}

_SCENE_MODIFIERS = {"CHICANE", "BLIND_CREST"}

_FOCUS_MAP = {
    "battles": {"CHASING", "WHEEL_TO_WHEEL", "OVERTAKE", "POSITION_GAINED", "POSITION_LOST"},
    "mistakes": {"SLIP", "OFF_TRACK", "CONTACT", "LOCK_UP", "OVERSTEER", "UNDERSTEER", "EDGE_SAVE"},
    "speed": {"ACCEL_hard", "ACCEL_top_speed", "CORNER_fast", "LAUNCH", "PERSONAL_BEST", "LATE_BRAKING"},
}

_SEVERITY_MULT = {"HIGH": 1.5, "MED": 1.0, "LOW": 0.7}

# ---- v12: scene-aware scoring ----

_RISK_AMPLIFIED = {
    "BRAKE_hard", "LOCK_UP", "OVERSTEER", "SLIP", "UNDERSTEER",
    "OFF_TRACK", "EDGE_SAVE", "CONTACT", "LATE_BRAKING",
}

_RISK_DAMPENED = {
    "BRAKE_mild", "ACCEL_mild", "STRAIGHT", "CORNER_mid",
    "CORNER_entry", "CORNER_exit",
}


def compute_score(category, severity, cat_times, now):
    """Candidate scoring (v11 fallback)"""
    base = 9 - _PRIORITY.get(category, 7)
    base *= _SEVERITY_MULT.get(severity, 1.0)
    if now - cat_times.get(category, 0.0) < 15.0:
        base *= 0.6
    return round(base, 3)


def compute_score_v2(category, severity, cat_times, now,
                     scene, last_spoken_scene_type=""):
    """v12 scene-aware scoring: base + severity + recency + risk + novelty"""
    base = 9 - _PRIORITY.get(category, 7)
    base *= _SEVERITY_MULT.get(severity, 1.0)

    # Recent same-category penalty
    if now - cat_times.get(category, 0.0) < 15.0:
        base *= 0.6

    # Scene risk amplification / suppression
    if category in _RISK_AMPLIFIED:
        base *= (1.0 + scene.risk * 0.5)
    elif category in _RISK_DAMPENED:
        base *= (1.0 - scene.risk * 0.3)

    # Scene novelty bonus
    if scene.segment_type != last_spoken_scene_type:
        base *= 1.15

    return round(base, 3)
