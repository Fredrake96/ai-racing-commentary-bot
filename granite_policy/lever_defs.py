"""
Scene lever definitions and validation utilities.
Each scene has a fixed set of named levers with [lo, hi] ranges.
Discrete sets noted in comments — LLM should pick from those values only.
"""

SCENE_LEVERS = {
    "SHARP": [
        ("entry_speed_bias", -8.0,  12.0),  # discrete: {-8,-4,0,+4,+8,+12} km/h
        ("brake_aggression",  0.0,   4.0),  # discrete: {0, 1, 2, 3, 4}
        ("turn_in_scale",    -0.06,  0.24), # discrete: {-0.06,0.00,0.08,0.16,0.24}
    ],
    "HAIRPIN": [
        ("trail_bias",         0.00, 0.10),  # discrete: {0.00, 0.03, 0.06, 0.10}
        ("exit_throttle_bias",-0.08, 0.04),  # discrete: {-0.08,-0.04, 0.00, +0.04}
    ],
    "UTURN": [
        ("safety_bias", -10.0,  0.0),  # discrete: {-10,-6,-3,0} km/h bias on v_target
        ("exit_delay",  -20.0, 20.0),  # discrete: {-20,-10,0,+10,+20} m bias on exit threshold
    ],
    "S_BEND": [
        ("steer_smoothing",   -0.50,  0.40),
        ("transition_phase",  -0.15,  0.15),
        ("throttle_patience", -0.15,  0.20),
        ("line_aggression",   -0.15,  0.15),
    ],
    "KINK": [
        ("steer_rate_bias", -0.25, 0.00),  # discrete: {0.00, -0.12, -0.25}
        ("micro_lift",       0.00, 0.08),  # discrete: {0.00, 0.04, 0.08}
    ],
    "EXIT_WINDOW": [
        ("exit_boost",    -0.10,  0.30),
        ("traction_tol",  -0.20,  0.20),
        ("steer_unwind",  -0.10,  0.16),
    ],
}

SCENE_NAMES = tuple(SCENE_LEVERS.keys())


def validate_and_clamp(scene, raw_biases):
    """
    Filter unknown keys and clamp values to [lo, hi].
    Missing levers are not added (downstream uses .get(key, 0.0)).
    """
    levers = SCENE_LEVERS.get(scene, [])
    valid = {name: (lo, hi) for name, lo, hi in levers}
    result = {}
    for name, val in raw_biases.items():
        if name in valid:
            lo, hi = valid[name]
            result[name] = max(lo, min(hi, float(val)))
    return result


def enforce_constraints(scene, biases):
    """Programmatic safety net for forbidden lever combinations."""
    if scene == "SHARP":
        # speed bias > 0 with no extra braking is reckless
        if biases.get("entry_speed_bias", 0) > 0 and biases.get("brake_aggression", 0) == 0:
            biases["entry_speed_bias"] = 0.0
        # large speed + large turn_in is reckless
        if biases.get("entry_speed_bias", 0) > 0 and biases.get("turn_in_scale", 0) > 0.16:
            biases["turn_in_scale"] = 0.16
    elif scene == "UTURN":
        # safety_bias > 0 is not allowed
        if biases.get("safety_bias", 0) > 0:
            biases["safety_bias"] = 0.0
    elif scene == "HAIRPIN":
        # trail + exit throttle simultaneously when still turning
        if biases.get("trail_bias", 0) > 0 and biases.get("exit_throttle_bias", 0) > 0:
            biases["exit_throttle_bias"] = 0.0
    elif scene == "S_BEND":
        # contradictory: smooth steering + aggressive line
        if biases.get("steer_smoothing", 0) > 0.2 and biases.get("line_aggression", 0) > 0.08:
            biases["line_aggression"] = 0.08
    elif scene == "EXIT_WINDOW":
        # large exit_boost + large traction_tol together
        if biases.get("exit_boost", 0) > 0.18 and biases.get("traction_tol", 0) > 0.10:
            biases["traction_tol"] = 0.10
    return biases


def lever_descriptions(scene):
    """Return lever info list for prompt construction."""
    levers = SCENE_LEVERS.get(scene, [])
    return [{"name": n, "min": lo, "max": hi} for n, lo, hi in levers]
