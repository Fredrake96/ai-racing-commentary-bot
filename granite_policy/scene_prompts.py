"""
Scene prompt builder for Granite LLM.
System prompt is in Modelfile (cached). Per-request user message
carries discrete lever sets + forbidden rules + band-feature state.
"""

# ---------------------------------------------------------------------------
# Per-scene rules + FORBIDDEN (compact, sent with each request)
# ---------------------------------------------------------------------------

SCENE_RULES = {
    "SHARP": (
        "Mid/high-speed corner.\n"
        "AGGRESSIVE if forward=FAR & tp=CENTERED & slip=STABLE & err=0. "
        "CONSERVATIVE if forward=CLOSE or err>0.\n"
        "FORBIDDEN: turn_in_scale<0 unless angle=LARGE.\n"
        "FORBIDDEN: entry_speed_bias>+2 with brake_aggression=0."
    ),
    "HAIRPIN": (
        "Tight slow corner.\n"
        "trail>0 only if braking=YES & slip=STABLE. "
        "exit_throttle_bias>0 only if angle=ALIGNED.\n"
        "FORBIDDEN: exit_throttle_bias>0 when angle=LARGE.\n"
        "FORBIDDEN: trail_bias>0.03 when slip=HIGH."
    ),
    "UTURN": (
        "SURVIVAL. Under-aggression preferred.\n"
        "steer_cap=0.20 or 0.25 when tp=WIDE or err>0. "
        "safety_bias<0 always.\n"
        "FORBIDDEN: steer_cap>0.25 when tp=WIDE.\n"
        "FORBIDDEN: steer_cap>0.30 when err>0."
    ),
    "S_BEND": (
        "Smooth transitions.\n"
        "throttle_patience positive when slip=MODERATE/HIGH. transition_phase small.\n"
        "FORBIDDEN: smoothing>0.1+line_agg>0.04. smoothing<-0.1+line_agg<-0.04."
    ),
    "KINK": (
        "High-speed micro-deviation. PREFER no_adjustment.\n"
        "micro_lift=0.02 if braking=YES (max). |steer_rate_bias|<=0.08 if angle=ALIGNED.\n"
        "FORBIDDEN: micro_lift>0.02 when braking=YES.\n"
        "FORBIDDEN: |steer_rate_bias|>0.08 when angle=ALIGNED and tp=CENTERED."
    ),
    "EXIT_WINDOW": (
        "Corner opening, begin accel.\n"
        "exit_boost>0.05 needs osc=LOW. exit_boost<=0 if tp=WIDE or err>0.\n"
        "FORBIDDEN: exit_boost>0.08+traction_tol>0.05 when angle=LARGE."
    ),
}

# ---------------------------------------------------------------------------
# Per-scene lever discrete sets (sent with each request)
# ---------------------------------------------------------------------------

SCENE_LEVERS_TEXT = {
    "SHARP":       "entry_speed_bias∈{-4,-2,0,+2,+4}  brake_aggression∈{0,1,2}  turn_in_scale∈{-0.03,0.00,0.04,0.08,0.12}",
    "HAIRPIN":     "trail_bias∈{0.00,0.01,0.03,0.05}  exit_throttle_bias∈{-0.04,-0.02,0.00,+0.02}",
    "UTURN":       "safety_bias∈{-5,-3,-1,0}  exit_delay∈{-10,-5,0,+5,+10}",
    "S_BEND":      "steer_smoothing[-0.3,0.2] transition_phase[-0.08,0.08] throttle_patience[-0.08,0.1] line_aggression[-0.08,0.08]",
    "KINK":        "steer_rate_bias∈{0.00,-0.08,-0.15}  micro_lift∈{0.00,0.02,0.04}",
    "EXIT_WINDOW": "exit_boost[-0.05,0.15] traction_tol[-0.1,0.1] steer_unwind[-0.05,0.08]",
}


def build_scene_user_prompt(scene, state_summary):
    """Build user message: discrete lever sets + forbidden rules + band-feature state."""
    rules  = SCENE_RULES.get(scene, "Conservative defaults.")
    levers = SCENE_LEVERS_TEXT.get(scene, "")
    return (
        f"{scene}.\n"
        f"Levers: {levers}\n"
        f"Rules: {rules}\n"
        f"State:\n{state_summary}\n"
        f"Output JSON."
    )
