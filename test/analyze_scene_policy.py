"""
Ch9 — ScenePolicy Evaluation
==============================
Analyses scene_policy_logs to evaluate ScenePolicy's decision-making:

1. Scene coverage      — which scenes trigger LLM decisions, how often
2. Bias magnitude      — mean/p90 absolute bias per lever, proves non-trivial intervention
3. Aggression rate     — % of decisions that increase speed/risk vs conserve
4. Stability tracking  — does ScenePolicy respond correctly to instability?
   (slip=UNSTABLE / osc=HIGH should produce conservative biases, not aggressive)
5. Intervention rate   — % of calls that produce non-zero biases

Run from d:/torcs/:
    python test/analyze_scene_policy.py
"""
import os
import sys
import json
import glob
import re
import collections
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

LOG_DIR = os.path.join(os.path.dirname(__file__), "..", "scene_policy_logs")
V14_PREFIX = "session_20260413"

# Levers whose positive value = more aggressive / faster
AGGRESSION_LEVERS = {
    "entry_speed_bias",   # SHARP: positive = faster entry
    "exit_boost",         # EXIT_WINDOW: positive = earlier throttle
    "traction_tol",       # EXIT_WINDOW: positive = allow more slip
    "exit_throttle_bias", # HAIRPIN: positive = more throttle on exit
    "line_aggression",    # S_BEND: positive = tighter line
}
# Levers whose positive value = more conservative / safer
SAFETY_LEVERS = {
    "safety_bias",        # UTURN: negative = slower (range [-10,0])
    "brake_aggression",   # SHARP: higher = braking harder
}


def load_scene_logs(clean_only=True):
    entries = []
    for path in sorted(glob.glob(os.path.join(LOG_DIR, "*.jsonl"))):
        if clean_only and not os.path.basename(path).startswith(V14_PREFIX):
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return entries


def extract_stability(state_summary):
    """Parse slip and osc bands from state_summary string."""
    slip = re.search(r"slip=(\w+)", state_summary)
    osc  = re.search(r"osc=(\w+)", state_summary)
    err  = re.search(r"err=(\d+)", state_summary)
    repeat = "repeat_bad=YES" in state_summary
    return {
        "slip": slip.group(1) if slip else "?",
        "osc": osc.group(1) if osc else "?",
        "err": int(err.group(1)) if err else 0,
        "repeat_bad": repeat,
    }


def is_aggressive(biases):
    for k, v in biases.items():
        if k in AGGRESSION_LEVERS and v > 0:
            return True
        if k == "safety_bias" and v == 0:  # UTURN: choosing not to slow = aggressive
            return True
    return False


def is_conservative(biases):
    for k, v in biases.items():
        if k in SAFETY_LEVERS and v > 0:
            return True
        if k == "safety_bias" and v < 0:
            return True
        if k in AGGRESSION_LEVERS and v < 0:
            return True
    return False


def main():
    entries = load_scene_logs(clean_only=True)
    if not entries:
        print("No v14.1 scene_policy_logs found. Run a session first.")
        return

    print(f"Total ScenePolicy decisions: {len(entries)}")
    print()

    # --- 1. Scene coverage ---
    scene_counts = collections.Counter(e["scene"] for e in entries)
    print("── Scene coverage " + "─" * 40)
    for scene, count in scene_counts.most_common():
        bar = "█" * (count * 30 // max(scene_counts.values()))
        print(f"  {scene:<14} {count:>4}  {bar}")
    print()

    # --- 2. Bias magnitude per lever ---
    lever_vals = collections.defaultdict(list)
    for e in entries:
        for lever, val in e.get("biases", {}).items():
            lever_vals[lever].append(abs(float(val)))

    print("── Bias magnitude (absolute value) " + "─" * 23)
    h = f"  {'Lever':<24} {'N':>4}  {'mean':>7}  {'p50':>7}  {'p90':>7}  {'non-zero%':>9}"
    print(h)
    print("  " + "-" * (len(h) - 2))
    for lever, vals in sorted(lever_vals.items()):
        arr = np.array(vals)
        nonzero = 100 * (arr > 0).sum() / len(arr)
        print(f"  {lever:<24} {len(arr):>4}  {arr.mean():>7.3f}  "
              f"{np.percentile(arr,50):>7.3f}  {np.percentile(arr,90):>7.3f}  "
              f"{nonzero:>8.1f}%")
    print()

    # --- 3. Intervention rate ---
    nonzero_decisions = sum(1 for e in entries if any(v != 0 for v in e.get("biases", {}).values()))
    print(f"── Intervention rate " + "─" * 38)
    print(f"  Non-zero bias decisions: {nonzero_decisions}/{len(entries)} = "
          f"{100*nonzero_decisions/len(entries):.1f}%")
    print()

    # --- 4. Aggression vs conservatism ---
    agg   = [e for e in entries if is_aggressive(e.get("biases", {}))]
    cons  = [e for e in entries if is_conservative(e.get("biases", {}))]
    mixed = [e for e in entries if is_aggressive(e.get("biases", {})) and is_conservative(e.get("biases", {}))]
    neut  = [e for e in entries if not is_aggressive(e.get("biases", {})) and not is_conservative(e.get("biases", {}))]
    print("-- Decision style " + "-" * 40)
    print(f"  Aggressive only:  {len(agg)-len(mixed):>4} / {len(entries)}  ({100*(len(agg)-len(mixed))/len(entries):.1f}%)")
    print(f"  Conservative only:{len(cons)-len(mixed):>4} / {len(entries)}  ({100*(len(cons)-len(mixed))/len(entries):.1f}%)")
    print(f"  Mixed (both):     {len(mixed):>4} / {len(entries)}  ({100*len(mixed)/len(entries):.1f}%)")
    print(f"  Neutral (none):   {len(neut):>4} / {len(entries)}  ({100*len(neut)/len(entries):.1f}%)")
    print()

    # --- 5. Stability-correctness: unstable → should be conservative ---
    unstable = [e for e in entries
                if extract_stability(e.get("state_summary",""))["slip"] == "UNSTABLE"
                or extract_stability(e.get("state_summary",""))["osc"] == "HIGH"
                or extract_stability(e.get("state_summary",""))["err"] > 0
                or extract_stability(e.get("state_summary",""))["repeat_bad"]]
    stable   = [e for e in entries if e not in unstable]

    if unstable:
        u_cons = sum(1 for e in unstable if is_conservative(e.get("biases", {})))
        u_agg  = sum(1 for e in unstable if is_aggressive(e.get("biases", {})))
        s_agg  = sum(1 for e in stable   if is_aggressive(e.get("biases", {})))
        print("── Stability-awareness " + "─" * 35)
        print(f"  Unstable situations (N={len(unstable)}):")
        print(f"    → Conservative decisions: {u_cons}/{len(unstable)} = "
              f"{100*u_cons/len(unstable):.1f}%")
        print(f"    → Aggressive decisions:   {u_agg}/{len(unstable)} = "
              f"{100*u_agg/len(unstable):.1f}%")
        if stable:
            print(f"  Stable situations (N={len(stable)}):")
            print(f"    → Aggressive decisions:   {s_agg}/{len(stable)} = "
                  f"{100*s_agg/len(stable):.1f}%")
        if len(unstable) > 0 and len(stable) > 0:
            correct = (u_cons / len(unstable)) > (u_agg / len(unstable))
            result = "PASS" if correct else "FAIL"
            print(f"  Stability-awareness: {result} "
                  f"(conservative rate {'>' if correct else '<='} aggressive rate when unstable)")
        print()

    # --- 6. Top reason codes ---
    reasons = collections.Counter(e.get("reason_code","").lower() for e in entries)
    print("── Top reason patterns " + "─" * 35)
    for r, n in reasons.most_common(8):
        print(f"  {n:>3}x  {r[:70]}")


if __name__ == "__main__":
    main()
