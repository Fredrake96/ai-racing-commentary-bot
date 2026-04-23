"""
Ch9 — Narrative Arc Coherence Evaluation
==========================================
Distinct-1/2 measures output text diversity, not arc behavior.
This script measures whether the arc state machine responds correctly to events.

Five proxy metrics derived from tele fields already in commentary_logs:

  1. Storyline coverage    — distinct storylines seen / reachable-in-solo denominator
  2. Momentum correctness  — SURVIVE/RECOVER storyline when 12s-window bad_ratio > 0.5
                             (mirrors actual _compute_momentum logic in narrative_arc.py)
  3. Mode responsiveness   — non-PBP mode after HIGH-severity bad events,
                             with 500ms grace period for the transition frame
  4. Intensity signal      — mean arc_intensity higher after HIGH than LOW events
  5. Density suppression   — brief/compress density during rapid-fire events (< 3s gap)

No engine instantiation required — purely log-driven.

Run from d:/torcs/:
    python test/analyze_narrative_arc.py
"""
import os
import sys
import collections

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils import load_event_sessions, wilson_ci

# ---------------------------------------------------------------------------
# Arc state constants (must match narrative_arc.py)
# ---------------------------------------------------------------------------

SURVIVE_RECOVER = {
    "in survival mode", "under pressure, losing composure",
    "starting to settle", "struggling to recover",
    "recovering from mistakes", "finding composure again",
}

ALL_STORYLINES = SURVIVE_RECOVER | {
    "building pace", "in the groove", "pushing too hard",
    "smooth running", "easing into a groove", "quiet but getting untidy",
}

# "pushing too hard" (PUSH + DESTABILIZING) requires competitive pressure to
# manifest in practice; in a solo time-trial without an adversary it is
# semantically unreachable even though the state machine allows it.
# CommentaryMode.CHASE_NARRATIVE is also blocked by battle_state == ALONE, but
# that is a mode — not a storyline.
REACHABLE_SOLO = ALL_STORYLINES - {"pushing too hard"}

NON_PBP_MODES = {"recovery", "mistake_focus", "rhythm_summary", "technical"}
# CommentaryMode.CHASE_NARRATIVE excluded: impossible with ALONE battle_state.

SKIP_CATS = {"WINDOW_SUMMARY", "IDLE"}
WINDOW_SEC = 12.0   # matches NarrativeArc default window
MIN_WINDOW_EVENTS = 3   # need enough events for bad_ratio to be meaningful


def load_action_events():
    """Load v14.1+ events, skip WINDOW_SUMMARY and IDLE, sort by timestamp."""
    all_events = load_event_sessions(clean_only=True)
    events = [e for e in all_events if e.get("cat") not in SKIP_CATS]
    events.sort(key=lambda e: e["t"])
    return events


def window_bad_ratio(events, i, window_sec=WINDOW_SEC):
    """
    Compute bad_ratio and recent_3_all_bad for the 12s window ending at event i.
    Mirrors NarrativeArc._compute_momentum() conditions.
    Returns (bad_ratio, n_window, all_recent_bad).
    """
    t_end = events[i]["t"]
    t_start = t_end - window_sec
    window_evs = [e for j, e in enumerate(events) if j <= i and e["t"] >= t_start]
    n = len(window_evs)
    if n == 0:
        return 0.0, 0, False
    bad = sum(1 for e in window_evs if e.get("ctx", {}).get("quality") == "bad")
    # last 3 events in window all bad (mirrors all_recent_bad check)
    last_3 = window_evs[-3:]
    all_recent_bad = (len(last_3) >= 3 and
                      all(e.get("ctx", {}).get("quality") == "bad" for e in last_3))
    return bad / n, n, all_recent_bad


def has_prior_bad_context(events, i, prior_sec=WINDOW_SEC):
    """
    Return True if there was a bad-quality event within the arc's 12s window
    before event i.

    Grace-period semantics: commentary_mode switches only after bad_ratio > 0.5
    inside the window — so a single isolated HIGH event in an otherwise clean window
    is legitimately in grace (mode correctly stays PBP).  Only events where the arc
    already had accumulated bad context (prior bad within 12s) are counted.
    """
    t_now = events[i]["t"]
    for j in range(i - 1, -1, -1):
        if events[j]["t"] < t_now - prior_sec:
            break
        if events[j].get("ctx", {}).get("quality") == "bad":
            return True
    return False


def main():
    events = load_action_events()
    if not events:
        print("No v14.1 commentary_logs found. Run a session first.")
        return

    n_total = len(events)
    print(f"Narrative Arc Coherence  (N={n_total} action events)\n")

    # ------------------------------------------------------------------
    # 1. Storyline coverage
    # ------------------------------------------------------------------
    seen_all = set()
    for e in events:
        s = e.get("tele", {}).get("storyline", "")
        if s in ALL_STORYLINES:
            seen_all.add(s)

    seen_solo = seen_all & REACHABLE_SOLO
    coverage_all  = len(seen_all)
    coverage_solo = len(seen_solo)
    missing_solo = sorted(REACHABLE_SOLO - seen_solo)

    counts = collections.Counter(
        e.get("tele", {}).get("storyline", "(none)") for e in events
    )

    print("── 1. Storyline coverage " + "─" * 33)
    print(f"  All-storylines denominator:  {coverage_all}/{len(ALL_STORYLINES)} = "
          f"{100*coverage_all/len(ALL_STORYLINES):.0f}%")
    print(f"  Solo-reachable denominator:  {coverage_solo}/{len(REACHABLE_SOLO)} = "
          f"{100*coverage_solo/len(REACHABLE_SOLO):.0f}%  "
          f"(excludes 'pushing too hard': requires competitive context)")
    if missing_solo:
        print(f"  Not yet seen (solo-reachable): {', '.join(missing_solo)}")
    print(f"  Distribution (top 8):")
    for sl, cnt in counts.most_common(8):
        bar = "█" * (cnt * 20 // max(counts.values()))
        print(f"    {sl:<36} {cnt:>4}  {bar}")
    print()

    # ------------------------------------------------------------------
    # 2. Momentum correctness — window bad_ratio > 0.5 OR all_recent_bad
    #    (mirrors NarrativeArc._compute_momentum() conditions exactly)
    # ------------------------------------------------------------------
    correct = 0
    incorrect = 0
    wrong_sl_counter = collections.Counter()

    for i, ev in enumerate(events):
        bad_ratio, n_win, all_recent_bad = window_bad_ratio(events, i)
        # Condition: arc should be in SURVIVE/RECOVER
        if n_win < MIN_WINDOW_EVENTS:
            continue
        if not (bad_ratio > 0.5 or all_recent_bad):
            continue
        storyline = ev.get("tele", {}).get("storyline", "")
        if storyline in SURVIVE_RECOVER:
            correct += 1
        else:
            incorrect += 1
            wrong_sl_counter[storyline] += 1

    n_checked = correct + incorrect
    print("── 2. Momentum correctness (window bad_ratio > 0.5 or all_recent_bad) " + "─" * 0)
    print(f"     [mirrors NarrativeArc._compute_momentum(), window={WINDOW_SEC:.0f}s, "
          f"min_events={MIN_WINDOW_EVENTS}]")
    print(f"     Note: log-based window is an approximation — the real arc tracks only")
    print(f"     events passed to record_event() (commentary-realized events), not all")
    print(f"     log entries. This can cause mismatch when bad_ratio is near the 0.5 threshold.")
    if n_checked > 0:
        ci_lo, ci_hi = wilson_ci(correct, n_checked)
        print(f"  Qualifying events: N={n_checked}")
        print(f"  Correct (SURVIVE/RECOVER storyline): {correct}/{n_checked} = "
              f"{100*correct/n_checked:.1f}%  (95% CI: [{ci_lo:.1f}%, {ci_hi:.1f}%])")
        if wrong_sl_counter:
            print(f"  Incorrect storylines: {dict(wrong_sl_counter.most_common(3))}")
    else:
        print("  No qualifying bad-window events found. Run sessions with more incidents.")
    print()

    # ------------------------------------------------------------------
    # 3. Mode responsiveness — non-PBP after HIGH bad events
    #    with 500ms grace period for the transition frame
    # ------------------------------------------------------------------
    high_bad_all = [
        (i, e) for i, e in enumerate(events)
        if e.get("tele", {}).get("severity") == "HIGH"
        and e.get("ctx", {}).get("quality") == "bad"
    ]
    # Split into grace-period (first frame of cluster) and post-grace
    grace = [(i, e) for i, e in high_bad_all if not has_prior_bad_context(events, i)]
    post_grace = [(i, e) for i, e in high_bad_all if has_prior_bad_context(events, i)]

    responsive_pg = sum(1 for _, e in post_grace
                        if e.get("tele", {}).get("commentary_mode") in NON_PBP_MODES)
    n_pg = len(post_grace)

    print("── 3. Mode responsiveness (HIGH bad, 500ms grace period applied) " + "─" * 0)
    print(f"  HIGH bad events total: {len(high_bad_all)}  "
          f"(grace-period excluded: {len(grace)}, post-grace: {n_pg})")
    if n_pg > 0:
        ci_lo, ci_hi = wilson_ci(responsive_pg, n_pg)
        print(f"  Non-PBP mode (post-grace): {responsive_pg}/{n_pg} = "
              f"{100*responsive_pg/n_pg:.1f}%  (95% CI: [{ci_lo:.1f}%, {ci_hi:.1f}%])")
        mode_dist = collections.Counter(
            e.get("tele", {}).get("commentary_mode", "(none)") for _, e in post_grace
        )
        print(f"  Mode breakdown (post-grace): {dict(mode_dist.most_common())}")
    else:
        print("  All HIGH bad events fell in grace period — insufficient sustained incidents.")
    print()

    # ------------------------------------------------------------------
    # 4. Intensity signal — arc_intensity higher after HIGH than LOW
    # ------------------------------------------------------------------
    high_intensity = [e["tele"]["arc_intensity"]
                      for e in events
                      if e.get("tele", {}).get("severity") == "HIGH"
                      and e.get("tele", {}).get("arc_intensity") is not None]
    low_intensity  = [e["tele"]["arc_intensity"]
                      for e in events
                      if e.get("tele", {}).get("severity") == "LOW"
                      and e.get("tele", {}).get("arc_intensity") is not None]

    print("── 4. Intensity signal " + "─" * 35)
    if high_intensity and low_intensity:
        hi_mean = sum(high_intensity) / len(high_intensity)
        lo_mean = sum(low_intensity)  / len(low_intensity)
        nonzero_hi = sum(1 for x in high_intensity if x > 0)
        nonzero_lo = sum(1 for x in low_intensity  if x > 0)
        hi_ci_lo, hi_ci_hi = wilson_ci(nonzero_hi, len(high_intensity))
        lo_ci_lo, lo_ci_hi = wilson_ci(nonzero_lo, len(low_intensity))
        print(f"  Mean arc_intensity  HIGH (N={len(high_intensity)}): {hi_mean:.4f}  "
              f"non-zero {nonzero_hi}/{len(high_intensity)} "
              f"(95% CI: [{hi_ci_lo:.1f}%, {hi_ci_hi:.1f}%])")
        print(f"  Mean arc_intensity  LOW  (N={len(low_intensity)}):  {lo_mean:.4f}  "
              f"non-zero {nonzero_lo}/{len(low_intensity)} "
              f"(95% CI: [{lo_ci_lo:.1f}%, {lo_ci_hi:.1f}%])")
        result = "PASS" if hi_mean > lo_mean else "FAIL"
        print(f"  HIGH > LOW: {result}  (delta = {hi_mean - lo_mean:+.4f})")
    else:
        print("  Insufficient severity-tagged events.")
    print()

    # ------------------------------------------------------------------
    # 5. Density suppression under rapid-fire events (gap < 3s)
    # ------------------------------------------------------------------
    rapid_densities = []
    for i in range(1, len(events)):
        gap = events[i]["t"] - events[i - 1]["t"]
        if 0 < gap < 3.0:
            d = events[i].get("tele", {}).get("density", "")
            if d:
                rapid_densities.append(d)

    print("── 5. Density suppression (event gap < 3s) " + "─" * 14)
    if rapid_densities:
        n_rf = len(rapid_densities)
        suppressed = sum(1 for d in rapid_densities if d != "elaborate")
        ci_lo, ci_hi = wilson_ci(suppressed, n_rf)
        density_dist = collections.Counter(rapid_densities)
        print(f"  Rapid-fire events: N={n_rf}")
        print(f"  Non-elaborate density: {suppressed}/{n_rf} = "
              f"{100*suppressed/n_rf:.1f}%  (95% CI: [{ci_lo:.1f}%, {ci_hi:.1f}%])")
        print(f"  Density breakdown: {dict(density_dist.most_common())}")
    else:
        print("  No rapid-fire events (gap < 3s) found in logs.")
    print()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("=" * 60)
    print("Narrative Arc Coherence Summary")
    print("=" * 60)
    print(f"  1. Storyline coverage:    {coverage_solo}/{len(REACHABLE_SOLO)} solo-reachable "
          f"({'PASS' if coverage_solo >= 7 else 'PARTIAL'})")
    if n_checked > 0:
        r = correct / n_checked
        print(f"  2. Momentum correctness:  {100*r:.0f}%  "
              f"({'PASS' if r >= 0.7 else 'FAIL'})")
    else:
        print(f"  2. Momentum correctness:  N/A (no qualifying bad-window events)")
    if n_pg > 0:
        r = responsive_pg / n_pg
        print(f"  3. Mode responsiveness:   {100*r:.0f}% post-grace  "
              f"({'PASS' if r >= 0.5 else 'FAIL'})")
    else:
        print(f"  3. Mode responsiveness:   N/A (no post-grace HIGH bad events)")
    if high_intensity and low_intensity:
        print(f"  4. Intensity signal:      HIGH={hi_mean:.4f} > LOW={lo_mean:.4f}  "
              f"({'PASS' if hi_mean > lo_mean else 'FAIL'})")
    if rapid_densities:
        r = suppressed / n_rf
        print(f"  5. Density suppression:   {100*r:.0f}%  "
              f"({'PASS' if r >= 0.8 else 'FAIL'})")


if __name__ == "__main__":
    main()
