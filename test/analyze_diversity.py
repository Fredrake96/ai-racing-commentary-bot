"""
Ch9 — Commentary Diversity Analysis
=====================================
Computes Distinct-1 and Distinct-2 for:
  1. All LLM-generated lines (from commentary_llm_logs)
  2. All template-rendered lines (re-rendered offline from commentary_logs)

Reports per-category breakdown and overall comparison.

Run from d:/torcs/:
    python test/analyze_diversity.py
"""
import os
import sys
import collections

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from utils import load_llm_sessions, load_event_sessions, distinct_n


URGENT = {"SLIP", "OFF_TRACK", "CONTACT", "EDGE_SAVE", "LOCK_UP", "OVERSTEER"}


def extract_template_lines():
    """Replay event log through engine (no LLM) and collect rendered lines."""
    from gym_torcs.commentarysys.config import CommentaryConfig
    from gym_torcs.commentarysys.engine import AICommentaryEngine
    import io

    cfg = CommentaryConfig()
    cfg.llm_enabled = False
    cfg.window_llm_enabled = False
    cfg.enable_log = False

    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        engine = AICommentaryEngine(config=cfg)
    finally:
        sys.stdout = old

    engine._stop_flag = True

    events = load_event_sessions()
    events = [e for e in events if e["cat"] != "WINDOW_SUMMARY"]
    events.sort(key=lambda x: x["t"])

    lines = []
    cats = []
    for ev in events:
        line = engine._render(ev["cat"], ev.get("tele", {}), ev.get("ctx", {}))
        if line:
            lines.append(line)
            cats.append(ev["cat"])
    return lines, cats


def breakdown_by_category(lines, cats, label):
    """Print per-category distinct-2 for the most common categories."""
    cat_lines = collections.defaultdict(list)
    for l, c in zip(lines, cats):
        cat_lines[c].append(l)

    top = sorted(cat_lines.items(), key=lambda x: -len(x[1]))[:8]
    print(f"\n  Per-category D-2 ({label}):")
    for cat, ls in top:
        print(f"    {cat:<22} n={len(ls):>4}  D-2={distinct_n(ls, 2):.4f}")


def main():
    print("Loading logs...")
    llm_entries = load_llm_sessions()
    llm_lines = [e["generated_line"] for e in llm_entries if e.get("generated_line")]
    llm_cats = [e["category"] for e in llm_entries if e.get("generated_line")]

    print(f"  LLM lines: {len(llm_lines)}")

    print("Re-rendering template lines (no LLM)...")
    tmpl_lines, tmpl_cats = extract_template_lines()
    print(f"  Template lines: {len(tmpl_lines)}")

    print()
    print("=" * 52)
    print(f"{'Source':<20} {'N':>5}  {'D-1':>7}  {'D-2':>7}")
    print("-" * 52)
    print(f"{'Template path':<20} {len(tmpl_lines):>5}  "
          f"{distinct_n(tmpl_lines, 1):>7.4f}  {distinct_n(tmpl_lines, 2):>7.4f}")
    print(f"{'LLM path':<20} {len(llm_lines):>5}  "
          f"{distinct_n(llm_lines, 1):>7.4f}  {distinct_n(llm_lines, 2):>7.4f}")
    combined = tmpl_lines + llm_lines
    print(f"{'Combined':<20} {len(combined):>5}  "
          f"{distinct_n(combined, 1):>7.4f}  {distinct_n(combined, 2):>7.4f}")
    print("=" * 52)

    breakdown_by_category(tmpl_lines, tmpl_cats, "templates")
    if llm_lines:
        breakdown_by_category(llm_lines, llm_cats, "LLM")

    # Unique lines check
    tmpl_unique = len(set(tmpl_lines))
    llm_unique = len(set(llm_lines))
    print()
    print(f"Unique lines — templates: {tmpl_unique}/{len(tmpl_lines)} "
          f"({100*tmpl_unique/max(len(tmpl_lines),1):.1f}%)")
    print(f"Unique lines — LLM:       {llm_unique}/{len(llm_lines)} "
          f"({100*llm_unique/max(len(llm_lines),1):.1f}%)")


if __name__ == "__main__":
    main()
