"""
Ch9 — Hallucination Filtering Validation
==========================================
Analyses commentary_llm_logs to measure:
  - How many generated lines contain hallucination keywords (pre-filter rate)
  - Per-keyword frequency
  - Post-filter rate (0 — the filter discards them before logging in production,
    but this script checks what the model actually generated)

Note: from v14 onwards, hallucinated lines are DISCARDED before being written
to the log. Logs from earlier sessions (no filter) show raw hallucination rate.
Logs from v14 sessions show post-filter rate.

Run from d:/torcs/:
    python test/analyze_hallucination.py
"""
import os
import sys
import collections

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils import load_llm_sessions, wilson_ci


# Must match commentarysys/llm_provider.py _HALLUCINATION_WORDS
HALLUCINATION_WORDS = {
    "wet", "rain", "pit stop", "pit lane", "tyre", "tire",
    "switchback", "drivetrain", "formation lap", "safety car",
    "yellow flag", "red flag", "caution", "championship", "rival",
    "slippery conditions", "weather",
}

# Additional words that indicate hallucinated racing context
EXTENDED_WORDS = {
    "podium", "standings", "championship", "team radio",
    "strategy", "undercut", "overcut", "fuel load",
    "degradation", "compound", "soft", "medium", "hard",
    "sector", "marshal", "virtual safety car",
}


def check_line(line):
    """Returns list of matched hallucination keywords, or empty list."""
    lower = line.lower()
    matched = []
    for w in HALLUCINATION_WORDS:
        if w in lower:
            matched.append(w)
    for w in EXTENDED_WORDS:
        if w in lower:
            matched.append(f"~{w}")  # prefix ~ = extended (not in filter)
    return matched


def main():
    entries = load_llm_sessions()
    lines = [(e["generated_line"], e.get("category", "?"), e.get("ts", 0))
             for e in entries if e.get("generated_line")]

    if not lines:
        print("No LLM log entries found.")
        return

    print(f"Total LLM-generated lines: {len(lines)}")
    print()

    hallucinated = []
    keyword_counts = collections.Counter()

    for line, cat, ts in lines:
        matched = check_line(line)
        if matched:
            hallucinated.append((line, cat, matched))
            for kw in matched:
                keyword_counts[kw] += 1

    n = len(lines)
    k = len(hallucinated)
    rate = 100 * k / n
    lo, hi = wilson_ci(k, n)
    print(f"Lines with hallucination keywords: {k}/{n} = {rate:.1f}%  "
          f"(95% CI: [{lo:.1f}%, {hi:.1f}%])")

    if keyword_counts:
        print()
        print("Keyword frequency:")
        for kw, count in keyword_counts.most_common():
            marker = " (NOT in filter)" if kw.startswith("~") else ""
            print(f"  {kw:<30} {count:>4}x{marker}")

    if hallucinated:
        print()
        print("Hallucinated lines (sample, up to 10):")
        for line, cat, matched in hallucinated[:10]:
            print(f"  [{cat}] \"{line}\"")
            print(f"         → {matched}")

    print()
    # Post-filter check: lines that passed the filter should have none of the core words
    core_words = HALLUCINATION_WORDS
    post_filter_violations = [
        (line, cat) for line, cat, _ in lines
        if any(w in line.lower() for w in core_words)
    ]
    pf_lo, pf_hi = wilson_ci(len(post_filter_violations), n)
    print(f"Post-filter violations: {len(post_filter_violations)}/{n} = "
          f"{100*len(post_filter_violations)/n:.1f}%  (95% CI: [{pf_lo:.1f}%, {pf_hi:.1f}%])")
    if not post_filter_violations:
        print(f"  Filter working correctly. Upper bound at 95% CI: {pf_hi:.1f}%")
        print(f"  Note: N={n}. Collect more sessions for tighter confidence interval.")
    else:
        print("  Warning: the following slipped through:")
        for line, cat in post_filter_violations[:5]:
            print(f"    [{cat}] \"{line}\"")


if __name__ == "__main__":
    main()
