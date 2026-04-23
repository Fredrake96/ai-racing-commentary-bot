"""Shared utilities for Ch9 test scripts."""
import json
import glob
import os

# v14.1 was deployed on 2026-04-13. Only use sessions from this date onwards
# to ensure clean data (elapsed_ms field, post-filter LLM lines, updated prompts).
V14_1_DATE_PREFIX = "session_20260413"


def _is_clean(path):
    """Return True if the session file is from v14.1 or later (>= 2026-04-13)."""
    return os.path.basename(path) >= V14_1_DATE_PREFIX


def load_llm_sessions(log_dir=None, clean_only=True):
    """Load LLM log entries. With clean_only=True (default), only v14.1+ sessions."""
    if log_dir is None:
        log_dir = os.path.join(os.path.dirname(__file__), "..", "commentary_llm_logs")
    entries = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*.jsonl"))):
        if clean_only and not _is_clean(path):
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


def load_event_sessions(log_dir=None, clean_only=True):
    """Load event log entries. With clean_only=True (default), only v14.1+ sessions."""
    if log_dir is None:
        log_dir = os.path.join(os.path.dirname(__file__), "..", "commentary_logs")
    entries = []
    for path in sorted(glob.glob(os.path.join(log_dir, "*.jsonl"))):
        if clean_only and not _is_clean(path):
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


def wilson_ci(k, n, z=1.96):
    """Wilson score confidence interval for a proportion k/n.
    Returns (lower, upper) as percentages. z=1.96 for 95% CI."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2*n)) / denom
    margin = (z * (p*(1-p)/n + z**2/(4*n**2))**0.5) / denom
    return round(max(0, centre - margin) * 100, 1), round(min(1, centre + margin) * 100, 1)


def distinct_n(sentences, n):
    """Distinct-n: ratio of unique n-grams to total n-grams.
    Higher = more lexically diverse output."""
    total = 0
    unique = set()
    for s in sentences:
        tokens = s.lower().split()
        grams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
        total += len(grams)
        unique.update(grams)
    return len(unique) / total if total > 0 else 0.0
