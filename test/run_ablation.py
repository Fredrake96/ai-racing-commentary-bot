"""
Ch9 — Ablation Study
=====================
Replays event logs offline through the commentary engine under 4 conditions:

  Condition  Templates  Fast LLM  Narrative Arc  Window LLM
  A          Yes        No        No             No
  B          Yes        Yes       No             No
  C          Yes        No        Yes            No
  D          Yes        Yes       Yes            Yes   (full system)

For each condition reports:
  - Total lines rendered
  - Commentary frequency (lines/min)
  - Distinct-1 / Distinct-2 (lexical diversity)
  - LLM injections (how many times a real LLM line was used)

Offline mode: no TTS, no Ollama calls.
LLM lines for conditions B and D are sampled (cycling) from existing
commentary_llm_logs so the content is real, not synthetic.

Run from d:/torcs/:
    python test/run_ablation.py
"""
import os
import sys
import threading
import contextlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))


class _FilteredStdout:
    """Pass-through stdout that drops lines starting with [Commentary."""
    def __init__(self, wrapped):
        self._w = wrapped
        self._buf = ""

    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if not line.startswith("[Commentary"):
                self._w.write(line + "\n")

    def flush(self):
        self._w.flush()


@contextlib.contextmanager
def _suppress_stdout():
    """Suppress [Commentary ...] startup prints from engine."""
    old = sys.stdout
    sys.stdout = _FilteredStdout(old)
    try:
        yield
    finally:
        sys.stdout = old

from utils import load_event_sessions, load_llm_sessions, distinct_n


CONDITIONS = {
    "A_templates_only":  dict(llm_enabled=False, window_llm_enabled=False, narrative_arc_enabled=False),
    "B_fast_llm":        dict(llm_enabled=True,  window_llm_enabled=False, narrative_arc_enabled=False),
    "C_narrative_arc":   dict(llm_enabled=False, window_llm_enabled=False, narrative_arc_enabled=True),
    "D_full_system":     dict(llm_enabled=True,  window_llm_enabled=True,  narrative_arc_enabled=True),
}


_URGENT = {"SLIP", "OFF_TRACK", "CONTACT", "EDGE_SAVE", "LOCK_UP", "OVERSTEER"}


def make_engine(cond_cfg, llm_lines):
    """Create an AICommentaryEngine configured for the given condition."""
    from gym_torcs.commentarysys.config import CommentaryConfig
    from gym_torcs.commentarysys.engine import AICommentaryEngine

    cfg = CommentaryConfig()
    cfg.llm_enabled = False           # always False — prevents real Ollama connection
    cfg.window_llm_enabled = False    # always False — prevents real Ollama connection
    cfg.narrative_arc_enabled = cond_cfg["narrative_arc_enabled"]
    cfg.enable_log = False

    engine = AICommentaryEngine(config=cfg)

    # Stop the worker thread — we call _render() directly
    engine._stop_flag = True

    # Inject mock LLM for conditions that need it (no Ollama involved)
    if cond_cfg["llm_enabled"] and llm_lines:
        engine._llm = MockLLMProvider(llm_lines)

    return engine


class MockLLMProvider:
    """Replays real LLM-generated lines in order, each used once.
    When exhausted, submit() does nothing (poll returns None) — matches
    real behaviour where each LLM call produces a distinct response."""

    def __init__(self, lines):
        self._lines = list(lines)
        self._idx = 0
        self._result_box = {"line": None, "ready": threading.Event()}

    def submit(self, *args, **kwargs):
        if self._idx < len(self._lines):
            self._result_box["line"] = self._lines[self._idx]
            self._result_box["ready"].set()
            self._idx += 1
        # else: exhausted — no result set, poll returns None

    def poll(self):
        if self._result_box["ready"].is_set():
            line = self._result_box["line"]
            self._result_box["line"] = None
            self._result_box["ready"].clear()
            return line
        return None


def run_condition(events, cond_name, cond_cfg, llm_lines):
    engine = make_engine(cond_cfg, llm_lines)

    rendered_lines = []       # all events
    urgent_lines = []         # only URGENT+HIGH events (where LLM fires)
    llm_injections = 0
    last_llm_t = 0.0

    for ev in events:
        cat = ev["cat"]
        tele = ev.get("tele", {})
        ctx = ev.get("ctx", {})
        ev_t = ev.get("t", 0.0)
        sev = tele.get("severity", "MED")
        is_urgent = cat in _URGENT or sev == "HIGH"

        if cat == "WINDOW_SUMMARY" and not cond_cfg["window_llm_enabled"]:
            continue

        # Inject mock LLM result only for URGENT+HIGH, respecting 5s cooldown
        if (cond_cfg["llm_enabled"] and engine._llm and llm_lines
                and is_urgent and (ev_t - last_llm_t) >= 5.0):
            engine._llm.submit(cat, sev, tele, [])
            llm_injections += 1
            last_llm_t = ev_t

        line = engine._render(cat, tele, ctx)
        if line:
            rendered_lines.append(line)
            if is_urgent:
                urgent_lines.append(line)

    duration_s = max((events[-1]["t"] - events[0]["t"]) if len(events) > 1 else 1.0, 0.001)
    freq = len(rendered_lines) / (duration_s / 60)
    unique_rate = 100 * len(set(rendered_lines)) / max(len(rendered_lines), 1)

    return {
        "condition": cond_name,
        "lines": len(rendered_lines),
        "freq_per_min": round(freq, 2),
        "distinct_1": round(distinct_n(rendered_lines, 1), 4),
        "distinct_2": round(distinct_n(rendered_lines, 2), 4),
        "unique_pct": round(unique_rate, 1),
        "llm_injections": llm_injections,
        # URGENT+HIGH subset — where LLM actually fires
        "urgent_n": len(urgent_lines),
        "urgent_d1": round(distinct_n(urgent_lines, 1), 4),
        "urgent_d2": round(distinct_n(urgent_lines, 2), 4),
        "urgent_unique_pct": round(100 * len(set(urgent_lines)) / max(len(urgent_lines), 1), 1),
    }


def main():
    print("Loading logs...")
    all_events = load_event_sessions()
    all_events.sort(key=lambda x: x["t"])

    llm_entries = load_llm_sessions()
    llm_lines = [e["generated_line"] for e in llm_entries
                 if e.get("generated_line")]

    print(f"  Events:    {len(all_events)}")
    print(f"  LLM lines: {len(llm_lines)}")
    print()

    if not all_events:
        print("No event logs found. Run a game session first.")
        return

    if not llm_lines:
        print("Warning: no LLM lines found — conditions B and D will behave like A.")

    results = []
    for name, cfg in CONDITIONS.items():
        r = run_condition(list(all_events), name, cfg, list(llm_lines))
        results.append(r)

    # --- Table 1: Overall diversity ---
    print("── Overall (all events) " + "─" * 46)
    h = f"{'Condition':<27} {'Lines':>6} {'Freq/min':>9} {'D-1':>6} {'D-2':>6} {'Unique%':>8} {'LLM':>5}"
    print(h)
    print("-" * len(h))
    for r in results:
        print(f"{r['condition']:<27} {r['lines']:>6} {r['freq_per_min']:>9.2f} "
              f"{r['distinct_1']:>6.4f} {r['distinct_2']:>6.4f} "
              f"{r['unique_pct']:>7.1f}% {r['llm_injections']:>5}")

    # --- Table 2: URGENT+HIGH subset (where LLM actually fires) ---
    print()
    print("── URGENT+HIGH events only (LLM target events) " + "─" * 22)
    h2 = f"{'Condition':<27} {'N':>5} {'D-1':>6} {'D-2':>6} {'Unique%':>8}"
    print(h2)
    print("-" * len(h2))
    for r in results:
        print(f"{r['condition']:<27} {r['urgent_n']:>5} "
              f"{r['urgent_d1']:>6.4f} {r['urgent_d2']:>6.4f} "
              f"{r['urgent_unique_pct']:>7.1f}%")

    # --- Summary ---
    r_a = next(r for r in results if r["condition"].startswith("A"))
    r_d = next(r for r in results if r["condition"].startswith("D"))
    print()
    print(f"Overall D-2 gain (D vs A):        +{r_d['distinct_2'] - r_a['distinct_2']:.4f}")
    print(f"URGENT+HIGH D-2 gain (D vs A):    +{r_d['urgent_d2'] - r_a['urgent_d2']:.4f}")
    print(f"URGENT+HIGH unique% gain (D vs A): +{r_d['urgent_unique_pct'] - r_a['urgent_unique_pct']:.1f}pp")
    print()
    print("Note: small overall gain is expected — LLM fires on <30% of events.")
    print("The URGENT+HIGH table shows the true LLM diversity contribution.")


if __name__ == "__main__":
    with _suppress_stdout():
        main()
