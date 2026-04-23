"""
Ch9 — Event Alignment Analysis
================================
Measures how tightly commentary is aligned to the driving events that triggered it.

Two paths have fundamentally different alignment properties:

  Template path:  synchronous render — commentary is produced at the exact moment
                  the event is dequeued. Alignment delay = 0 ms by design.

  LLM path:       non-blocking (v14). The LLM is submitted at event N; the result
                  is delivered when poll() is called at event N+1. Alignment delay
                  = LLM elapsed_ms (how long the model took to respond).

This script reports:
  1. Template path alignment: theoretical 0ms, confirmed by design
  2. LLM path alignment (elapsed_ms distribution from commentary_llm_logs)
  3. "On-time" rate: fraction of LLM results that arrived before the next event
     (i.e., elapsed_ms < median inter-event interval)

Run from d:/torcs/:
    python test/analyze_alignment.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils import load_llm_sessions, load_event_sessions, wilson_ci


def compute_inter_event_intervals(events):
    """Return list of time gaps (ms) between consecutive events."""
    events = sorted(events, key=lambda x: x["t"])
    gaps = []
    for i in range(len(events) - 1):
        gap = (events[i + 1]["t"] - events[i]["t"]) * 1000
        if 0 < gap < 30_000:  # ignore gaps > 30s (idle / between sessions)
            gaps.append(gap)
    return gaps


def main():
    events = load_event_sessions()
    llm_entries = load_llm_sessions()

    print("=" * 58)
    print("Template path alignment")
    print("=" * 58)
    print("  Design: synchronous render inside _render().")
    print("  Commentary is produced at the same callstack as event dequeue.")
    print("  Delay = 0 ms (bounded only by Python function call overhead ~0.01ms).")
    print()

    # Inter-event interval (gives context for what "on time" means)
    if events:
        gaps = compute_inter_event_intervals(events)
        if gaps:
            arr = np.array(gaps)
            print(f"  Event inter-arrival interval (N={len(arr)}):")
            print(f"    median = {np.median(arr):.0f} ms")
            print(f"    p90    = {np.percentile(arr, 90):.0f} ms")
            print(f"    min    = {arr.min():.0f} ms")
            print()
            median_interval_ms = np.median(arr)
        else:
            median_interval_ms = 8000  # fallback: typical ~8s between events
    else:
        median_interval_ms = 8000

    print("=" * 58)
    print("LLM path alignment (non-blocking, v14)")
    print("=" * 58)

    # Use elapsed_ms if available, otherwise use consecutive-ts proxy
    latencies = [e["elapsed_ms"] for e in llm_entries if e.get("elapsed_ms") is not None]
    source = "exact (elapsed_ms from log)"

    if not latencies:
        # Fallback: consecutive-ts differences within the same session
        # Sort by ts, compute gaps, exclude obvious idle gaps
        llm_sorted = sorted(llm_entries, key=lambda x: x["ts"])
        tss = [e["ts"] for e in llm_sorted]
        latencies = [(tss[i+1] - tss[i]) * 1000 for i in range(len(tss)-1)
                     if (tss[i+1] - tss[i]) * 1000 < 15_000]
        source = "proxy (consecutive timestamps — run more sessions for exact data)"

    if not latencies:
        print("  No LLM timing data found. Run a game session to collect data.")
        return

    arr = np.array(latencies)
    n = len(arr)

    print(f"  Source: {source}")
    print(f"  N = {n}")
    print()
    print(f"  p50  = {np.percentile(arr, 50):7.1f} ms")
    print(f"  p90  = {np.percentile(arr, 90):7.1f} ms")
    print(f"  p99  = {np.percentile(arr, 99):7.1f} ms")
    print(f"  mean = {arr.mean():7.1f} ms")
    print(f"  max  = {arr.max():7.1f} ms")
    print()

    # On-time rate: result arrives before the next event in the queue
    on_time = int((arr < median_interval_ms).sum())
    ot_lo, ot_hi = wilson_ci(on_time, n)
    print(f"  Median inter-event interval: {median_interval_ms:.0f} ms")
    print(f"  On-time rate (elapsed < interval): {on_time}/{n} = {100*on_time/n:.1f}%  "
          f"(95% CI: [{ot_lo:.1f}%, {ot_hi:.1f}%])")
    print()

    TIMEOUT_MS = 3000
    stale = int((arr > TIMEOUT_MS).sum())
    st_lo, st_hi = wilson_ci(stale, n)
    print(f"  Stale (>{TIMEOUT_MS}ms, discarded): {stale}/{n} = {100*stale/n:.1f}%  "
          f"(95% CI: [{st_lo:.1f}%, {st_hi:.1f}%])")
    print()

    print("=" * 58)
    print("Summary")
    print("=" * 58)
    print(f"  Template:  0 ms alignment delay (synchronous, by design)")
    print(f"  LLM p50:   {np.percentile(arr, 50):.0f} ms  "
          f"({'on time' if np.percentile(arr, 50) < median_interval_ms else 'delayed'})")
    print(f"  LLM p99:   {np.percentile(arr, 99):.0f} ms  "
          f"({'within timeout' if np.percentile(arr, 99) < TIMEOUT_MS else 'exceeds timeout'})")
    print(f"  Non-blocking design ensures TTS worker is NEVER blocked by LLM.")

    # Plot
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        sorted_arr = np.sort(arr)
        cdf = np.arange(1, n+1) / n
        ax.plot(sorted_arr, cdf, linewidth=1.8, label="LLM path")
        ax.axvline(0, color="green", linestyle="--", linewidth=1.5, label="Template path (0 ms)")
        ax.axvline(median_interval_ms, color="steelblue", linestyle=":",
                   label=f"Median event interval ({median_interval_ms:.0f} ms)")
        ax.axvline(TIMEOUT_MS, color="red", linestyle="--",
                   label=f"Stale threshold ({TIMEOUT_MS} ms)")
        ax.set_xlabel("Commentary Delay (ms)")
        ax.set_ylabel("Cumulative Probability")
        ax.set_title("Event Alignment: Template vs LLM Path")
        ax.legend(fontsize=8)
        plt.tight_layout()
        out_path = os.path.join(os.path.dirname(__file__), "alignment_cdf.png")
        plt.savefig(out_path, dpi=150)
        print(f"\nPlot saved: {out_path}")
    except ImportError:
        print("\nmatplotlib not installed — skipping plot.")


if __name__ == "__main__":
    main()
