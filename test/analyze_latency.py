"""
Ch9 — Latency Analysis
======================
Reads commentary_llm_logs/*.jsonl, computes p50/p90/p99 latency stats,
and plots a CDF figure saved to latency_cdf.png.

Two modes:
  1. If logs contain 'elapsed_ms' (added in v14.1+): use exact measurements.
  2. Fallback: infer latency from consecutive timestamps within a session
     (gaps > 10s are skipped as idle periods, not actual call time).

Run from d:/torcs/:
    python test/analyze_latency.py
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from utils import load_llm_sessions, wilson_ci

TIMEOUT_MS = 3000


def main():
    entries = load_llm_sessions()
    if not entries:
        print("No LLM log entries found. Run a game session first.")
        return

    # --- Mode 1: exact elapsed_ms from log ---
    latencies = [e["elapsed_ms"] for e in entries if e.get("elapsed_ms") is not None]

    # --- Mode 2: fallback — consecutive-ts differences per session file ---
    if not latencies:
        print("No elapsed_ms in logs — falling back to consecutive-timestamp proxy.")
        # Group by session (entries are from different files; sort by ts)
        entries.sort(key=lambda x: x["ts"])
        tss = [e["ts"] for e in entries]
        for i in range(len(tss) - 1):
            gap_ms = (tss[i + 1] - tss[i]) * 1000
            if gap_ms < 10_000:  # exclude idle gaps > 10s
                latencies.append(gap_ms)

    if not latencies:
        print("Could not derive any latency data from logs.")
        return

    arr = np.array(latencies)
    n = len(arr)

    print(f"Fast-channel LLM latency  (N={n})")
    print(f"  p50  = {np.percentile(arr, 50):7.1f} ms")
    print(f"  p90  = {np.percentile(arr, 90):7.1f} ms")
    print(f"  p99  = {np.percentile(arr, 99):7.1f} ms")
    print(f"  mean = {arr.mean():7.1f} ms")
    print(f"  max  = {arr.max():7.1f} ms")

    stale = int((arr > TIMEOUT_MS).sum())
    st_lo, st_hi = wilson_ci(stale, n)
    print(f"\nStale rate (>{TIMEOUT_MS} ms): {stale}/{n} = {100 * stale / n:.1f}%  "
          f"(95% CI: [{st_lo:.1f}%, {st_hi:.1f}%])")
    print(f"Note: N={n}. Run more game sessions to tighten confidence interval.")

    # CDF plot
    try:
        import matplotlib.pyplot as plt
        sorted_arr = np.sort(arr)
        cdf = np.arange(1, n + 1) / n

        plt.figure(figsize=(7, 4))
        plt.plot(sorted_arr, cdf, linewidth=1.8)
        plt.axvline(TIMEOUT_MS, color="red", linestyle="--",
                    label=f"Stale threshold ({TIMEOUT_MS} ms)")
        plt.axvline(np.percentile(arr, 50), color="steelblue", linestyle=":",
                    alpha=0.8, label=f"p50 = {np.percentile(arr, 50):.0f} ms")
        plt.axvline(np.percentile(arr, 99), color="orange", linestyle=":",
                    alpha=0.8, label=f"p99 = {np.percentile(arr, 99):.0f} ms")
        plt.xlabel("LLM Response Latency (ms)")
        plt.ylabel("Cumulative Probability")
        plt.title("Fast-Channel LLM Latency CDF (N={})".format(n))
        plt.legend()
        plt.tight_layout()
        out_path = os.path.join(os.path.dirname(__file__), "latency_cdf.png")
        plt.savefig(out_path, dpi=150)
        print(f"\nCDF plot saved: {out_path}")
    except ImportError:
        print("\nmatplotlib not installed — skipping CDF plot.")


if __name__ == "__main__":
    main()
