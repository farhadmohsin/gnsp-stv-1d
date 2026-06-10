"""
Batch runner for likelihood_vs_m experiments.

Sweeps all (N, distribution) combinations sequentially, skipping any pair
whose output directory already exists with complete data (SAMPLES per m value).

Parameters
----------
M_ALL   : range(3, 11)
N_ALL   : [10, 50, 100]
SAMPLES : 100
dists   : single_peaked, single_peaked_walsh, single_crossing,
          uniform_1d, uniform_1d_even
"""

import os
import sys
import argparse
import glob
import numpy as np
from datetime import datetime

sys.path.insert(0, "utils")

from various_profiles_gen import (
    single_peaked_profile,
    single_peaked_walsh_profile,
    single_crossing_profile,
)
from likelihood_vs_m import run_likelihood, write_summary, uniform_1d, uniform_1d_even

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
M_ALL   = list(range(3, 11))
N_ALL   = [10, 50, 100]
SAMPLES = 100


DISTRIBUTIONS = [
    ("single_peaked",       single_peaked_profile),
    ("single_peaked_walsh", single_peaked_walsh_profile),
    ("single_crossing",     single_crossing_profile),
    ("uniform_1d",          uniform_1d),
    ("uniform_1d_even",     uniform_1d_even),
]


# ---------------------------------------------------------------------------
# Skip detection: look for an existing complete results dir for (label, n, samples)
# ---------------------------------------------------------------------------
def count_completed_runs(label, n, samples, m_all):
    pattern = os.path.join("results", f"*_STV_{label}_N={n}_SAMPLES={samples}")
    count = 0
    for path in sorted(glob.glob(pattern)):
        npy = os.path.join(path, "data.npy")
        if not os.path.exists(npy):
            continue
        try:
            data = np.load(npy, allow_pickle=True)
            if len(data) >= len(m_all) and all(len(row[2]) >= samples for row in data):
                count += 1
        except Exception:
            continue
    return count


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch runner for likelihood_vs_m experiments.")
    parser.add_argument(
        "--runs", type=int, default=1, metavar="K",
        help="Target number of complete runs per (N, dist) combination (default: 1)",
    )
    parser.add_argument(
        "--dist", metavar="LABEL",
        help="Only run this distribution label (normalizes - to _)",
    )
    args = parser.parse_args()

    dists = DISTRIBUTIONS
    if args.dist:
        target = args.dist.replace("-", "_")
        dists = [(label, fn) for label, fn in DISTRIBUTIONS if label == target]
        if not dists:
            print(f"Unknown dist '{args.dist}'. Available: {[l for l, _ in DISTRIBUTIONS]}")
            sys.exit(1)

    total = len(N_ALL) * len(dists)
    run_idx = 0

    for n in N_ALL:
        for label, gen_fn in dists:
            run_idx += 1
            header = f"[{run_idx}/{total}]  N={n},  dist={label},  m={M_ALL[0]}..{M_ALL[-1]},  samples={SAMPLES}"
            print(f"\n{'=' * len(header)}")
            print(header)
            print('=' * len(header))

            completed = count_completed_runs(label, n, SAMPLES, M_ALL)
            remaining = args.runs - completed
            if remaining <= 0:
                print(f"  Already have {completed}/{args.runs} complete run(s) — skipping.")
                continue

            for run_i in range(remaining):
                if args.runs > 1:
                    print(f"\n  --- Run {completed + run_i + 1}/{args.runs} ---")

                all_results = []

                for m in M_ALL:
                    sample_results = run_likelihood(m, n, SAMPLES, gen_fn, label)
                    all_results.append([m, label, sample_results])

                    paradox_count = sum(r[1] for r in sample_results)
                    abs_sizes     = [r[2] for r in sample_results if r[1]]
                    abs_info = (
                        f"  abs: min={min(abs_sizes)} mean={np.mean(abs_sizes):.2f} max={max(abs_sizes)}"
                        if abs_sizes else ""
                    )
                    print(f"  m={m}  paradoxes: {paradox_count}/{SAMPLES}  ({100 * paradox_count / SAMPLES:.1f}%){abs_info}")

                # Save
                timestamp = datetime.now().strftime("%y%m%d%H%M%S")
                run_name  = f"{timestamp}_STV_{label}_N={n}_SAMPLES={SAMPLES}"
                out_dir   = os.path.join("results", run_name)
                os.makedirs(out_dir, exist_ok=True)

                npy_path     = os.path.join(out_dir, "data.npy")
                summary_path = os.path.join(out_dir, "summary.txt")

                with open(npy_path, "wb") as f:
                    np.save(f, np.array(all_results, dtype=object))

                write_summary(summary_path, label, n, SAMPLES, M_ALL, all_results)

                print(f"\n  Saved → {out_dir}/")

                # Brief table for this run
                print(f"\n  {'m':>3}  {'paradoxes':>10}  {'likelihood':>11}  {'min':>5}  {'mean':>7}  {'max':>5}")
                print(f"  {'-' * 47}")
                for m, _, sample_results in all_results:
                    paradox_count = sum(r[1] for r in sample_results)
                    abs_sizes     = [r[2] for r in sample_results if r[1]]
                    if abs_sizes:
                        abs_str = f"{min(abs_sizes):>5}  {np.mean(abs_sizes):>7.2f}  {max(abs_sizes):>5}"
                    else:
                        abs_str = f"{'—':>5}  {'—':>7}  {'—':>5}"
                    print(f"  {m:>3}  {paradox_count:>10}  {100 * paradox_count / SAMPLES:>10.1f}%  {abs_str}")

    print(f"\nAll {total} runs complete.")
