"""
Likelihood of the group no-show paradox under STV vs. number of alternatives m.

Fixed n=100, m varies from 3 to 10, 1000 samples per m (Impartial Culture by default).

Saved .npy structure: list of [m, label, sample_results]
    sample_results: list of [anon_votes, feasible, abstentions, detail]
        anon_votes   : output of anonymize_pref_profile (anonymized profile)
        feasible     : bool — True if a no-show paradox exists
        abstentions  : int if feasible, else None
        detail       : dict if feasible, else None; keys:
                         original_winner     : int
                         new_winner          : int
                         abstaining_types    : list of [ranking, count_abstaining]
                         original_elim_order : list of candidate indices (first elim → winner)
                         new_elim_order      : list of candidate indices (first elim → winner)
"""

import os
import sys
import numpy as np
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, "utils")

from voting_utils import gen_pref_profile, anonymize_pref_profile, stv_elimination_order
from various_profiles_gen import single_peaked_profile, uniform_voters_candidates, \
                                Gaussian_voters_candidates, random_pref_profile, \
                                single_peaked_walsh_profile, single_crossing_profile
from mip_no_show import solve_group_no_show


def uniform_1d(n, m, candidates=None):
    # candidates: shape (m, 1) if provided, otherwise sampled uniformly
    g, rand_candidates = uniform_voters_candidates(n, m, d=1)
    if candidates is not None:
        rand_candidates = candidates
    return random_pref_profile(g, rand_candidates)


def uniform_1d_even(n, m):
    candidates = np.arange(1, 2*m, 2).reshape(-1, 1) / (2*m)  # linspaced: 1/(2m), 3/(2m), ..., (2m-1)/(2m)
    return uniform_1d(n, m, candidates)


# ---------------------------------------------------------------------------
# helpers for decoding MIP solution
# ---------------------------------------------------------------------------

def elim_order_from_e_vals(e_vals, m, b):
    """Reconstruct new elimination order from MIP e_vals. Winner b is appended last."""
    order = [None] * (m - 1)
    for (c, r), val in e_vals.items():
        if val == 1:
            order[r] = c
    return order + [b]


def get_abstaining_types(x_vals, anon_votes):
    """
    Return list of [ranking, count_abstaining] for voter types that have abstentions.
    anon_votes: list of [count, ranking] as returned by anonymize_pref_profile.
    x_vals: {j: participating_count} for b_preferred types only.
    """
    result = []
    for j, av in enumerate(anon_votes):
        count, ranking = int(av[0]), list(av[1])
        if j in x_vals:
            n_abstain = count - x_vals[j]
            if n_abstain > 0:
                result.append([list(ranking), n_abstain])
    return result


# ---------------------------------------------------------------------------
# core runner
# ---------------------------------------------------------------------------

def run_likelihood(m, n, samples, profile_gen_fn, label, seed=None):
    """
    Parameters
    ----------
    m              : number of alternatives
    n              : number of voters
    samples        : number of profiles to generate
    profile_gen_fn : callable(n, m) -> votes array
    label          : string tag for this distribution (used in filenames)
    seed           : numpy random seed

    Returns
    -------
    list of [anon_votes, feasible, abstentions, detail]
    """
    if seed is not None:
        np.random.seed(seed)
    results = []

    for _ in tqdm(range(samples), desc=f"m={m}"):
        votes = profile_gen_fn(n, m)
        _, _, _, _, anon_votes = anonymize_pref_profile(votes)

        best, _ = solve_group_no_show(votes, time_limit=300, verbose=False, fullquiet=True)

        feasible    = best is not None
        abstentions = best["abstentions"] if feasible else None

        if feasible:
            detail = {
                "original_winner":     best["original"],
                "new_winner":          best["target"],
                "abstaining_types":    get_abstaining_types(best["x_vals"], best["anon_votes"]),
                "original_elim_order": stv_elimination_order(votes),
                "new_elim_order":      elim_order_from_e_vals(
                                           best["e_vals"], votes.shape[1], best["target"]),
            }
        else:
            detail = None

        results.append([anon_votes, feasible, abstentions, detail])

    return results


# ---------------------------------------------------------------------------
# summary file writer  (detailed per-paradox info — not printed to stdout)
# ---------------------------------------------------------------------------

def _fmt_ranking(ranking):
    return " > ".join(str(c) for c in ranking)

def _fmt_elim(order):
    return " → ".join(str(c) for c in order)

def _fmt_profile(anon_votes):
    return "\n".join(
        f"    {int(av[0])} voter(s): {_fmt_ranking(list(av[1]))}"
        for av in anon_votes
    )

def write_summary(path, label, N, SAMPLES, M_ALL, all_results):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"Experiment: {label},  N={N},  samples={SAMPLES}",
        f"Date: {ts}",
        "=" * 60,
    ]

    for m, _, sample_results in all_results:
        paradox_count = sum(r[1] for r in sample_results)
        abs_sizes = [r[2] for r in sample_results if r[1]]

        lines.append(f"\n=== m={m} ===")
        lines.append(f"Paradoxes: {paradox_count}/{SAMPLES}  ({100*paradox_count/SAMPLES:.1f}%)")
        if abs_sizes:
            lines.append(
                f"Abstention sizes: min={min(abs_sizes)}, "
                f"mean={np.mean(abs_sizes):.2f}, max={max(abs_sizes)}"
            )

        paradox_idx = 0
        for anon_votes, feasible, abstentions, detail in sample_results:
            if not feasible:
                continue
            paradox_idx += 1
            lines.append(f"\n  --- Paradox {paradox_idx} ---")
            lines.append("  Profile:")
            lines.append(_fmt_profile(anon_votes))
            lines.append(f"  Original winner: {detail['original_winner']}")
            lines.append(f"  New winner:      {detail['new_winner']}")
            lines.append(f"  Min abstentions: {abstentions}")
            lines.append("  Abstaining voter types:")
            for ranking, count in detail["abstaining_types"]:
                lines.append(f"    {count} voter(s) with ranking {_fmt_ranking(ranking)}")
            lines.append(f"  Original elim order: {_fmt_elim(detail['original_elim_order'])}")
            lines.append(f"  New elim order:      {_fmt_elim(detail['new_elim_order'])}")

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    N       = 200
    M_ALL   = list(range(7, 11))
    SAMPLES = 100
    LABEL   = "single_peaked_walsh"

    profile_gen_fn = single_peaked_walsh_profile   # swap this for other distributions

    all_results = []   # [[m, label, sample_results], ...]

    for m in M_ALL:
        print(f"\n=== m={m}, n={N}, samples={SAMPLES}, dist={LABEL} ===")
        sample_results = run_likelihood(m, N, SAMPLES, profile_gen_fn, LABEL)
        all_results.append([m, LABEL, sample_results])

        paradox_count = sum(r[1] for r in sample_results)
        abs_sizes = [r[2] for r in sample_results if r[1]]
        abs_info = (f"  abs: min={min(abs_sizes)} mean={np.mean(abs_sizes):.2f} max={max(abs_sizes)}"
                    if abs_sizes else "")
        print(f"  Paradox: {paradox_count}/{SAMPLES}  ({100*paradox_count/SAMPLES:.1f}%){abs_info}")

    # Output directory: results/<timestamp>_<label>_N<N>_S<SAMPLES>/
    timestamp = datetime.now().strftime("%y%m%d%H%M%S")
    run_name  = f"{timestamp}_STV_{LABEL}_{N=}_{SAMPLES=}"
    out_dir   = os.path.join("results", run_name)
    os.makedirs(out_dir, exist_ok=True)

    npyfile      = os.path.join(out_dir, "data.npy")
    summary_file = os.path.join(out_dir, "summary.txt")

    with open(npyfile, "wb") as f:
        np.save(f, np.array(all_results, dtype=object))

    write_summary(summary_file, LABEL, N, SAMPLES, M_ALL, all_results)

    print(f"\nSaved → {out_dir}/")
    print(f"  data.npy     ({npyfile})")
    print(f"  summary.txt  ({summary_file})")

    # Brief console table
    print(f"\n{'m':>4}  {'paradoxes':>10}  {'likelihood':>12}  {'min':>5}  {'mean':>7}  {'max':>5}")
    print("-" * 52)
    for m, _, sample_results in all_results:
        paradox_count = sum(r[1] for r in sample_results)
        abs_sizes = [r[2] for r in sample_results if r[1]]
        if abs_sizes:
            abs_str = f"{min(abs_sizes):>5}  {np.mean(abs_sizes):>7.2f}  {max(abs_sizes):>5}"
        else:
            abs_str = f"{'—':>5}  {'—':>7}  {'—':>5}"
        print(f"{m:>4}  {paradox_count:>10}  {100*paradox_count/SAMPLES:>11.1f}%  {abs_str}")
