"""
Simulation-based search for the group no-show paradox under STV
with lexicographic tiebreaking, restricted to 1D Euclidean profiles.

For each sampled profile:
  1. Compute the original STV winner a.
  2. For each unique voter type j (ranking):
       - If no candidate is preferred over a by type j, skip.
       - For k = 1 .. n_j: remove k voters of type j, run STV, check
         whether the new winner is preferred over a by type j.
       - Collect all (k, new_winner, new_elim_order) triples.
  3. Report the minimum abstention size across all types.

Saved .npy structure mirrors likelihood_vs_m.py:
    list of [m, label, sample_results]
    sample_results: list of result dicts (one per profile)
"""

import os
import sys
import numpy as np
from datetime import datetime
from tqdm import tqdm

sys.path.insert(0, "utils")

from voting_utils import STV_winner, anonymize_pref_profile, stv_elimination_order
from various_profiles_gen import uniform_voters_candidates, random_pref_profile


# ---------------------------------------------------------------------------
# 1D Euclidean profile generators
# ---------------------------------------------------------------------------

def uniform_1d_even(n, m):
    """Fixed evenly-spaced candidates; voters drawn uniformly from [0, 1]."""
    candidates = np.arange(1, 2 * m, 2).reshape(-1, 1) / (2 * m)
    g, _ = uniform_voters_candidates(n, m, d=1)
    return random_pref_profile(g, candidates)


def random_1d(n, m):
    """Uniformly random candidate and voter positions in [0, 1]."""
    g, candidates = uniform_voters_candidates(n, m, d=1)
    return random_pref_profile(g, candidates)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def build_reduced_votes(anon_votes, j_remove, k, m):
    """
    Build a votes array from anon_votes with k fewer voters of type j_remove.
    Returns np.ndarray of shape (n - k, m), or empty array if no voters remain.
    """
    rows = []
    for j, av in enumerate(anon_votes):
        count = int(av[0])
        ranking = list(av[1])
        if j == j_remove:
            count -= k
        for _ in range(count):
            rows.append(ranking)
    if not rows:
        return np.empty((0, m), dtype=int)
    return np.array(rows, dtype=int)


# ---------------------------------------------------------------------------
# core per-profile simulation
# ---------------------------------------------------------------------------

def sim_profile(votes):
    """
    Single-type abstention scan for one preference profile.

    For each unique voter type, tries removing k = 1 .. n_j voters and checks
    whether the STV winner changes to something preferred by that type over the
    original winner.

    Returns
    -------
    dict with keys:
        anon_votes           : list of [count, ranking]
        original_winner      : int
        original_elim_order  : list of ints  (first eliminated → winner)
        paradox_found        : bool
        min_abstentions      : int or None   (global minimum across all types)
        paradox_instances    : list of per-type dicts

    Per-type dict keys:
        type_idx       : int
        ranking        : list
        n_j            : int
        k              : int   (minimum k that triggers a paradox for this type)
        new_winner     : int
        new_elim_order : list
    """
    n, m = votes.shape
    winner_list, _ = STV_winner(votes)
    a = int(np.min(winner_list))
    orig_elim_order = stv_elimination_order(votes)

    _, _, _, _, anon_votes = anonymize_pref_profile(votes)

    paradox_instances = []

    for j, av in enumerate(anon_votes):
        n_j = int(av[0])
        ranking = list(av[1])
        rank_j = {ranking[pos]: pos for pos in range(m)}

        if not any(rank_j[c] < rank_j[a] for c in range(m)):
            continue

        for k in range(1, n_j + 1):
            reduced = build_reduced_votes(anon_votes, j, k, m)
            if reduced.shape[0] == 0:
                continue
            wl, _ = STV_winner(reduced)
            new_winner = int(np.min(wl))
            if new_winner != a and rank_j[new_winner] < rank_j[a]:
                new_elim_order = stv_elimination_order(reduced)
                paradox_instances.append({
                    "type_idx":      j,
                    "ranking":       ranking,
                    "n_j":           n_j,
                    "k":             k,
                    "new_winner":    new_winner,
                    "new_elim_order": new_elim_order,
                })
                break

    min_abstentions = (
        min(p["k"] for p in paradox_instances)
        if paradox_instances else None
    )

    return {
        "anon_votes":          anon_votes,
        "original_winner":     a,
        "original_elim_order": orig_elim_order,
        "paradox_found":       len(paradox_instances) > 0,
        "min_abstentions":     min_abstentions,
        "paradox_instances":   paradox_instances,
    }


# ---------------------------------------------------------------------------
# experiment runner
# ---------------------------------------------------------------------------

def run_simulation(n, m, samples, profile_gen_fn, label, seed=0):
    """
    Run sim_profile on `samples` profiles generated by profile_gen_fn(n, m).
    Returns list of result dicts (one per profile).
    """
    np.random.seed(seed)
    results = []
    for _ in tqdm(range(samples), desc=f"m={m}"):
        votes = profile_gen_fn(n, m)
        results.append(sim_profile(votes))
    return results


# ---------------------------------------------------------------------------
# summary file writer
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
        paradox_count = sum(r["paradox_found"] for r in sample_results)
        abs_sizes = [r["min_abstentions"] for r in sample_results if r["paradox_found"]]

        lines.append(f"\n=== m={m} ===")
        lines.append(f"Paradoxes: {paradox_count}/{SAMPLES}  ({100 * paradox_count / SAMPLES:.1f}%)")
        if abs_sizes:
            lines.append(
                f"Abstention sizes: min={min(abs_sizes)}, "
                f"mean={np.mean(abs_sizes):.2f}, max={max(abs_sizes)}"
            )

        paradox_idx = 0
        for r in sample_results:
            if not r["paradox_found"]:
                continue
            paradox_idx += 1
            lines.append(f"\n  --- Paradox {paradox_idx} ---")
            lines.append("  Profile:")
            lines.append(_fmt_profile(r["anon_votes"]))
            lines.append(f"  Original winner:        {r['original_winner']}")
            lines.append(f"  Original elim order:    {_fmt_elim(r['original_elim_order'])}")
            lines.append(f"  Global min abstentions: {r['min_abstentions']}")
            lines.append("  Abstaining types:")
            for p in r["paradox_instances"]:
                lines.append(
                    f"    Ranking [{_fmt_ranking(p['ranking'])}]"
                    f"  n_j={p['n_j']}, k={p['k']}"
                    f" → winner={p['new_winner']}, elim: {_fmt_elim(p['new_elim_order'])}"
                )

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    N       = 100
    M_ALL   = list(range(3, 11))
    SAMPLES = 1000
    LABEL   = "uniform-1d-even"

    profile_gen_fn = uniform_1d_even   # swap to random_1d for random candidate positions

    all_results = []

    for m in M_ALL:
        print(f"\n=== m={m}, n={N}, samples={SAMPLES}, dist={LABEL} ===")
        sample_results = run_simulation(N, m, SAMPLES, profile_gen_fn, LABEL)
        all_results.append([m, LABEL, sample_results])

        paradox_count = sum(r["paradox_found"] for r in sample_results)
        abs_sizes = [r["min_abstentions"] for r in sample_results if r["paradox_found"]]
        abs_info = (
            f"  abs: min={min(abs_sizes)} mean={np.mean(abs_sizes):.2f} max={max(abs_sizes)}"
            if abs_sizes else ""
        )
        print(f"  Paradox: {paradox_count}/{SAMPLES}  ({100 * paradox_count / SAMPLES:.1f}%){abs_info}")

    timestamp = datetime.now().strftime("%y%m%d%H%M%S")
    run_name  = f"{timestamp}_sim1d_{LABEL}_{N=}_{SAMPLES=}"
    out_dir   = os.path.join("results", run_name)
    os.makedirs(out_dir, exist_ok=True)

    npyfile      = os.path.join(out_dir, "data.npy")
    summary_file = os.path.join(out_dir, "summary.txt")

    with open(npyfile, "wb") as f:
        np.save(f, np.array(all_results, dtype=object))

    write_summary(summary_file, LABEL, N, SAMPLES, M_ALL, all_results)

    print(f"\nSaved → {out_dir}/")
    print(f"  data.npy")
    print(f"  summary.txt")

    print(f"\n{'m':>4}  {'paradoxes':>10}  {'likelihood':>12}  {'min':>5}  {'mean':>7}  {'max':>5}")
    print("-" * 52)
    for m, _, sample_results in all_results:
        paradox_count = sum(r["paradox_found"] for r in sample_results)
        abs_sizes = [r["min_abstentions"] for r in sample_results if r["paradox_found"]]
        if abs_sizes:
            abs_str = f"{min(abs_sizes):>5}  {np.mean(abs_sizes):>7.2f}  {max(abs_sizes):>5}"
        else:
            abs_str = f"{'—':>5}  {'—':>7}  {'—':>5}"
        print(f"{m:>4}  {paradox_count:>10}  {100 * paradox_count / SAMPLES:>11.1f}%  {abs_str}")
