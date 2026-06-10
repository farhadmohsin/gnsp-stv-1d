"""
Comparison test: solve_group_no_show (new, Gurobi) vs
                 ILP_STV_lexicographic   (old, cvxopt/GLPK)

Both should return the same minimum number of abstentions for each profile.

ILP_STV_lexicographic signature:
    ILP_STV_lexicographic(votes, anon_votes, n, m, elimination_orders, debug=False)
        -> (flag, k_min, lp_flag)
    where elimination_orders = all permutations of range(m),
          flag    = 1 if paradox found, 0 otherwise,
          k_min   = minimum abstentions (np.inf if none found)

solve_group_no_show signature:
    solve_group_no_show(votes, time_limit, verbose)
        -> (best_result, a)
    where best_result is None if infeasible, else dict with key 'abstentions'
"""

import sys
import os
import numpy as np
from itertools import permutations

# --- path setup ---
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "utils"))

from voting_utils import gen_pref_profile, anonymize_pref_profile
from mip_no_show import solve_group_no_show

try:
    from ilp_gp_gurobipy import ILP_STV_lexicographic
    OLD_AVAILABLE = True
except Exception as e:
    print(f"[WARN] Could not import ILP_STV_lexicographic: {e}")
    OLD_AVAILABLE = False


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def run_old(votes):
    """Wrap ILP_STV_lexicographic; return (paradox_exists, k_min)."""
    _, n, _, _, anon_votes = anonymize_pref_profile(votes)
    _, m = votes.shape
    elim_orders = [list(p) for p in permutations(range(m))]
    flag, k_min, _ = ILP_STV_lexicographic(votes, anon_votes, n, m, elim_orders, debug=False)
    return bool(flag), k_min


def run_new(votes):
    """Wrap solve_group_no_show; return (paradox_exists, abstentions)."""
    best, _ = solve_group_no_show(votes, time_limit=120, verbose=False)
    if best is None:
        return False, np.inf
    return True, best["abstentions"]


# ---------------------------------------------------------------------------
# single-profile comparison
# ---------------------------------------------------------------------------

def compare_profile(votes, label=""):
    """Returns 'pass', 'fail', or 'skipped'."""
    print(f"\n{'='*50}")
    if label:
        print(f"Profile: {label}")
    print(f"Votes ({votes.shape[0]} voters, {votes.shape[1]} alts):\n{votes}")

    new_exists, new_k = run_new(votes)
    print(f"\n[NEW]  paradox={new_exists},  abstentions={new_k}")

    if OLD_AVAILABLE:
        old_exists, old_k = run_old(votes)
        print(f"[OLD]  paradox={old_exists},  abstentions={old_k}")

        if new_exists == old_exists:
            if new_exists and new_k == old_k:
                print("PASS  — both agree on existence and k_min")
            elif not new_exists:
                print("PASS  — both agree: no paradox")
            else:
                print(f"FAIL  — both found paradox but k_min differs: new={new_k}, old={old_k}")
                return "fail"
        else:
            print(f"FAIL  — existence disagrees: new={new_exists}, old={old_exists}")
            return "fail"
        return "pass"
    else:
        print("[OLD]  skipped (not available)")
        return "skipped"


# ---------------------------------------------------------------------------
# test suite
# ---------------------------------------------------------------------------

def run_tests(n_profiles=10, n=15, m=4, seed=42):
    """Returns list of 'pass'/'fail'/'skipped' for each profile."""
    rng = np.random.default_rng(seed)
    results = []

    for i in range(n_profiles):
        seed_i = int(rng.integers(0, 10_000))
        np.random.seed(seed_i)
        votes = gen_pref_profile(n, m)

        new_exists, new_k = run_new(votes)

        if OLD_AVAILABLE:
            old_exists, old_k = run_old(votes)
            agree = (new_exists == old_exists) and (not new_exists or new_k == old_k)
            status = "PASS" if agree else "FAIL"
            results.append("pass" if agree else "fail")
            print(f"[{i+1:2d}] seed={seed_i}  new=({new_exists},{new_k})  "
                  f"old=({old_exists},{old_k})  {status}")
        else:
            results.append("skipped")
            print(f"[{i+1:2d}] seed={seed_i}  new=({new_exists},{new_k})  old=skipped")

    passed  = results.count("pass")
    failed  = results.count("fail")
    skipped = results.count("skipped")
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed, {skipped} skipped")
    return results


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    results = []

    # detailed view of a few specific profiles
    np.random.seed(7)
    results.append(compare_profile(gen_pref_profile(10, 3), label="n=10, m=3, seed=7"))

    np.random.seed(42)
    results.append(compare_profile(gen_pref_profile(15, 4), label="n=15, m=4, seed=42"))

    np.random.seed(99)
    results.append(compare_profile(gen_pref_profile(20, 4), label="n=20, m=4, seed=99"))

    # batch comparison
    print(f"\n{'='*50}")
    print("Batch test: 10 random profiles (n=15, m=4)")
    batch = run_tests(n_profiles=100, n=50, m=5, seed=0)
    results.extend(batch)

    # grand summary
    passed  = results.count("pass")
    failed  = results.count("fail")
    skipped = results.count("skipped")
    total   = len(results)
    print(f"\n{'='*50}")
    print(f"GRAND SUMMARY  ({total} profiles total)")
    print(f"  Agreed   : {passed}  /  {total - skipped}")
    print(f"  Disagreed: {failed}")
    print(f"  Skipped  : {skipped}")
