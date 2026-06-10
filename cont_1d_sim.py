"""
Continuous 1D simulation utilities.

Alternatives are drawn uniformly from (0,1) and sorted so that
a1 < a2 < ... < am (a_k = index k-1).
"""

import numpy as np
from fig_1d_preferences import stv_elim_order_1d
from collections import defaultdict

def check_a3_wins_a4_last(alts):
    """
    Return True iff STV on sorted alternatives satisfies:
      - winner is a3 (index 2)
      - round 4 (the final elimination) removes a4 (index 3)

    alts : array of 5 positions, already sorted ascending.
    """
    order = stv_elim_order_1d(alts)
    return order[-1] == 2 and order[-2] == 3


def check_a3_wins_a4_last_strong(alts):
    """
    Like check_a3_wins_a4_last, but additionally requires:
      (a5 - a3) >= (a4 - a2)
    i.e., a4's initial Voronoi region >= a3's.
    """
    return check_a3_wins_a4_last(alts) and (alts[4] - alts[2]) >= (alts[3] - alts[1])

glob_cnt_patha = 0
glob_cnt_pathb = 0

def check_a3_wins_a4_last_medium(alts):
    """
    Like check_a3_wins_a4_last, but additionally requires at least one of:
      2a: (a4 - a2) / 2 < (a5 - a3) / 2
      2b: (a3 + a4 - a2 - a5) / 2 < 1 - (a4 + a5) / 2 <= min((a4 - a2) / 2, (a5 - a3) / 2)
    Stronger than the base check, weaker than the strong variant.
    """
    global glob_cnt_patha, glob_cnt_pathb
    if not check_a3_wins_a4_last(alts):
        return False
    a2, a3, a4, a5 = alts[1], alts[2], alts[3], alts[4]
    half_a4 = (a4 - a2) / 2
    half_a5 = (a5 - a3) / 2
    if half_a4 < half_a5:   # 2a
        glob_cnt_patha += 1
        return True
    R = 1.0 - (a4 + a5) / 2
    lower = (a3 + a4 - a2 - a5) / 2
    upper = min(half_a4, half_a5)
    if lower < R <= upper:   # 2b
        glob_cnt_pathb += 1
        return True
    return False


def find_min_l(alts):
    """
    Given sorted alts [a1..a5] (already satisfying check_a3_wins_a4_last),
    find the smallest l in [0, (a1+a2)/2] satisfying:
      2. a2 - l >= (a4 - a3) / 2
      3. (a3 - a2) / 2 >= a1 - l
      4. (a2 + a4) / 2 >= (1 + l) / 2

    Returns l if feasible, else None.
    """
    a1, a2, a3, a4 = alts[0], alts[1], alts[2], alts[3]

    lo = max(0.0, a1 - (a3 - a2) / 2)          # condition 3
    hi = min((a1 + a2) / 2,                      # condition 1 (domain)
             a2 - (a4 - a3) / 2,                 # condition 2
             a2 + a4 - 1)                         # condition 4

    if lo > hi:
        return None
    return lo


def find_min_l_strong(alts):
    """
    Like find_min_l, but adds the condition:
      (a5 - a3) >= (a4 - a2)
    i.e., a4's initial Voronoi region >= a3's, so a4 beats a3 in first-place
    votes before any transfers.

    Returns l if feasible, else None.
    """
    a1, a2, a3, a4, a5 = alts[0], alts[1], alts[2], alts[3], alts[4]

    if a5 - a3 < a4 - a2:
        return None

    lo = max(0.0, a1 - (a3 - a2) / 2)
    hi = min((a1 + a2) / 2,
             a2 - (a4 - a3) / 2,
             a2 + a4 - 1)

    if lo > hi:
        return None
    return lo


def stv_elim_order_restricted(alts, left):
    """
    Geometric STV with uniform voters on [left, 1] instead of [0, 1].
    Otherwise identical to stv_elim_order_1d: smallest Voronoi region
    eliminated each round, ties broken by highest index.
    """
    active = list(range(len(alts)))
    order = []
    while len(active) > 1:
        srt = sorted(active, key=lambda i: alts[i])
        pos = alts[srt]
        lengths = {}
        for j, idx in enumerate(srt):
            lo = left if j == 0 else (pos[j - 1] + pos[j]) / 2
            hi = 1.0 if j == len(srt) - 1 else (pos[j] + pos[j + 1]) / 2
            lengths[idx] = hi - lo
        min_len = min(lengths.values())
        losers = [idx for idx, length in lengths.items() if abs(length - min_len) < 1e-12]
        eliminated = max(losers)
        order.append(eliminated)
        active.remove(eliminated)
    order.append(active[0])
    return order


def print_conditions(alts):
    """Print the numeric value of each condition bound for a given alts."""
    a1, a2, a3, a4 = alts[0], alts[1], alts[2], alts[3]
    order = stv_elim_order_1d(alts)
    order_str = " > ".join(f"a{i+1}" for i in order)
    print(f"  alts: a1={a1:.4f}  a2={a2:.4f}  a3={a3:.4f}  a4={a4:.4f}")
    print(f"  elim order: {order_str}")
    print(f"  cond 1 (domain hi):  l <= (a1+a2)/2      = {(a1+a2)/2:.4f}")
    print(f"  cond 2 (hi):         l <= a2-(a4-a3)/2   = {a2-(a4-a3)/2:.4f}")
    print(f"  cond 3 (lo):         l >= a1-(a3-a2)/2   = {a1-(a3-a2)/2:.4f}")
    print(f"  cond 4 (hi):         l <= a2+a4-1        = {a2+a4-1:.4f}")
    lo = max(0.0, a1 - (a3 - a2) / 2)
    hi = min((a1 + a2) / 2, a2 - (a4 - a3) / 2, a2 + a4 - 1)
    print(f"  => feasible range: [{lo:.4f}, {hi:.4f}]  {'OK' if lo <= hi else 'INFEASIBLE'}")


if __name__ == "__main__":
    rng = np.random.default_rng()
    m = 5
    n_samples = 100000
    hits = 0
    hits2 = 0
    EPS = 1e-7
    original_winner = defaultdict(int)
    new_winner = defaultdict(int)
    for _ in range(n_samples):
        alts = np.sort(rng.uniform(0, 1, m))
        # if check_a3_wins_a4_last(alts):
        if check_a3_wins_a4_last_medium(alts):
        # if check_a3_wins_a4_last_strong(alts):
            hits += 1
            # print_conditions(alts)
            # lo = find_min_l(alts)
            lo = find_min_l(alts)
            if lo is not None:
                hits2 += 1
                # print(alts, lo)
                # print(f'orig elim order: {stv_elim_order_1d(alts)}')
                orig = stv_elim_order_1d(alts)
                # print(f'new elim order: {stv_elim_order_restricted(alts, lo+0.01)}')
                new = stv_elim_order_restricted(alts, lo + EPS)
                # print(f'Winners: orig:{orig[-1]}, new:{new[-1]}')
                original_winner[orig[-1]] += 1
                new_winner[new[-1]] += 1
                
    print(f"{hits}/{n_samples} samples satisfied the winner condition ({100*hits/n_samples:.1f}%)")
    print(f'{glob_cnt_patha=}')
    print(f'{glob_cnt_pathb=}')
    
    print(f"{hits2}/{hits} samples satisfied the sufficient condition ({100*hits2/hits:.1f}%)")

    print("\nOriginal winner distribution (voters on [0, 1]):")
    for alt, count in sorted(original_winner.items()):
        print(f"  a{alt+1}: {count}")

    print(f"\nNew winner distribution (voters on [l+{EPS}, 1]):")
    for alt, count in sorted(new_winner.items()):
        print(f"  a{alt+1}: {count}")
