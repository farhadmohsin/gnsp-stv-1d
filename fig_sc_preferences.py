"""
Figure: 1D single-crossing preference segments across STV rounds.

Generates a random single-crossing domain on [0,1]: voters are placed on [0,1]
and m(m-1)/2 threshold points define where adjacent alternatives swap. Rankings
evolve from identity (a_1 > ... > a_m) to reverse (a_m > ... > a_1). Produces
m-1 side-by-side panels, one per STV round, colored by active top choice.
Each panel's legend lists the distinct preference rankings.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from collections import defaultdict


# ---------------------------------------------------------------------------
# Single-crossing domain
# ---------------------------------------------------------------------------

def generate_sc_domain(m, rng):
    """
    Generate a random single-crossing domain.
    Returns list of (i, j, t) sorted by t, where i < j are 0-indexed alt
    indices and t in (0,1) is the threshold where a_i and a_j swap
    (a_i preferred before t; a_j preferred after t).
    """
    n_swaps = m * (m - 1) // 2
    t_values = np.sort(rng.uniform(0, 1, n_swaps))

    ranking = list(range(m))
    target = list(range(m - 1, -1, -1))
    swap_sequence = []

    while ranking != target:
        candidates = [k for k in range(len(ranking) - 1) if ranking[k] < ranking[k + 1]]
        k = int(rng.choice(candidates))
        i, j = ranking[k], ranking[k + 1]
        swap_sequence.append((min(i, j), max(i, j)))
        ranking[k], ranking[k + 1] = ranking[k + 1], ranking[k]

    return [(i, j, float(t_values[idx])) for idx, (i, j) in enumerate(swap_sequence)]


def ranking_at_x(x, thresholds, m):
    """Full ranking of all m alts at voter position x. Thresholds must be sorted by t."""
    ranking = list(range(m))
    for i, j, t in thresholds:
        if t > x:
            break
        pi, pj = ranking.index(i), ranking.index(j)
        ranking[pi], ranking[pj] = ranking[pj], ranking[pi]
    return tuple(ranking)


def build_sc_segments(thresholds, m, active=None):
    """
    Return list of (lo, hi, ranking) covering [0, 1].
    Rankings are filtered to active candidates; adjacent equal-ranked segments merged.
    """
    active_set = set(range(m)) if active is None else set(active)
    t_vals = sorted({t for _, _, t in thresholds})
    boundaries = [0.0] + t_vals + [1.0]

    raw = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        if hi - lo < 1e-12:
            continue
        full = ranking_at_x((lo + hi) / 2, thresholds, m)
        filtered = tuple(r for r in full if r in active_set)
        raw.append((lo, hi, filtered))

    merged = []
    for seg in raw:
        if merged and merged[-1][2] == seg[2]:
            merged[-1] = (merged[-1][0], seg[1], seg[2])
        else:
            merged.append(list(seg))
    return [tuple(s) for s in merged]


def stv_elim_order_sc(thresholds, m):
    """
    STV elimination order for single-crossing domain on [0,1].
    First-place votes proportional to interval length.
    Tiebreaking: highest index eliminated.
    Returns alt indices from first eliminated to winner (last).
    """
    active = list(range(m))
    order = []

    while len(active) > 1:
        segments = build_sc_segments(thresholds, m, active)
        vote_share = {c: 0.0 for c in active}
        for lo, hi, ranking in segments:
            if ranking:
                vote_share[ranking[0]] += hi - lo

        min_share = min(vote_share.values())
        losers = [c for c in active if abs(vote_share[c] - min_share) < 1e-12]
        eliminated = max(losers)
        order.append(eliminated)
        active = [c for c in active if c != eliminated]

    order.append(active[0])
    return order


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

LINE_Y       = 0.36
LINE_LW      = 10
TICK_HALF    = 0.055
BP_TICK_HALF = 0.09
LABEL_Y      = LINE_Y - TICK_HALF - 0.03   # 0.275


def draw_round_sc(ax, thresholds, m, active, color_of_alt):
    """
    Draw one STV-round preference line for a single-crossing domain.
    Returns list of legend patch handles (one per unique ranking, left-to-right).
    """
    t_to_ij = {t: (i, j) for i, j, t in thresholds}
    active_segments = build_sc_segments(thresholds, m, active)

    for lo, hi, ranking in active_segments:
        ax.plot([lo, hi], [LINE_Y, LINE_Y],
                color=color_of_alt[ranking[0]], linewidth=LINE_LW,
                solid_capstyle="butt", zorder=2)

    ax.plot([0, 1], [LINE_Y, LINE_Y], color="black", linewidth=1.0, zorder=1)

    # Ticks and t_{ij} labels at active boundaries only
    for lo, _, _ in active_segments[1:]:
        ax.plot([lo, lo], [LINE_Y - BP_TICK_HALF, LINE_Y + BP_TICK_HALF],
                color="black", linewidth=1.0, zorder=3)
        if lo in t_to_ij:
            i, j = t_to_ij[lo]
            ax.text(lo, LABEL_Y, f"$t_{{{i+1}{j+1}}}$",
                    ha="center", va="top", fontsize=9)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.14, 0.82)
    ax.axis("off")

    handles = []
    seen = set()
    for _, _, ranking in active_segments:
        if ranking not in seen:
            seen.add(ranking)
            label = " $\\succ$ ".join(f"$a_{{{r+1}}}$" for r in ranking)
            handles.append(mpatches.Patch(facecolor=color_of_alt[ranking[0]], label=label))
    return handles


# ---------------------------------------------------------------------------
# Main figure
# ---------------------------------------------------------------------------

def plot_sc_rounds(m=3, seed=42, save_path="fig_sc_preferences.pdf", thresholds = None):
    rng = np.random.default_rng(seed)

    if(not(thresholds)):
        thresholds = generate_sc_domain(m, rng)
    elim_order = stv_elim_order_sc(thresholds, m)

    cmap = plt.cm.tab10
    color_of_alt = {i: cmap(i) for i in range(m)}

    n_rounds = m - 1
    fig, axes = plt.subplots(1, n_rounds, figsize=(n_rounds * 2.8, 2.0))
    if n_rounds == 1:
        axes = [axes]

    for r, ax in enumerate(axes):
        active = set(range(m)) - set(elim_order[:r])
        handles = draw_round_sc(ax, thresholds, m, active, color_of_alt)
        ax.set_title(f"Round {r + 1}", loc="left", fontsize=9, pad=2)
        ax.legend(handles=handles, fontsize=7,
                  loc="upper left",
                  frameon=True, title="rankings", title_fontsize=7,
                  handlelength=0.9, borderpad=0.3, labelspacing=0.2)

    alt_handles = [
        mpatches.Patch(facecolor=color_of_alt[i], label=f"$a_{{{i+1}}}$")
        for i in range(m)
    ]
    fig.legend(handles=alt_handles,
               loc="lower center", ncol=m,
               fontsize=8.5, frameon=True, handlelength=1.0,
               borderpad=0.3, labelspacing=0.3,
               bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(pad=0.3, rect=[0, 0.12, 1, 1])
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved to {save_path}")
    plt.show()
    return thresholds


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------

def stv_elim_order_sc_right(thresholds, m, right=1.0):
    """
    STV on [0, right] for a single-crossing domain.
    Identical to stv_elim_order_sc but restricts the voter interval to [0, right].
    """
    active = list(range(m))
    order = []
    while len(active) > 1:
        active_set = set(active)
        t_vals = sorted({t for _, _, t in thresholds if t < right})
        boundaries = [0.0] + t_vals + [right]
        vote_share = {c: 0.0 for c in active}
        for lo, hi in zip(boundaries[:-1], boundaries[1:]):
            if hi - lo < 1e-12:
                continue
            full = ranking_at_x((lo + hi) / 2, thresholds, m)
            filtered = [r for r in full if r in active_set]
            if filtered:
                vote_share[filtered[0]] += hi - lo
        min_share = min(vote_share.values())
        losers = [c for c in active if abs(vote_share[c] - min_share) < 1e-12]
        eliminated = max(losers)
        order.append(eliminated)
        active = [c for c in active if c != eliminated]
    order.append(active[0])
    return order


def simulate_sc_3alt(n_samples=100_000, seed=None):
    """
    Sample threshold triplets by drawing 3 values ~ Uniform[0,1] and sorting
    them so that t_12 < t_13 < t_23 always holds (all profiles are valid SC).
    SC swap order: (1,2) -> (1,3) -> (2,3).

    Profile conditions (1a-1c):
      1a: t_23 <= 2*t_12
      1b: t_23 < 1/2*(1 + t_12)
      1c: t_13 >= 1/2

    Abstention feasibility: exists l in [0, 1-t_23] satisfying
      2a: 2*t_23 - t_12 >= 1 - l  =>  l >= 1 - 2*t_23 + t_12
      2b: t_12 < 1/2*(1 - l)      =>  l < 1 - 2*t_12

    Reports counts and winner distributions for original [0,1]
    and abstained [0, 1-l] electorates (smallest feasible l used).
    """
    rng = np.random.default_rng(seed)

    hits_profile = 0
    hits_abstain = 0
    original_winner = defaultdict(int)
    new_winner      = defaultdict(int)

    for _ in range(n_samples):
        t_12, t_13, t_23 = np.sort(rng.uniform(0, 1, 3))

        if t_23 > 2 * t_12:            # 1a
            continue
        if t_23 >= 0.5 * (1 + t_12):  # 1b
            continue
        if t_13 < 0.5:                 # 1c
            continue
        hits_profile += 1

        lo_l = max(0.0, 1 - 2 * t_23 + t_12)  # from 2a
        hi_l = min(1 - t_23, 1 - 2 * t_12)    # from domain and 2b (strict)
        if lo_l >= hi_l:
            continue
        hits_abstain += 1

        l = lo_l
        thresholds = [(0, 1, t_12), (0, 2, t_13), (1, 2, t_23)]
        orig_order = stv_elim_order_sc(thresholds, m=3)
        new_order  = stv_elim_order_sc_right(thresholds, m=3, right=1 - l)

        original_winner[orig_order[-1]] += 1
        new_winner[new_order[-1]]       += 1

    print(f"{hits_profile}/{n_samples} satisfied profile conditions 1a-1c: "
          f"{100*hits_profile/n_samples:.1f}%")
    print(f"{hits_abstain}/{hits_profile} satisfied abstention conditions 2a-2b: "
          f"{100*hits_abstain/max(hits_profile, 1):.1f}%")

    print("\nOriginal winner distribution (electorate [0, 1]):")
    for alt, count in sorted(original_winner.items()):
        print(f"  a{alt+1}: {count}")

    print(f"\nNew winner distribution (electorate [0, 1-l]):")
    for alt, count in sorted(new_winner.items()):
        print(f"  a{alt+1}: {count}")


if __name__ == "__main__":
    simulate_sc_3alt(n_samples=100_000, seed=0)
    # thresholds = plot_sc_rounds(m=3, seed=42, thresholds=[(1, 2, 0.25),
    #                                                       (0, 2, 0.5),
    #                                                       (0, 1, 0.75)])
