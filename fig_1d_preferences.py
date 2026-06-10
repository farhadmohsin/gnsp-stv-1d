"""
Figure: 1D preference segments across STV rounds.

Samples m alternatives uniformly from (0,1). In each STV round the active
candidate with the smallest Voronoi region is eliminated (ties broken by
highest index, matching lexicographic tiebreaking). Produces m-1 side-by-side
panels, one per round, showing which active alternative each voter on [0,1]
is effectively voting for (their closest active alternative). Color encodes
active top choice; each panel's legend lists the full preference ranking for
every distinct colored region.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def ranking_at(x, alts, active):
    """Return active alt indices sorted closest-to-farthest from x."""
    return tuple(sorted(active, key=lambda i: abs(alts[i] - x)))


def build_segments(alts, active):
    """
    Return list of (lo, hi, ranking) covering [0, 1].
    active: collection of alt indices still in play.
    Breakpoints are midpoints of every pair of active alternatives.
    """
    active_sorted = sorted(active, key=lambda i: alts[i])
    positions = alts[active_sorted]
    k = len(active_sorted)
    bps = sorted({(positions[i] + positions[j]) / 2
                  for i in range(k)
                  for j in range(i + 1, k)})
    boundaries = [0.0] + bps + [1.0]
    segments = []
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        ranking = ranking_at((lo + hi) / 2, alts, active)
        segments.append((lo, hi, ranking))
    return segments


def stv_elim_order_1d(alts):
    """
    Geometric STV on [0,1] with uniform voters.
    Each round eliminates the active candidate with the smallest Voronoi
    region (ties broken by highest index = lexicographic tiebreaking).
    Returns alt indices from first eliminated to winner (last entry).
    """
    active = list(range(len(alts)))
    order = []
    while len(active) > 1:
        srt = sorted(active, key=lambda i: alts[i])
        pos = alts[srt]
        lengths = {}
        for j, idx in enumerate(srt):
            lo = 0.0 if j == 0 else (pos[j - 1] + pos[j]) / 2
            hi = 1.0 if j == len(srt) - 1 else (pos[j] + pos[j + 1]) / 2
            lengths[idx] = hi - lo
        min_len = min(lengths.values())
        losers = [idx for idx, l in lengths.items() if abs(l - min_len) < 1e-12]
        eliminated = max(losers)
        order.append(eliminated)
        active.remove(eliminated)
    order.append(active[0])
    return order


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

LINE_Y       = 0.28
LINE_LW      = 10
TICK_HALF    = 0.06
BP_TICK_HALF = 0.10
LABEL_Y      = LINE_Y - TICK_HALF - 0.04


def draw_round(ax, alts, active, color_of_alt):
    """
    Draw one STV-round preference line onto ax.
    Returns list of legend patch handles (one per unique ranking, left-to-right).
    """
    active_segments = build_segments(alts, active)

    for lo, hi, ranking in active_segments:
        ax.plot([lo, hi], [LINE_Y, LINE_Y],
                color=color_of_alt[ranking[0]], linewidth=LINE_LW,
                solid_capstyle="butt", zorder=2)

    # Thin baseline
    ax.plot([0, 1], [LINE_Y, LINE_Y], color="black", linewidth=1.0, zorder=1)

    # Ticks at current-round breakpoints only (no eliminated-alt midpoints)
    for lo, _, _ in active_segments[1:]:
        ax.plot([lo, lo], [LINE_Y - BP_TICK_HALF, LINE_Y + BP_TICK_HALF],
                color="black", linewidth=1.0, zorder=3)

    # Ticks and labels for active alternatives
    for i in sorted(active):
        pos = alts[i]
        ax.plot([pos, pos], [LINE_Y - TICK_HALF, LINE_Y + TICK_HALF],
                color="black", linewidth=2.0, zorder=4)
        ax.text(pos, LABEL_Y, f"$a_{{{i+1}}}$",
                ha="center", va="top", fontsize=11)

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0.0, 0.95)
    ax.axis("off")

    # One legend patch per unique ranking, preserving left-to-right segment order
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

def plot_stv_rounds(m=4, seed=42, save_path="fig_1d_preferences.pdf"):
    rng = np.random.default_rng(seed)

    # TODO: Change this if you need predetermined alternatives
    alts = np.sort(rng.uniform(0, 1, m))
    elim_order = stv_elim_order_1d(alts)

    cmap = plt.cm.tab10
    color_of_alt = {i: cmap(i) for i in range(m)}

    n_rounds = m - 1
    fig, axes = plt.subplots(1, n_rounds, figsize=(n_rounds * 3.2, 2.8))
    if n_rounds == 1:
        axes = [axes]

    for r, ax in enumerate(axes):
        active = set(range(m)) - set(elim_order[:r])
        handles = draw_round(ax, alts, active, color_of_alt)
        ax.set_title(f"Round {r + 1}", loc="left", fontsize=10, pad=3)
        ax.legend(handles=handles, fontsize=7.5,
                  loc="upper left",
                  frameon=True, title="rankings", title_fontsize=7.5,
                  handlelength=1.0, borderpad=0.4, labelspacing=0.3)

    plt.tight_layout(pad=0.4)
    plt.savefig(save_path, bbox_inches="tight")
    print(f"Saved to {save_path}")
    plt.show()


if __name__ == "__main__":
    plot_stv_rounds(m=4, seed=42)
