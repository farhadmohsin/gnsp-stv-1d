"""
MIP formulation for the Group No-Show Paradox under STV with lexicographic tiebreaking.

Lexicographic tiebreaking (matches voting_utils.STV_helper):
    Among active candidates tied for minimum first-place score,
    the one with the HIGHEST index is eliminated.

Setup:
    - Original STV winner is a (precomputed).
    - For each target alternative b != a, one MIP is solved.
    - Only voters with preference b > a may abstain.
    - For voter type j with b > a: x[j] = number who participate (0 <= x[j] <= n_j).
    - Objective: minimize total abstentions = sum_j (n_j - x[j]).

Rounds are 0-indexed in code (r = 0 .. m-2), corresponding to rounds 1 .. m-1
in the written formulation.

Notation (0-indexed):
    rank_j[c]      : position of candidate c in voter type j's ranking (0 = most preferred)
    ranking_j[pos] : candidate at position pos in voter type j's ranking
    elim_by[c, r]  : 1 if c is eliminated in some round <= r
    P[j, kp, r]    : 1 if all candidates at positions 0..kp in ranking j are eliminated
                     strictly BEFORE round r (i.e., in rounds 0..r-1).
                     Only defined for r >= 1; no transfers occur in round 0.
"""

import sys
import os
import numpy as np
import gurobipy as gp
from gurobipy import GRB

env = gp.Env()

from utils.voting_utils import (
    STV_winner, gen_pref_profile,
    lexicographic_tiebreaking, anonymize_pref_profile,
)


# ---------------------------------------------------------------------------
# single-target MIP
# ---------------------------------------------------------------------------

def solve_no_show_for_target(votes, a, b, time_limit=300, verbose=True, gp_env=None):
    """
    Minimum abstentions from b>a voters that make b the STV winner.

    Parameters
    ----------
    votes      : np.ndarray (n, m)
    a          : original STV winner (int)
    b          : target winner (int, b != a)
    time_limit : Gurobi time limit in seconds
    verbose    : show Gurobi log

    Returns
    -------
    dict with keys: feasible, target, original, abstentions, x_vals, e_vals
    """
    n_total, m = votes.shape
    _, _, _, _, anon_votes = anonymize_pref_profile(votes)

    # Parse voter types --------------------------------------------------
    types = []
    for av in anon_votes:
        count   = int(av[0])
        ranking = [int(v) for v in av[1]]          # ranking[pos] = alt at pos (0-indexed)
        rank    = {ranking[pos]: pos for pos in range(m)}   # rank[c] = position of c
        types.append({
            "count":       count,
            "ranking":     ranking,
            "rank":        rank,
            "b_preferred": rank[b] < rank[a],       # voter prefers b over a
        })
    J = len(types)

    # Model --------------------------------------------------------------
    model = gp.Model(f"no_show_b{b}", env=gp_env)
    model.setParam("OutputFlag", int(verbose))
    model.setParam("TimeLimit", time_limit)

    # ---- decision variables ----

    # x[j] : participating voters from type j  (only for b_preferred types)
    x = {
        j: model.addVar(vtype=GRB.INTEGER, lb=0, ub=types[j]["count"], name=f"x_{j}")
        for j in range(J) if types[j]["b_preferred"]
    }

    # e[c, r] : 1 if candidate c eliminated in round r  (r = 0..m-2)
    e = model.addVars(m, m - 1, vtype=GRB.BINARY, name="e")

    # ---- auxiliary variables ----

    # elim_by[c, r] : 1 if c eliminated in some round <= r
    elim_by = model.addVars(m, m - 1, vtype=GRB.BINARY, name="eb")

    # active_before[c, r] : 1 if c is not yet eliminated before round r
    active_before = model.addVars(m, m - 1, vtype=GRB.BINARY, name="ab")

    # conj[c, cp, r] : e[c,r]=1  AND  active_before[cp,r]=1
    conj = model.addVars(m, m, m - 1, vtype=GRB.BINARY, name="conj")

    # P[j, kp, r] : all candidates at positions 0..kp in ranking j eliminated by r
    #   base case kp=0 : reuse elim_by (no new variable)
    #   kp >= 1        : new binary variable via addGenConstrAnd
    P = {}

    # vp[j, kp, r] : linearisation of x[j] * P[j, kp, r]  (b_preferred types only)
    vp = {}

    # score_var[c, r] : STVscore(c, r)  — integer variable
    score_var = model.addVars(m, m - 1, vtype=GRB.INTEGER, lb=0, ub=n_total, name="sc")

    model.update()

    # ---- constraints ----

    # 1. elim_by[c, r] = sum_{j=0}^{r} e[c, j]
    for c in range(m):
        for r in range(m - 1):
            model.addConstr(
                elim_by[c, r] == gp.quicksum(e[c, j] for j in range(r + 1)),
                name=f"eb_{c}_{r}"
            )

    # 2. Exactly one non-b candidate eliminated per round
    for r in range(m - 1):
        model.addConstr(
            gp.quicksum(e[c, r] for c in range(m) if c != b) == 1,
            name=f"one_elim_{r}"
        )

    # 3. b is never eliminated
    model.addConstr(
        gp.quicksum(e[b, r] for r in range(m - 1)) == 0,
        name="b_survives"
    )

    # 4. Each non-b candidate eliminated exactly once
    for c in range(m):
        if c != b:
            model.addConstr(
                gp.quicksum(e[c, r] for r in range(m - 1)) == 1,
                name=f"elim_once_{c}"
            )

    # 5. active_before[c, r] : c not eliminated before round r
    #    round 0 : all candidates active
    for c in range(m):
        model.addConstr(active_before[c, 0] == 1, name=f"ab_init_{c}")
        for r in range(1, m - 1):
            model.addConstr(
                active_before[c, r] == 1 - elim_by[c, r - 1],
                name=f"ab_{c}_{r}"
            )

    # 6. conj[c, cp, r] = e[c,r]  AND  active_before[cp, r]
    for c in range(m):
        for cp in range(m):
            if cp == c:
                continue
            for r in range(m - 1):
                model.addGenConstrAnd(
                    conj[c, cp, r], [e[c, r], active_before[cp, r]],
                    name=f"conj_{c}_{cp}_{r}"
                )

    # 7. P[j, kp, r] auxiliary variables  (bottom-up product)
    #    P[j, kp, r] = 1 iff all candidates at positions 0..kp in ranking j are
    #    eliminated strictly BEFORE round r (in rounds 0..r-1).
    #    Only built for r >= 1; no transfers exist in round 0 (nothing eliminated yet).
    for j, t in enumerate(types):
        ranking = t["ranking"]
        for r in range(1, m - 1):                        # r = 1..m-2
            P[j, 0, r] = elim_by[ranking[0], r - 1]     # base: eliminated before round r
            for kp in range(1, m - 1):
                pvar = model.addVar(vtype=GRB.BINARY, name=f"P_{j}_{kp}_{r}")
                model.addGenConstrAnd(
                    pvar, [P[j, kp - 1, r], elim_by[ranking[kp], r - 1]],
                    name=f"Pand_{j}_{kp}_{r}"
                )
                P[j, kp, r] = pvar

    model.update()

    # 8. vp[j, kp, r] = x[j] * P[j, kp, r]  for b_preferred types
    #    P is binary, so this is a simple if-else on P:
    #        P = 1  →  vp = x[j]
    #        P = 0  →  vp = 0
    #    Only for r >= 1 (P is not defined for r = 0).
    for j, t in enumerate(types):
        if not t["b_preferred"]:
            continue
        n_j = t["count"]
        for r in range(1, m - 1):                        # r = 1..m-2
            for kp in range(m - 1):
                vpvar = model.addVar(vtype=GRB.INTEGER, lb=0, ub=n_j, name=f"vp_{j}_{kp}_{r}")
                model.addGenConstrIndicator(P[j, kp, r], True,  vpvar == x[j])
                model.addGenConstrIndicator(P[j, kp, r], False, vpvar == 0)
                vp[j, kp, r] = vpvar

    model.update()

    # 9. score_var[c, r] = STVscore(c, r)
    #
    #    STVscore(c, r) = (1 - elim_before[c, r]) * (direct + transfer)
    #
    #    elim_before[c, r] = "c eliminated strictly before round r"
    #                      = elim_by[c, r-1]  for r >= 1
    #                      = 0                for r  = 0  (all active before first round)
    #
    #    direct   = sum of participating count for types with c ranked 1st (pos=0)
    #    transfer = sum of participating count * P[j, pos-1, r]
    #               for types where 1 <= pos <= r  (pos = rank_j[c])
    #               (condition 1 <= pos <= r is False for r=0, so no transfer terms)
    #
    #    Linearisation of binary * integer  (let inner = direct + transfer):
    #      r = 0 : score_var == inner  (elim_before = 0, all candidates active)
    #      r >= 1: score_var <= inner
    #              score_var <= n_total * (1 - elim_by[c, r-1])
    #              score_var >= inner - n_total * elim_by[c, r-1]
    for c in range(m):
        for r in range(m - 1):
            terms = []
            for j, t in enumerate(types):
                pos = t["rank"][c]          # 0-indexed position of c in ranking j
                n_j = t["count"]

                if pos == 0:
                    # Direct vote: c is ranked first
                    terms.append(x[j] if t["b_preferred"] else n_j)

                elif 1 <= pos <= r:
                    # Transferred vote: all pos candidates above c eliminated before round r
                    if t["b_preferred"]:
                        terms.append(vp[j, pos - 1, r])
                    else:
                        terms.append(n_j * P[j, pos - 1, r])

            inner = gp.quicksum(terms) if terms else gp.LinExpr(0)

            if r == 0:
                # All candidates active before round 0; score equals inner directly
                model.addConstr(score_var[c, r] == inner,
                                name=f"sc_r0_{c}")
            else:
                eb = elim_by[c, r - 1]      # eliminated strictly before round r
                model.addConstr(score_var[c, r] <= inner,                          name=f"sc_ub1_{c}_{r}")
                model.addConstr(score_var[c, r] <= n_total * (1 - eb),             name=f"sc_ub2_{c}_{r}")
                model.addConstr(score_var[c, r] >= inner - n_total * eb,           name=f"sc_lb_{c}_{r}")

    # 10. Elimination rule with lexicographic tiebreaking
    #
    #     If e[c, r] = 1  AND  c' is still active:
    #       c' < c  (c lex-after  c') : score(c, r) <= score(c', r)       equality ok
    #       c' > c  (c lex-before c') : score(c, r) <= score(c', r) - 1   strict
    for r in range(m - 1):
        for c in range(m):
            for cp in range(m):
                if cp == c:
                    continue
                if cp < c:
                    model.addGenConstrIndicator(
                        conj[c, cp, r], True,
                        score_var[c, r] - score_var[cp, r], GRB.LESS_EQUAL, 0,
                        name=f"elim_le_{c}_{cp}_{r}"
                    )
                else:
                    model.addGenConstrIndicator(
                        conj[c, cp, r], True,
                        score_var[c, r] - score_var[cp, r], GRB.LESS_EQUAL, -1,
                        name=f"elim_lt_{c}_{cp}_{r}"
                    )

    # ---- objective ----
    model.setObjective(
        gp.quicksum(types[j]["count"] - x[j] for j in x),
        GRB.MINIMIZE
    )

    model.write(f"no_show_b{b}.lp")
    model.optimize()

    if model.SolCount == 0:
        return {"feasible": False, "target": b, "original": a}

    return {
        "feasible":    True,
        "target":      b,
        "original":    a,
        "abstentions": int(round(model.ObjVal)),
        "x_vals":      {j: int(round(x[j].X)) for j in x},
        "e_vals":      {(c, r): int(round(e[c, r].X))
                        for c in range(m) for r in range(m - 1)},
        "anon_votes":  anon_votes,
    }


# ---------------------------------------------------------------------------
# outer loop: try every non-winning alternative as target
# ---------------------------------------------------------------------------

def solve_group_no_show(votes, time_limit=300, verbose=False, fullquiet=False):
    """
    Run one MIP per alternative b != a.  Return the result with fewest abstentions.
    verbose   : show Gurobi log
    fullquiet : suppress all print statements in this function
    """
    n_total, m = votes.shape
    winner_list, _ = STV_winner(votes)
    a = np.min(winner_list)
    if not fullquiet:
        print(f"Original STV winner: {a}")

    best = None
    for b in range(m):
        if b == a:
            continue
        if not fullquiet:
            print(f"\n--- Target b={b} ---")
        res = solve_no_show_for_target(votes, a, b,
                                       time_limit=time_limit, verbose=verbose,
                                       gp_env=env)
        if res["feasible"]:
            if not fullquiet:
                print(f"  Abstentions needed: {res['abstentions']}")
            if best is None or res["abstentions"] < best["abstentions"]:
                best = res
        else:
            if not fullquiet:
                print("  Infeasible (no paradox for this target)")

    if not fullquiet:
        if best:
            print(f"\nMinimum no-show group: {best['abstentions']} voter(s), "
                  f"new winner={best['target']}")
        else:
            print("\nNo group no-show paradox exists for this profile.")

    return best, a


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(0)
    n, m = 20, 4
    votes = gen_pref_profile(n, m)
    print("Preference profile (rows=voters):\n", votes)
    solve_group_no_show(votes)
