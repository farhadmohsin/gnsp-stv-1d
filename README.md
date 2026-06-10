# The No-show Paradox in Single Transferable Vote under One-dimensional Preferences

---

### Core

| File | Description |
|---|---|
| `mip_no_show.py` | MIP formulation (Gurobi). Main contribution. `solve_group_no_show(votes)` returns the minimum abstention size and witness; `solve_no_show_for_target(votes, a, b)` solves one MIP for a fixed target winner `b`. |
| `test_compare.py` | Verifies correctness: runs both `solve_group_no_show` and the reference ILP (`ILP_STV_lexicographic`) from Mohsin et al. (2024) on random profiles and reports agree/disagree counts. |

### Experiments

| File | Description |
|---|---|
| `likelihood_vs_m.py` | Measures paradox likelihood vs. m (fixed n, 1 000 samples per m). Saves anonymised profiles and feasibility flags to a timestamped `.npy` file under `results/`. Edit the `__main__` block to change distribution, n, or m range. |
| `run_batch_likelihood.py` | Batch driver for `likelihood_vs_m`. Sweeps `(N, dist)` combinations; `--runs K` sets the target number of complete runs per combination; `--dist LABEL` restricts to one distribution. |
| `benchmark_runtime.py` | Measures solve time vs. m (fixed n=10, m=3..10, 100 profiles each). Saves results to a timestamped `.npy` file. |
| `sim_no_show_1d.py` | Simulation-based search for the paradox on 1D Euclidean profiles. For each sampled profile enumerates voter types and abstention sizes directly (no MIP). Saves in the same `.npy` format as `likelihood_vs_m.py`. |

### Continuous / analytical

| File | Description |
|---|---|
| `cont_1d_sim.py` | Analytical utilities for the continuous 1D Euclidean model. Alternatives drawn uniformly from (0,1). Contains helper predicates used to characterise when the paradox arises. Supports Proposition 1. |
| `fig_1d_preferences.py` | STV geometry on the 1D Euclidean domain: Voronoi-region construction, `stv_elim_order_1d` (used by `cont_1d_sim.py`), and per-round preference-segment figures. Supports Proposition 2. |
| `fig_sc_preferences.py` | Continuous single-crossing model on [0,1]: `generate_sc_domain`, `ranking_at_x`, `build_sc_segments`, and per-round figures. Analogue of `fig_1d_preferences.py` for SC profiles. Supports Proposition 3. |
| `singleCrossingDomains.py` | Enumerates all single-crossing domains for m alternatives via backtracking. Additionally implements a dynamic programming algorithm to count number of single-crossing domains with specific properties. Supports Proposition 3. |

### `utils/`

All files in this sub-directory are either directly reused or modified from the 
[farhadmohsin/AxiomVerification](https://github.com/farhadmohsin/AxiomVerification) repository.

## Dependencies

```
gurobipy       # Gurobi licence required
numpy
scipy
tqdm
pandas         # empirical_gnsp_by_type.py only
matplotlib     # fig_1d_preferences.py, fig_sc_preferences.py only
cvxopt         # utils/ilp_gp_gurobipy.py (reference ILP only)
```

The Gurobi licence path is read from `gurobiLic.json` at the repo root
(see `mip_no_show.py` lines 33–35).

---

## Quick start

```bash
# Single profile — MIP solver
python mip_no_show.py

# Correctness check against reference ILP (requires cvxopt + GLPK)
python test_compare.py

# Likelihood experiment (edit __main__ block to choose distribution / n / m)
python likelihood_vs_m.py

# Batch likelihood sweep
python run_batch_likelihood.py --runs 5 --dist impartial_culture

# Runtime benchmark
python benchmark_runtime.py
```

Results are written to `results/<timestamp>_<label>/` as `.npy` files
(one array of `[m, label, sample_results]` per run).
