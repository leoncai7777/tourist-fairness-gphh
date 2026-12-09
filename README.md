# tourist-fairness-gphh

**Learning the Fairness Trade-off in Tourist Trip Design: A Genetic Programming Hyper-Heuristic**

Leon Cai, Master of Artificial Intelligence, Victoria University of Wellington. Supervisor: Dr Fangfang Zhang.

When a visitor finishes a visit, a next-stop rule chooses where they go next. The rule weighs the visitor's satisfaction against fairness among attractions, that is, how evenly visits are spread over the sites. This project learns the rule with genetic programming (GP) and tests it in a simulator of whole days, built from Verona's city card records.

## Status (December 2026)

This is a new implementation. The single-objective and multi-objective experiments are done:

- one GP tree scores each feasible site, and the highest score wins;
- satisfaction of a visitor is R_v = (V(new route) − V(own route)) / A(own route), so 0 = as good as their own route (the earlier form 1 + … was dropped on 9 December 2026; a shift by 1 only, scaled results unchanged);
- two objectives, both minimised: f1 = 1 − R̃ and f2 = G̃, where R̃ is the day's mean R_v and G̃ the daily Gini Ĝ, both scaled so that LEAST is 0 and POP is 1 on the training days;
- single-objective GP minimises 0.5 f1 + 0.5 f2; weighted-sum GP (WSGP) uses six weights; NSGP-II keeps the non-dominated rules.
 The first version of the project (two-tree rules, 2019–2023 analyses) is kept at tag `step6-formal` and in the git history.

## Folders

| Path | Content |
|---|---|
| `src/data.py` | Cleaning, training/test split by ISO week, site statistics, opening hours, availability calendar, time budgets |
| `src/sim.py` | Simulation of one day: replay of the observed day, event engine, feasibility, crowding, V, R_v, Ĝ; reference rules POP, LEAST, observed order and random |
| `src/rule.py` | The 13 terminals, function set and GP operators |
| `src/search.py` | The GP search (single-objective and WSGP): one training day per generation, convergence monitor |
| `src/nsgp.py` | NSGP-II search: non-dominated sorting and crowding distance, parents and children merged each generation |
| `src/test_eval.py` | Single-objective rules and reference rules on the test days |
| `src/mo_test.py`, `src/mo_analysis.py` | NSGP-II fronts and WSGP rules on the test days; HV, IGD, Wilcoxon tests and figures (needs SciPy) |
| `src/rq2.py`, `src/rq2_vs.py` | RQ2: terminal contributions and votes for the NSGP-II knee rules and the single-objective rules (Zhang et al. 2021), and how VS changes the rules' choices |
| `src/rq3.py` | RQ3: price of fairness along the NSGP-II test fronts; mean $R_v$ and the share worse off by visitor group at the knee rules |
| `src/figures.py` | Convergence curve and the 5% convergence check |
| `tests/` | Unit tests on small hand-made cases: `python3 -m pytest tests -q` |
| `data/` | VeronaCard 2019 and how to get the walking times (`data/README.md`) |
| `outputs/` | Result summaries of the formal run (see below) |

## Requirements

- Python 3.11
- `pip install -r requirements.txt` (exact versions in `requirements-lock.txt`)

## Data

`data/verona/veronacard_2019_opendata.csv` is included (CC BY 4.0). The walking times (`poi_time_travel.csv`) come from [itinerary-drl](https://github.com/smigliorini/itinerary-drl). Their licence is not stated, so they are not copied here. Download them into `data/verona/` as shown in `data/README.md`.

## How to reproduce

Run from the repository root.

1. Prepare the data: `python3 src/data.py` (writes `data/verona/prepared/`)
2. GP search, 30 runs of 100 generations with population 500 (about 85 minutes with 12 processes): `python3 src/search.py --runs 1-30 --jobs 12`
3. Test: `python3 src/test_eval.py` (111 test days × 5 replicates, a few minutes)
4. Convergence curve and check: `python3 src/figures.py`
5. WSGP, one folder per weight: `python3 src/search.py --runs 1-30 --jobs 12 --weights 0.2,0.8 --out outputs/wsgp/w0.2_0.8` (and 0,1; 0.4,0.6; 0.6,0.4; 0.8,0.2; 1,0)
6. NSGP-II, 30 runs (about 2.5 hours with 12 processes): `python3 src/nsgp.py --runs 1-30 --jobs 12`
7. Multi-objective test (about 2.7 hours) and analysis: `python3 src/mo_test.py --jobs 12`, `python3 src/mo_test.py --part wsgp_curve` (about 5 minutes), then `python3 src/mo_analysis.py`
8. Rule analysis (RQ2): `python3 src/rq2.py --jobs 12` (about 20 minutes), `python3 src/rq2_vs.py --jobs 12` (a few minutes); writes `outputs/rq2/`
9. Satisfaction and who bears the losses (RQ3): `python3 src/rq3.py --jobs 12` (a few minutes); writes `outputs/rq3/`

Each day, rule and replicate gives the same result on every rerun.

## Results

All runs use population 500 and 100 generations. The single-objective run was repeated on 9 December 2026 with the mutation and initial population of Fangfang Zhang's ECJ code (github.com/fangfang-zhang/MTGP): grow mutation of depth 4, the root never a mutation point, no duplicate rules in the first population. Earlier runs, with the old mutation, are kept for comparison. Mean R_v columns in all saved files use the definition without the +1.

| File | Content |
|---|---|
| `outputs/search/bounds.json` | Mean R_v and Ĝ of LEAST and POP on the training days (the 0 and 1 of the scaling) |
| `outputs/search/run_XX.csv` (not committed, rebuilt by the search) | One row per generation; the last row's best rule is the run's rule |
| `outputs/search/final_rules.csv` | For comparison only: the rule chosen by scoring the last generation's 10 best rules on every training day |
| `outputs/test/summary.csv`, `test_log.txt` | Test means of every GP rule ("GP run" = the run's rule, "GP rescored run" = the comparison) and every reference rule (the log was written before the +1 was dropped) |
| `outputs/figures/convergence.png`, `.csv` | Median and quartiles over 30 runs of the best rule per generation, on 10 fixed training days |
| `outputs/wsgp/w*_*/` | WSGP: settings and final rules for each of the six weights |
| `outputs/nsgp/fronts_XX.csv`, `monitor_XX.csv` | NSGP-II: rank-1 rules at generations 0, 20, ..., 100; rank-1 rules on the 10 monitor days every 10 generations |
| `outputs/mo_test/` | Test objectives of every front and WSGP rule; `summary.txt`, `per_run.csv`, `curve_hv_igd.csv` |
| `outputs/figures/multi_objective_test_fronts.png`, `multi_objective_hv_igd.png`, `multi_objective_final_hv_igd.png` | Test fronts of the median-HV run of each method; test HV and IGD of both methods by generation (replicate 0); final test HV and IGD |
| `outputs/formal_log.txt`, `nsgp_formal_log.txt`, `mo_test_log.txt` | Logs of the runs |
| `outputs/pop500_old_mutation/`, `outputs/pop200/`, `outputs/gen50/` | Earlier single-objective runs with the old mutation: population 500; population 200 (`test/summary_last_generation.csv` has the last generation's best); population 200 with 50 generations |

Single-objective test results (111 days × 5 replicates; GP = mean (std) over 30 runs; lower fitness is better):

| Rule | Fitness | Mean R_v | Ĝ |
|---|---|---|---|
| POP | 0.503 | 0.152 | 0.658 |
| LEAST | 0.500 | −0.400 | 0.121 |
| Observed order | 0.495 | −0.062 | 0.443 |
| Random | 0.442 | −0.244 | 0.210 |
| GP, population 500 | 0.358 (0.023) | −0.073 (0.070) | 0.285 (0.064) |
| GP, population 500, old mutation | 0.352 (0.020) | −0.065 (0.057) | 0.286 (0.056) |
| GP, population 200, old mutation | 0.368 (0.020) | −0.043 (0.064) | 0.325 (0.067) |

GP rules are the best rule of each run's last generation; all 30 beat the random rule. The new and old mutation do not differ (Wilcoxon rank-sum test, p = 0.38); population 500 is better than 200 (p = 0.033). For comparison, scoring the last generation's 10 best rules on every training day and keeping the best gives 0.350 (0.018). The median convergence curve is 0.398 at generation 0, 0.344 at 50 and 0.338 at 100; it meets the 5% rule set before the runs (the last 10 generations give 3.5% of the total improvement).

Multi-objective test results (30 runs; HV with reference point (1.1, 1.1), IGD against the non-dominated points of both methods; Wilcoxon rank-sum test):

| | NSGP-II | WSGP | p |
|---|---|---|---|
| HV (higher is better) | 1.005 (0.015) | 0.677 (0.067) | 2.9e-11 |
| IGD (lower is better) | 0.021 (0.007) | 0.225 (0.039) | 2.9e-11 |
| Rules on the test front | 90.9 | 5.2 | |

The WSGP rules gather at the two ends: weights 0 to 0.4 on satisfaction give rules near LEAST, 0.6 to 1 near POP. In 27 of 30 runs the single-objective rule is dominated by the NSGP-II test front of the same run. Test HV of the NSGP-II rank-1 rules (median over runs) is 0.71 at generation 0, 0.97 at 40 and 1.01 at 100. The HV reference point is provisional.

## Licence

Code: MIT (`LICENSE`). Data: see `data/README.md`.
