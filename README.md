# tourist-fairness-gphh

**Learning the Fairness Trade-off in Tourist Trip Design: A Genetic Programming Hyper-Heuristic**

Leon Cai, Master of Artificial Intelligence, Victoria University of Wellington. Supervisor: Dr Fangfang Zhang.

When a visitor finishes a visit, a next-stop rule chooses where they go next. The rule weighs the visitor's satisfaction against fairness among attractions, that is, how evenly visits are spread over the sites. This project learns the rule with genetic programming (GP) and tests it in a simulator of whole days, built from Verona's city card records.

## Status (December 2026)

This is a new implementation. The single-objective experiment is done:

- one GP tree scores each feasible site, and the highest score wins;
- fitness = 0.5 (1 − R̃) + 0.5 G̃, minimised. R̃ is the mean satisfaction ratio R_v and G̃ is the daily Gini Ĝ, both scaled so that the LEAST rule is 0 and the POP rule is 1 on the training days.

A multi-objective version may follow. The first version of the project (two-tree rules, 2019–2023 analyses) is kept at tag `step6-formal` and in the git history.

## Folders

| Path | Content |
|---|---|
| `src/data.py` | Cleaning, training/test split by ISO week, site statistics, opening hours, availability calendar, time budgets |
| `src/sim.py` | Simulation of one day: replay of the observed day, event engine, feasibility, crowding, V, R_v, Ĝ; reference rules POP, LEAST, observed order and random |
| `src/rule.py` | The 13 terminals, function set and GP operators |
| `src/search.py` | The GP search: one training day per generation, convergence monitor, choice of the final rule |
| `src/test_eval.py` | Final rules and reference rules on the test days |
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
2. GP search, 30 runs of 100 generations with population 200 (about 35 minutes with 12 processes): `python3 src/search.py --runs 1-30 --jobs 12`
3. Test: `python3 src/test_eval.py` (111 test days × 5 replicates, a few minutes)
4. Convergence curve and check: `python3 src/figures.py`

Each day, rule and replicate gives the same result on every rerun.

## Results

The formal run used the code at tag `single-formal` with `--generations 100`. Since then the default has been changed to 100 and the docs and tests have been updated; the code that the results depend on is unchanged.

| File | Content |
|---|---|
| `outputs/search/bounds.json` | Mean R_v and Ĝ of LEAST and POP on the training days (the 0 and 1 of the scaling) |
| `outputs/search/settings.json`, `final_rules.csv` | Settings, and each run's final rule with its training fitness |
| `outputs/test/summary.csv` | Test means of every final rule and every reference rule |
| `outputs/figures/convergence.png`, `.csv` | Median and quartiles over 30 runs of the best rule per generation, on 10 fixed training days |
| `outputs/formal_log.txt` | Log of the run |
| `outputs/gen50/` | The same files for an earlier run of 50 generations. It did not meet the convergence rule, which is why 100 generations were run |

Test results (111 days × 5 replicates; GP = mean (std) over 30 runs; lower fitness is better):

| Rule | Fitness | Mean R_v | Ĝ |
|---|---|---|---|
| POP | 0.503 | 1.152 | 0.658 |
| LEAST | 0.500 | 0.600 | 0.121 |
| Observed order | 0.495 | 0.938 | 0.443 |
| Random | 0.442 | 0.756 | 0.210 |
| GP | 0.363 (0.017) | 0.960 (0.048) | 0.322 (0.051) |

The convergence rule was fixed before the run: the last 10 generations must give less than 5% of the total improvement in the median curve. The 100-generation run gives 3.2%; the 50-generation run gave 10.2%.

## Licence

Code: MIT (`LICENSE`). Data: see `data/README.md`.
