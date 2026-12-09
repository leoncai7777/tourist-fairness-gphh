"""
Test evaluation for the multi-objective runs, done once after the search.

- "final": every rank-1 rule of each NSGP-II run's last generation, and each WSGP run's rule (the
  best rule of the last generation, one per weight), on every test day, replicates 0-4;
- "curve": the NSGP-II rank-1 rules saved at generations 0, 20, 40, 60, 80, on every test day,
  replicate 0 only (generation 100 is taken from "final", replicate 0), for the test HV/IGD curves;
- "wsgp_curve": the same for WSGP, the best rule of each weight at generations 0, 20, ..., 80.

Objectives are those of the search, f1 = 1 - R~ and f2 = G~ on the LEAST/POP scaling of the
training days, averaged over the days (and replicates) of the test set.

Run from the repository root:  python3 src/mo_test.py --jobs 12 [--part final|curve]
Writes outputs/mo_test/final.csv and outputs/mo_test/curve.csv: one row per rule and replicate.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import nsgp
import rule
import search
import sim
import test_eval

ROOT = Path(__file__).resolve().parents[1] / "outputs"
OUT = ROOT / "mo_test"
WEIGHTS = ["w0_1", "w0.2_0.8", "w0.4_0.6", "w0.6_0.4", "w0.8_0.2", "w1_0"]
CURVE_GENERATIONS = [0, 20, 40, 60, 80]
_days = None


def _load():
    global _days
    world = sim.World.load()
    _days = [world.day(d) for d in test_eval.test_dates()]


def evaluate(job):
    """Mean f1, f2 over the test days for one rule, one row per replicate."""
    text, replicates = job
    b = json.loads((search.OUT / "bounds.json").read_text())
    policy = rule.GPPolicy(rule.from_text(text))
    rows = []
    for rep in replicates:
        F = [nsgp.objectives(*_result(day, policy, rep), b) for day in _days]
        f1, f2 = np.mean(F, axis=0)
        rows.append({"rule": text, "replicate": rep, "f1": f1, "f2": f2})
    return rows


def _result(day, policy, rep):
    res = sim.simulate(day, policy, rep)
    return res.mean_r, res.g_hat


def nsgp_fronts():
    return pd.concat([pd.read_csv(f) for f in sorted((ROOT / "nsgp").glob("fronts_*.csv"))])


def wsgp_rules():
    rows = []
    for w in WEIGHTS:
        for f in sorted((ROOT / "wsgp" / w).glob("run_*.csv")):
            last = pd.read_csv(f).iloc[-1]
            rows.append({"weights": w, "run": int(f.stem[-2:]), "rule": last.best_rule})
    return pd.DataFrame(rows)


def wsgp_curve_rules():
    """WSGP: the best rule of each weight and run at generations 0, 20, ..., 80 (100 is the final rule)."""
    rows = []
    for w in WEIGHTS:
        for f in sorted((ROOT / "wsgp" / w).glob("run_*.csv")):
            d = pd.read_csv(f)
            for g in CURVE_GENERATIONS:
                rows.append({"weights": w, "run": int(f.stem[-2:]), "generation": g,
                             "rule": d.best_rule[d.generation == g].iloc[0]})
    return pd.DataFrame(rows)


def run(texts, replicates, jobs, path):
    texts = sorted(set(texts))
    print(f"{len(texts)} distinct rules x {len(replicates)} replicates x {len(test_eval.test_dates())} days")
    with ProcessPoolExecutor(jobs, initializer=_load) as pool:
        rows = [r for part in pool.map(evaluate, [(t, replicates) for t in texts], chunksize=4)
                for r in part]
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--part", choices=["final", "curve", "wsgp_curve", "both"], default="both")
    args = p.parse_args()
    fronts = nsgp_fronts()
    if args.part in ("final", "both"):
        texts = list(fronts.rule[fronts.generation == 100]) + list(wsgp_rules().rule)
        run(texts, list(test_eval.REPLICATES), args.jobs, OUT / "final.csv")
    if args.part in ("curve", "both"):
        texts = fronts.rule[fronts.generation.isin(CURVE_GENERATIONS)]
        run(texts, [0], args.jobs, OUT / "curve.csv")
    if args.part == "wsgp_curve":      # added 9 December, for the HV/IGD curves of both methods
        run(wsgp_curve_rules().rule, [0], args.jobs, OUT / "wsgp_curve.csv")


if __name__ == "__main__":
    main()
