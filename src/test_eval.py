"""
Test evaluation, done once after the search, on every test day, replicates 0-4:
- "GP run XX": each run's rule, the best rule of the last generation;
- "GP rescored run XX": for comparison only, the rule chosen by scoring the last generation's 10 best
  rules on every training day (search.choose_final);
- the reference rules POP, LEAST, the observed-order control and a random next stop.
Fitness uses the bounds fixed on the training days.

Run from the repository root:  python3 src/test_eval.py --jobs 12
Writes outputs/test/scores.csv (one row per rule, date and replicate) and outputs/test/summary.csv.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data
import rule
import search
import sim

OUT = Path(__file__).resolve().parents[1] / "outputs" / "test"
REPLICATES = range(5)
REFERENCES = {"POP": lambda: sim.pop, "LEAST": lambda: sim.least,
              "observed order": sim.ObservedOrder, "random": sim.RandomNext}


def test_dates():
    days = pd.read_csv(data.OUT / "days.csv", parse_dates=["date"])
    return sorted(days.date[days.split == "test"])


def evaluate(job):
    """All test days and replicates for one rule (a reference name or a GP rule text)."""
    name, text = job
    world = sim.World.load()
    b = json.loads((search.OUT / "bounds.json").read_text())
    policy = REFERENCES[name]() if text is None else rule.GPPolicy(rule.from_text(text))
    rows = []
    for date in test_dates():
        day = world.day(date)
        for rep in REPLICATES:
            res = sim.simulate(day, policy, rep)
            rows.append({"rule": name, "date": date.date(), "replicate": rep, "mean_R": res.mean_r,
                         "G_hat": res.g_hat, "fitness": search.fitness(res.mean_r, res.g_hat, b),
                         "completion": res.stops[day.evaluated].sum() / day.limit[day.evaluated].sum()})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    finals = pd.read_csv(search.OUT / "final_rules.csv")
    last = [pd.read_csv(search.OUT / f"run_{r:02d}.csv").iloc[-1] for r in finals.run]
    jobs = ([(f"GP run {int(x.run):02d}", x.best_rule) for x in last]
            + [(f"GP rescored run {r:02d}", t) for r, t in zip(finals.run, finals.best_rule)]
            + [(n, None) for n in REFERENCES])
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = [row for part in pool.map(evaluate, jobs) for row in part]
    OUT.mkdir(parents=True, exist_ok=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "scores.csv", index=False)
    summary = scores.groupby("rule")[["fitness", "mean_R", "G_hat", "completion"]].mean()
    summary.to_csv(OUT / "summary.csv")
    print(summary.loc[list(REFERENCES)].round(4).to_string())
    for prefix, label in (("GP run", "GP rules (last generation's best)"),
                          ("GP rescored run", "GP rules rescored on the training days (comparison)")):
        gp_rows = summary[summary.index.str.startswith(prefix)]
        print(f"\n{label} over {len(gp_rows)} runs (mean (std) and median [quartiles] of the per-run test means):")
        for col in ["fitness", "mean_R", "G_hat", "completion"]:
            q = gp_rows[col].quantile([0.25, 0.5, 0.75])
            print(f"  {col:10} mean {gp_rows[col].mean():.4f} ({gp_rows[col].std():.4f})   "
                  f"median {q[0.5]:.4f} [{q[0.25]:.4f}, {q[0.75]:.4f}]")


if __name__ == "__main__":
    main()
