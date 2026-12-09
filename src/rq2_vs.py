"""
RQ2, decision level: how VS, the terminal that carries fairness, changes the rules' choices.

At every decision of a rule, a shadow choice is made with VS replaced by its mean (outputs/rq2/means.json);
the visitor follows the rule's own choice, so the day is the rule's day. A decision is changed when the
two choices differ. For changed decisions: is the chosen site less visited so far (lower VS) and less
attractive (lower A) than the shadow choice. Broken down by the visitor's stop number and the hour.

Rules: outputs/rq2/rules.csv (30 NSGP-II knee rules, 30 single-objective rules); test days, replicate 0.

Run from the repository root:  python3 src/rq2_vs.py --jobs 12
Writes outputs/rq2/vs_decisions.csv (counts per rule, stop and hour) and prints a summary.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import rule
import sim
import test_eval

OUT = Path(__file__).resolve().parents[1] / "outputs" / "rq2"
VS = rule.TERMINALS.index("VS")
_world = None


class ShadowPolicy(rule.GPPolicy):
    """The rule itself, also noting the choice it would make with VS at its mean."""

    def __init__(self, tree, vs_mean):
        super().__init__(tree)
        self.vs_mean, self.rows = vs_mean, {}

    def _choose(self, values, candidates):
        scores = np.broadcast_to(np.asarray(self.func(*values), float), candidates.shape)
        scores = np.where(np.isfinite(scores), scores, 0.0)
        return int(np.argmax(scores))

    def __call__(self, state, candidates):
        values = rule.terminals(state, candidates)
        k = self._choose(values, candidates)
        shadow = list(values)
        shadow[VS] = np.full(candidates.size, self.vs_mean)
        k0 = self._choose(shadow, candidates)
        a = state.day.world.A[candidates]
        key = (min(state.stops, 5), int(state.now // 60))          # stops made so far (5 = 5+), hour
        x = self.rows.setdefault(key, np.zeros(4, int))
        x += [1, k != k0, (k != k0) and values[VS][k] < values[VS][k0], (k != k0) and a[k] < a[k0]]
        return candidates[k]


def _load():
    global _world
    _world = sim.World.load()


def evaluate(job):
    name, text, vs_mean = job
    policy = ShadowPolicy(rule.from_text(text), vs_mean)
    for date in test_eval.test_dates():
        sim.simulate(_world.day(date), policy, 0)
    return [{"rule": name, "stops_made": s, "hour": h, "decisions": x[0], "changed": x[1],
             "to_less_visited": x[2], "to_less_attractive": x[3]} for (s, h), x in policy.rows.items()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    rules = pd.read_csv(OUT / "rules.csv")
    rules["name"] = [f"{m} run {r:02d}" for m, r in zip(rules.method, rules.run)]
    vs_mean = json.loads((OUT / "means.json").read_text())["VS"]
    jobs = [(n, t, vs_mean) for n, t in zip(rules.name, rules.rule)]
    with ProcessPoolExecutor(args.jobs, initializer=_load) as pool:
        d = pd.DataFrame([r for rows in pool.map(evaluate, jobs) for r in rows])
    d["method"] = d.rule.map(dict(zip(rules.name, rules.method)))
    d.to_csv(OUT / "vs_decisions.csv", index=False)

    def shares(x):
        s = x.sum(numeric_only=True)
        return pd.Series({"changed": s.changed / s.decisions, "of changed: less visited": s.to_less_visited / s.changed,
                          "of changed: less attractive": s.to_less_attractive / s.changed})

    print(f"VS replaced by its mean {vs_mean:.3f} for the shadow choice; test days, replicate 0\n")
    per_rule = d.groupby(["method", "rule"]).apply(shares)
    print("median over rules [quartiles]")
    for m, x in per_rule.groupby("method"):
        q = x.quantile([0.25, 0.5, 0.75])
        print(f"  {m}: " + ";  ".join(f"{c} {q.loc[0.5, c]:.2f} [{q.loc[0.25, c]:.2f}, {q.loc[0.75, c]:.2f}]" for c in q))
    for by in ["stops_made", "hour"]:
        t = d.groupby(["method", by, "rule"]).apply(shares).groupby(["method", by]).median()
        n = d.groupby(["method", by]).decisions.sum() / d.groupby(["method", by]).rule.nunique()
        print(f"\nby {by} (median over rules; decisions per rule)\n" + t.assign(decisions=n.round(0)).round(2).to_string())


if __name__ == "__main__":
    main()
