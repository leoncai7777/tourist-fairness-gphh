"""
RQ2: which terminals matter in the learned rules, measured by contribution and votes, not by counts
(Zhang et al. 2021: redundant branches such as sub(DUR, DUR) make counts misleading).

Rules analysed:
- the knee rule of each NSGP-II run: the rule on the run's test front (non-dominated test means) closest
  to the front's ideal point (its smallest f1 and smallest f2), Euclidean distance in the scaled objectives.
  Test values only pick the rule; every contribution below is measured on the training days;
- the single-objective rule of each run (the last generation's best).
Zhang et al. vote with the top ten rules of one population to select features; here each run gives one
final rule and the 30 runs vote, to explain the final rules (ours).

Contribution of a terminal to a rule: the change in an objective when the terminal is replaced by a
constant, on every training day, replicate 1000. A rule votes for a terminal when the contribution is
positive (the rule is worse without it), as in Zhang et al. Knee rules: f1 and f2 separately;
single-objective rules: the fitness 0.5 f1 + 0.5 f2. A terminal that is not in a rule gets no vote;
medians of contributions are over the rules that contain the terminal.

Two constants:
- one: the constant 1, as in Zhang et al. (main analysis). For the ratio terminals (CR, HEAD, VS) 1 is a
  usual value; for the minute terminals (TO, TC, TA, ...) it is an extreme one, so contribution sizes are
  not comparable across terminals, only their signs;
- mean: the terminal's mean over all decisions of the 60 rules on the training days (check, ours). This
  removes the terminal's information but keeps its scale.

Run from the repository root:  python3 src/rq2.py --jobs 12
Writes outputs/rq2/rules.csv, means.json, and contributions_<constant>.csv, votes_<constant>.csv.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import mo_analysis
import mo_test
import nsgp
import rule
import search
import sim

OUT = Path(__file__).resolve().parents[1] / "outputs" / "rq2"
REPLICATE = search.FIRST_TRAINING_REPLICATE
_days = None


class MaskedPolicy(rule.GPPolicy):
    """The rule with one terminal (index k) replaced by a constant; k None = the rule itself.
    Also adds up the terminal values it sees, for the means."""

    def __init__(self, tree, k=None, constant=1.0):
        super().__init__(tree)
        self.k, self.constant = k, constant
        self.sums, self.count = np.zeros(len(rule.TERMINALS)), 0

    def __call__(self, state, candidates):
        values = rule.terminals(state, candidates)
        self.sums += [v.sum() for v in values]
        self.count += candidates.size
        if self.k is not None:
            values[self.k] = np.full(candidates.size, self.constant)
        scores = np.broadcast_to(np.asarray(self.func(*values), float), candidates.shape)
        scores = np.where(np.isfinite(scores), scores, 0.0)
        return candidates[int(np.argmax(scores))]


def _load():
    global _days
    world = sim.World.load()
    _days = [world.day(d) for d in search.training_dates(None)]


def evaluate(job):
    """Mean f1, f2 over the training days for one rule with one terminal (or none) replaced by a constant."""
    text, terminal, constant = job
    b = json.loads((search.OUT / "bounds.json").read_text())
    k = None if terminal is None else rule.TERMINALS.index(terminal)
    policy = MaskedPolicy(rule.from_text(text), k, constant)
    r, g = [], []
    for day in _days:
        res = sim.simulate(day, policy, REPLICATE)
        r.append(res.mean_r)
        g.append(res.g_hat)
    f1, f2 = nsgp.objectives(np.mean(r), np.nanmean(g), b)   # the scaling is linear: scaled mean over days = mean of scaled days
    return {"rule": text, "terminal": terminal or "none", "f1": f1, "f2": f2,
            "sums": policy.sums.tolist(), "count": policy.count}


def knee_rules():
    fronts = mo_test.nsgp_fronts()
    final = mo_analysis.test_points(pd.read_csv(mo_test.OUT / "final.csv"))
    rows = []
    for r in sorted(fronts.run.unique()):
        pts = final.loc[fronts.rule[(fronts.run == r) & (fronts.generation == fronts.generation.max())].unique()]
        pts = pts[nsgp.nondominated_ranks(pts.values) == 0]
        ideal = pts.min().values
        text = pts.index[int(np.argmin(np.linalg.norm(pts.values - ideal, axis=1)))]
        rows.append({"method": "NSGP-II knee", "run": int(r), "rule": text,
                     "test_f1": pts.loc[text, "f1"], "test_f2": pts.loc[text, "f2"]})
    return rows


def single_rules():
    return [{"method": "single-objective", "run": int(f.stem[-2:]), "rule": pd.read_csv(f).iloc[-1].best_rule}
            for f in sorted(search.OUT.glob("run_*.csv"))]


def present(text):
    """Terminals that appear in a rule."""
    tokens = set(text.replace("(", " ").replace(")", " ").replace(",", " ").split())
    return [t for t in rule.TERMINALS if t in tokens]


def contributions(rules, base, res):
    rows = []
    for _, x in rules.iterrows():
        for t in rule.TERMINALS:
            hit = res[(res.rule == x.rule) & (res.terminal == t)]
            d1 = float(hit.f1.iloc[0] - base.loc[x.rule, "f1"]) if len(hit) else 0.0
            d2 = float(hit.f2.iloc[0] - base.loc[x.rule, "f2"]) if len(hit) else 0.0
            rows.append({"method": x.method, "run": x.run, "terminal": t, "in_rule": len(hit) > 0,
                         "d_f1": d1, "d_f2": d2, "d_fitness": 0.5 * d1 + 0.5 * d2})
    return pd.DataFrame(rows)


def votes(con):
    """Votes per terminal and the median contribution over the rules that contain it."""
    knee, single = con[con.method == "NSGP-II knee"], con[con.method == "single-objective"]
    kin, sin = knee[knee.in_rule].groupby("terminal"), single[single.in_rule].groupby("terminal")
    return pd.DataFrame({
        "knee_in_rule": knee.groupby("terminal").in_rule.sum(),
        "knee_votes_f1": knee.groupby("terminal").d_f1.apply(lambda s: int((s > 0).sum())),
        "knee_votes_f2": knee.groupby("terminal").d_f2.apply(lambda s: int((s > 0).sum())),
        "knee_median_f1": kin.d_f1.median(),
        "knee_median_f2": kin.d_f2.median(),
        "single_in_rule": single.groupby("terminal").in_rule.sum(),
        "single_votes": single.groupby("terminal").d_fitness.apply(lambda s: int((s > 0).sum())),
        "single_median": sin.d_fitness.median(),
    }).loc[rule.TERMINALS]


def run(jobs, n_jobs):
    with ProcessPoolExecutor(n_jobs, initializer=_load) as pool:
        return pd.DataFrame(pool.map(evaluate, jobs, chunksize=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    rules = pd.DataFrame(knee_rules() + single_rules())
    rules["size"] = [len(rule.from_text(t)) for t in rules.rule]
    rules["depth"] = [rule.from_text(t).height + 1 for t in rules.rule]
    OUT.mkdir(parents=True, exist_ok=True)
    rules.to_csv(OUT / "rules.csv", index=False)
    print(f"{rules.rule.nunique()} rules on {len(search.training_dates(None))} training days")

    # the rules themselves: base objectives, and the terminal means over all their decisions
    base = run([(t, None, None) for t in rules.rule.unique()], args.jobs)
    means = np.sum(base.sums.tolist(), axis=0) / base["count"].sum()
    means = dict(zip(rule.TERMINALS, means.round(6).tolist()))
    (OUT / "means.json").write_text(json.dumps(means, indent=1))
    base = base.set_index("rule")[["f1", "f2"]]

    pairs = [(t, x) for t in rules.rule.unique() for x in present(t)]
    for name, constant in (("one", lambda x: 1.0), ("mean", lambda x: means[x])):
        res = run([(t, x, constant(x)) for t, x in pairs], args.jobs)
        con = contributions(rules, base, res)
        con.to_csv(OUT / f"contributions_{name}.csv", index=False)
        v = votes(con)
        v.to_csv(OUT / f"votes_{name}.csv")
        print(f"\nconstant = {name}  ({len(pairs)} evaluations)")
        print(v.round(3).to_string())

    print("\nterminal means:", means)
    print("\nrule size and depth, median [quartiles]:")
    for m, g in rules.groupby("method"):
        q = g["size"].quantile([0.25, 0.5, 0.75])
        print(f"  {m:17} size {q[0.5]:.0f} [{q[0.25]:.0f}, {q[0.75]:.0f}]  depth {g.depth.median():.0f}")


if __name__ == "__main__":
    main()
