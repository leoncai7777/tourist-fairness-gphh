"""
RQ3: how does improving fairness among the sites affect modelled visitor satisfaction, and who bears
any losses? Two parts, both on the test days.

1. Price of fairness along the NSGP-II test fronts (Bertsimas, Farias and Trichakis 2011), no new
   simulation. Each run's front is its last-generation rules that are non-dominated on the test means
   (outputs/mo_test/final.csv); mean R_v and G_hat are recovered from the scaled f1, f2 (the scaling
   is linear). For each G_hat level g, the run's best mean R_v among front rules with G_hat <= g, and
   the loss against the run's best mean R_v at any G_hat. The loss is absolute (in R_v), not relative:
   since R_v = 0 is the visitor's own route, mean R_v can be near 0 or negative. A run with no rule at
   or below g is "not reached", never filled in.

2. Who bears the losses, at the rules of RQ2 (outputs/rq2/rules.csv: the 30 NSGP-II knee rules and
   the 30 single-objective rules), and the real routes (simulated), on every test day, replicates 0-4.
   Visitors are grouped in advance by time budget (thirds of the evaluated visitors on the training
   days) and by the number of stops of their own route (2, 3, 4, 5, 6+). Per group: mean R_v, the
   share worse off than their own route (R_v < 0, and R_v < -0.05 so that tiny changes such as
   crowding noise do not count), the share that made as many stops as their own route,
   and the split of mean R_v into dA / A_own, -alpha dC / A_own and -beta dT / A_own, which add up to it.
   The shares below 0 are also given for alpha, beta in {0, 0.25, 0.5, 1}: the rules do not read alpha
   or beta, so the same simulations are rescored, not rerun.
   Equal attractiveness check: every site worth c (the mean attractiveness per recorded stop on the
   training days), so R_v no longer falls by definition when visitors move away from popular sites;
   crowding, walking and stops are the simulated ones. Also the change in stops and the attractiveness
   per stop of the new and own routes, to see where dA comes from.
   Visitors are pooled over the test days and replicates within a rule; a method's value is the median
   over its 30 rules.

Run from the repository root:  python3 src/rq3.py --jobs 12
Writes outputs/rq3/price_of_fairness.csv, groups.csv (sums per rule, day, replicate and group), and
tables.txt.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import data
import mo_analysis
import mo_test
import nsgp
import rule
import search
import sim
import test_eval

OUT = Path(__file__).resolve().parents[1] / "outputs" / "rq3"
LEVELS = np.round(np.arange(0.15, 0.651, 0.05), 2)
GRID = [0, 0.25, 0.5, 1]
CUTS = {"0": 0.0, "-0.05": -0.05}   # worse off: R_v below the cut; -0.05 ignores tiny changes such as crowding noise
REAL = "real routes (simulated)"
_world = None


# ---------------------------------------------------------------- 1. price of fairness

def price_of_fairness():
    b = json.loads((search.OUT / "bounds.json").read_text())
    (r_least, g_least), (r_pop, g_pop) = b["LEAST"], b["POP"]
    fronts = mo_test.nsgp_fronts()
    final = mo_analysis.test_points(pd.read_csv(mo_test.OUT / "final.csv"))
    rows = []
    for r in sorted(fronts.run.unique()):
        pts = final.loc[fronts.rule[(fronts.run == r) & (fronts.generation == fronts.generation.max())].unique()]
        pts = pts[nsgp.nondominated_ranks(pts.values) == 0]
        mean_r = r_least + (1 - pts.f1) * (r_pop - r_least)     # f1 = 1 - (R - R_least) / (R_pop - R_least)
        g_hat = g_least + pts.f2 * (g_pop - g_least)             # f2 = (G - G_least) / (G_pop - G_least)
        best = mean_r.max()
        for g in LEVELS:
            ok = g_hat <= g
            rows.append({"run": int(r), "level": g, "reached": bool(ok.any()),
                         "best_mean_r": mean_r[ok].max() if ok.any() else np.nan,
                         "loss": best - mean_r[ok].max() if ok.any() else np.nan,
                         "run_best_mean_r": best, "run_best_g_hat": g_hat[mean_r.idxmax()]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 2. who bears the losses

def budget_cuts():
    v = pd.read_csv(data.OUT / "visitors.csv.gz", parse_dates=["date"])
    train = v[v.date.isin(search.training_dates(None)) & (v.stops >= 2)]
    return train.budget.quantile([1 / 3, 2 / 3]).tolist()


def equal_attractiveness():
    """Mean attractiveness per recorded stop of the evaluated visitors on the training days."""
    v = pd.read_csv(data.OUT / "visitors.csv.gz", parse_dates=["date"])
    visits = pd.read_csv(data.OUT / "visits.csv.gz", parse_dates=["date"])
    sites = pd.read_csv(data.OUT / "sites.csv", index_col="site")
    ev = v[v.date.isin(search.training_dates(None)) & (v.stops >= 2)][["date", "visitor"]]
    stops = visits.merge(ev, on=["date", "visitor"])
    return float(sites.A.loc[stops.site].mean())


def _load():
    global _world
    _world = sim.World.load()


def groups(day, cuts):
    """Group labels of the evaluated visitors of a day, by grouping."""
    ev = day.evaluated
    budget = np.digitize(day.budget[ev], cuts)                  # 0 short, 1 middle, 2 long
    stops = np.minimum(day.limit[ev], 6)
    return {"all": np.array(["all"] * ev.sum()),
            "budget": np.array(["short", "middle", "long"])[budget],
            "own stops": np.array([str(s) if s < 6 else "6+" for s in stops])}


def evaluate(job):
    """Sums per (day, replicate, grouping, group) for one rule."""
    name, text, cuts, c_eq = job
    rows = []
    for date in test_eval.test_dates():
        day = _world.day(date)
        labels = groups(day, cuts)
        ev = day.evaluated
        for rep in test_eval.REPLICATES:
            policy = sim.ObservedOrder() if text is None else rule.GPPolicy(rule.from_text(text))
            res = sim.simulate(day, policy, rep)
            new, old = res.new, day.observed
            a = (new.A - old.A)[ev] / old.A[ev]
            c = (new.C - old.C)[ev] / old.A[ev]
            t = (new.T - old.T)[ev] / old.A[ev]
            assert np.allclose(a - sim.ALPHA * c - sim.BETA * t, res.r), "split does not add up to R_v"
            done = res.stops[ev] >= day.limit[ev]
            s_new, s_old = res.stops[ev], day.limit[ev]
            # equal attractiveness check: every site worth c, so A(route) = c * stops
            r_eq = (c_eq * (s_new - s_old) - sim.ALPHA * (new.C - old.C)[ev] - sim.BETA * (new.T - old.T)[ev]) / (c_eq * s_old)
            aps_new, aps_old = new.A[ev] / s_new, old.A[ev] / s_old      # attractiveness per stop
            for grouping, lab in labels.items():
                for g in np.unique(lab):
                    m = lab == g
                    row = {"rule": name, "date": date.date(), "replicate": rep, "grouping": grouping, "group": g,
                           "n": int(m.sum()), "sum_r": res.r[m].sum(), "sum_dA": a[m].sum(), "sum_dC": c[m].sum(),
                           "sum_dT": t[m].sum(), "done": int(done[m].sum()),
                           "sum_dstops": int((s_new - s_old)[m].sum()), "sum_aps_new": aps_new[m].sum(),
                           "sum_aps_old": aps_old[m].sum(), "sum_r_eq": r_eq[m].sum()}
                    for name_, cut in CUTS.items():
                        row[f"eq_below{name_}"] = int((r_eq[m] < cut).sum())
                    for al, be in product(GRID, GRID):
                        r = a[m] - al * c[m] - be * t[m]
                        for name_, cut in CUTS.items():
                            row[f"below{name_}_{al}_{be}"] = int((r < cut).sum())
                    rows.append(row)
    return rows


def tables(sums, rules):
    """Pooled per rule, then the median over a method's rules."""
    per = sums.groupby(["rule", "grouping", "group"]).sum(numeric_only=True)
    out = pd.DataFrame({"mean_r": per.sum_r / per.n,
                        "worse_off": per[f"below0_{sim.ALPHA}_{sim.BETA}"] / per.n,
                        "worse_off_005": per[f"below-0.05_{sim.ALPHA}_{sim.BETA}"] / per.n,
                        "same_stops": per.done / per.n,
                        "dA": per.sum_dA / per.n,
                        "minus_alpha_dC": -sim.ALPHA * per.sum_dC / per.n,
                        "minus_beta_dT": -sim.BETA * per.sum_dT / per.n,
                        "stops_change": per.sum_dstops / per.n,
                        "A_per_stop_new": per.sum_aps_new / per.n,
                        "A_per_stop_own": per.sum_aps_old / per.n,
                        "mean_r_equal_A": per.sum_r_eq / per.n,
                        "worse_off_equal_A": per["eq_below0"] / per.n,
                        "worse_off_005_equal_A": per["eq_below-0.05"] / per.n,
                        "visitors": per.n}).reset_index()
    for al, be in product(GRID, GRID):
        for name_ in CUTS:
            out[f"worse{name_}_{al}_{be}"] = (per[f"below{name_}_{al}_{be}"] / per.n).values
    method = dict(zip(rules.name, rules.method))
    out["method"] = out.rule.map(method).fillna(REAL)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=12)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pof = price_of_fairness()
    pof.to_csv(OUT / "price_of_fairness.csv", index=False)

    rules = pd.read_csv(Path(__file__).resolve().parents[1] / "outputs" / "rq2" / "rules.csv")
    rules["name"] = [f"{m} run {r:02d}" for m, r in zip(rules.method, rules.run)]
    cuts = budget_cuts()
    c_eq = equal_attractiveness()
    jobs = [(REAL, None, cuts, c_eq)] + [(n, t, cuts, c_eq) for n, t in zip(rules.name, rules.rule)]
    with ProcessPoolExecutor(args.jobs, initializer=_load) as pool:
        sums = pd.DataFrame([row for rows in pool.map(evaluate, jobs) for row in rows])
    sums.to_csv(OUT / "groups.csv.gz", index=False)
    tab = tables(sums, rules)
    tab.to_csv(OUT / "per_rule.csv", index=False)

    lines = [f"budget thirds (training days, evaluated visitors): {cuts[0]:.0f} and {cuts[1]:.0f} minutes",
             f"equal attractiveness c = {c_eq:.4f} (mean A per recorded stop, training days)", "",
             "1. Price of fairness on the NSGP-II test fronts: loss in mean R_v from the run's best, by G_hat level",
             "   (median [quartiles] over the runs that reach the level)"]
    for g, x in pof.groupby("level"):
        y = x[x.reached]
        q = y.loss.quantile([0.25, 0.5, 0.75])
        lines.append(f"   G_hat <= {g:.2f}: {len(y):2d}/30 runs  loss {q[0.5]:.3f} [{q[0.25]:.3f}, {q[0.75]:.3f}]"
                     f"  best mean R_v {y.best_mean_r.median():.3f}")
    lines += ["", "2. Who bears the losses (median over each method's rules; real routes: one value)"]
    cols = ["visitors", "mean_r", "worse_off", "worse_off_005", "same_stops", "dA", "minus_alpha_dC", "minus_beta_dT",
            "stops_change", "A_per_stop_own", "A_per_stop_new", "mean_r_equal_A", "worse_off_005_equal_A"]
    for grouping in ["all", "budget", "own stops"]:
        x = tab[tab.grouping == grouping]
        t = x.groupby(["group", "method"])[cols].median()
        order = {"all": ["all"], "budget": ["short", "middle", "long"], "own stops": ["2", "3", "4", "5", "6+"]}[grouping]
        t = t.reindex(order, level=0)
        lines += ["", f"   by {grouping}", t.round(3).to_string(line_width=250)]
    for name_ in CUTS:
        x = tab[tab.grouping == "all"].groupby("method")[[f"worse{name_}_{a}_{b}" for a, b in product(GRID, GRID)]].median()
        lines += ["", f"3. Share with R_v < {name_}, all visitors, by alpha_beta", x.T.round(3).to_string()]
    (OUT / "tables.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
