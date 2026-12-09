"""
Multi-objective GP search (NSGP-II). Two objectives, both minimised, on the scaling of search.py:
f1 = 1 - R~ (satisfaction) and f2 = G~ (fairness). LEAST is at (1, 0) and POP at (0, 1).

Each generation follows the NSMTGP-II flowchart of Zhang, Mei and Zhang (2019), with one tree:
children by crossover, mutation and reproduction (80/15/5) from parents chosen by tournament
(size 7) on non-dominated rank, then crowding distance; parents and children are scored on the
generation's instance (parents again, since each generation has a new instance), combined, and the
best N by rank and crowding distance kept. As in her code (github.com/fangfang-zhang/MTGP, ECJ's
NSGA2Breeder), duplicates are not removed in the merge; fronts are reported as distinct rules.

The GP seed, instance schedule and monitor days are those of search.py, so run r starts from the
same population and sees the same training days in the same order as single-objective run r.
The run's front is the rank-1 rules of the last generation (no separate selection step).

Run from the repository root:  python3 src/nsgp.py --runs 1-30 --jobs 12
Writes, in outputs/nsgp/:
    run_XX.csv      one row per generation: instance, rank-1 size, HV of rank-1 on that instance
    fronts_XX.csv   the rank-1 rules at generations 0, 20, ..., 100, objectives on that instance
    monitor_XX.csv  every 10 generations, the rank-1 rules (at most 50) on the 10 monitor days
HV here uses the provisional reference point (1.1, 1.1); fronts are saved, so HV can be recomputed.
"""

import argparse
import copy
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import rule
import search
import sim

OUT = Path(__file__).resolve().parents[1] / "outputs" / "nsgp"
SETTINGS = {"population": 500, "generations": 100, "tournament": 7,
            "crossover": 0.8, "mutation": 0.15, "reproduction": 0.05, "max_height": 7,
            "monitor_days": 10, "monitor_replicate": 1000, "monitor_every": 10, "monitor_max": 50,
            "front_every": 20, "reference_point": (1.1, 1.1)}
WORST = 1e6   # objective value given to a rule whose day gives no finite R or G


# ---------------------------------------------------------------- objectives

def objectives(mean_r, g_hat, b):
    """(1 - R~, G~) on the LEAST/POP scaling of the training days."""
    r_scaled = (mean_r - b["LEAST"][0]) / (b["POP"][0] - b["LEAST"][0])
    g_scaled = (g_hat - b["LEAST"][1]) / (b["POP"][1] - b["LEAST"][1])
    f = (1 - r_scaled, g_scaled)
    return f if np.all(np.isfinite(f)) else (WORST, WORST)


def score(tree, day, replicate, b):
    res = sim.simulate(day, rule.GPPolicy(tree), replicate)
    return objectives(res.mean_r, res.g_hat, b)


# ---------------------------------------------------------------- non-dominated sorting

def nondominated_ranks(F):
    """Rank of each row of F (n x 2, minimised): 0 = not dominated, 1 = dominated only by rank 0, ..."""
    F = np.asarray(F, float)
    dominates = (np.all(F[:, None] <= F[None, :], axis=2) & np.any(F[:, None] < F[None, :], axis=2))
    count = dominates.sum(axis=0)              # how many rows dominate each row
    ranks = np.full(len(F), -1)
    level = 0
    current = np.flatnonzero(count == 0)
    while current.size:
        ranks[current] = level
        count = count - dominates[current].sum(axis=0)
        count[ranks >= 0] = -1
        current = np.flatnonzero(count == 0)
        level += 1
    return ranks


def crowding(F):
    """Crowding distance within one front (rows of F); the two ends of each objective get infinity."""
    F = np.asarray(F, float)
    n = len(F)
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for m in range(F.shape[1]):
        order = np.argsort(F[:, m], kind="stable")
        span = F[order[-1], m] - F[order[0], m]
        d[order[0]] = d[order[-1]] = np.inf
        if span > 0:
            d[order[1:-1]] += (F[order[2:], m] - F[order[:-2], m]) / span
    return d


def rank_and_crowd(population):
    """Set ind.rank and ind.crowd on every rule of the population."""
    F = np.array([ind.obj for ind in population])
    ranks = nondominated_ranks(F)
    crowd = np.zeros(len(F))
    for r in np.unique(ranks):
        members = np.flatnonzero(ranks == r)
        crowd[members] = crowding(F[members])
    for ind, r, c in zip(population, ranks, crowd):
        ind.rank, ind.crowd = int(r), float(c)


def select(pool, n):
    """The best n by rank, then crowding distance (NSGA-II environmental selection)."""
    rank_and_crowd(pool)
    kept = sorted(pool, key=lambda ind: (ind.rank, -ind.crowd))[:n]
    rank_and_crowd(kept)
    return kept


def front(population):
    """The rank-1 rules, one copy of each, in order of the first objective."""
    distinct = {}
    for ind in population:
        if ind.rank == 0:
            distinct.setdefault(rule.to_text(ind), ind)
    return sorted(distinct.values(), key=lambda ind: ind.obj)


def hv(points, ref):
    """Hypervolume of 2-objective points (minimised) against the reference point ref."""
    pts = sorted(p for p in map(tuple, points) if p[0] < ref[0] and p[1] < ref[1])
    area, best_f2 = 0.0, ref[1]
    for f1, f2 in pts:
        if f2 < best_f2:
            area += (ref[0] - f1) * (best_f2 - f2)
            best_f2 = f2
    return area


def igd(points, reference_front):
    """Mean distance from each reference point to the nearest of the points."""
    P, R = np.asarray(points, float), np.asarray(reference_front, float)
    return float(np.mean(np.min(np.linalg.norm(R[:, None] - P[None, :], axis=2), axis=1)))


# ---------------------------------------------------------------- evolution

def tournament(population, k):
    return min(random.sample(population, k), key=lambda ind: (ind.rank, -ind.crowd))


def breed(population, tb, s):
    """Children by crossover, mutation or reproduction from tournament parents; no elites
    (parents and children are merged afterwards)."""
    children = []
    while len(children) < s["population"]:
        r = random.random()
        if r < s["crossover"]:
            a, b = (copy.deepcopy(tournament(population, s["tournament"])) for _ in range(2))
            children += list(tb.mate(a, b))
        elif r < s["crossover"] + s["mutation"]:
            (a,) = tb.mutate(copy.deepcopy(tournament(population, s["tournament"])))
            children.append(a)
        else:
            children.append(copy.deepcopy(tournament(population, s["tournament"])))
    return children[:s["population"]]


def run_nsgp(run, settings=SETTINGS):
    world = sim.World.load()
    dates = search.training_dates(world)
    b = json.loads((search.OUT / "bounds.json").read_text())
    out = Path(settings.get("out") or OUT)
    random.seed(1_000_000 + run)                       # the same seed as single-objective run r
    tb = rule.toolbox(settings["max_height"])
    plan = search.schedule(run, dates, settings["generations"])
    watch = [world.day(d) for d in search.monitor_dates(dates, settings["monitor_days"])]
    population = tb.population(n=settings["population"])
    rows, fronts, monitor = [], [], []
    for g, (date, rep) in enumerate(plan):
        day = world.day(date)
        if g == 0:
            pool = population
        else:
            pool = population + breed(population, tb, settings)
        for ind in pool:                               # parents re-scored on this generation's instance
            ind.obj = score(ind, day, rep, b)
        population = select(pool, settings["population"])
        first = front(population)
        rows.append({"run": run, "generation": g, "date": date.date(), "replicate": rep,
                     "front_size": len(first), "hv_instance": hv([i.obj for i in first], settings["reference_point"]),
                     "min_f1": min(i.obj[0] for i in first), "min_f2": min(i.obj[1] for i in first),
                     "mean_size": float(np.mean([len(i) for i in population]))})
        if g % settings["front_every"] == 0 or g == settings["generations"]:
            fronts += [{"run": run, "generation": g, "f1": i.obj[0], "f2": i.obj[1], "size": len(i),
                        "rule": rule.to_text(i)} for i in first]
        if g % settings["monitor_every"] == 0 or g == settings["generations"]:
            picked = sorted(first, key=lambda ind: -ind.crowd)[:settings["monitor_max"]]
            for ind in picked:
                objs = np.array([score(ind, wd, settings["monitor_replicate"], b) for wd in watch])
                monitor.append({"run": run, "generation": g, "f1": objs[:, 0].mean(), "f2": objs[:, 1].mean(),
                                "rule": rule.to_text(ind)})
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"run_{run:02d}.csv", index=False)
    pd.DataFrame(fronts).to_csv(out / f"fronts_{run:02d}.csv", index=False)
    pd.DataFrame(monitor).to_csv(out / f"monitor_{run:02d}.csv", index=False)
    return rows[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=search.runs_arg, default=search.runs_arg("1-30"))
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--generations", type=int, default=SETTINGS["generations"])
    p.add_argument("--population", type=int, default=SETTINGS["population"])
    p.add_argument("--out", default=None, help="output folder (default outputs/nsgp)")
    args = p.parse_args()
    out = Path(args.out).resolve() if args.out else OUT
    settings = {**SETTINGS, "generations": args.generations, "population": args.population, "out": str(out)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**settings, "out": None}, indent=2))
    with ProcessPoolExecutor(args.jobs) as pool:
        last = list(pool.map(run_nsgp, args.runs, [settings] * len(args.runs)))
    print(pd.DataFrame(last)[["run", "front_size", "hv_instance", "min_f1", "min_f2", "mean_size"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
