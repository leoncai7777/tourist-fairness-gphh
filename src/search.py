"""
Single-objective GP search: fitness = 0.5 (1 - R~) + 0.5 G~, minimised, where R~ and G~ are the
day's mean R_v and G_hat scaled between the LEAST rule (0) and the POP rule (1) on the training days.

Each generation scores the whole population on one training day with one environment replicate
(a different instance each generation). For the convergence curve only, the best rule of each
generation is also scored on 10 fixed training days. The run's rule is the best rule of the last
generation (run_XX.csv, last row), with no separate selection step. For comparison only, the 10 best
distinct rules of the last generation are also scored on every training day and the best on average is
kept in final_rules.csv.

Run from the repository root:  python3 src/search.py --runs 1-30 --jobs 12
Writes outputs/search/run_XX.csv (one row per generation) and outputs/search/final_rules.csv.
Other weights (the weighted-sum baseline of Zhang, Mei and Zhang 2019), in their own folder:
    python3 src/search.py --weights 0.2,0.8 --out outputs/wsgp/w0.2_0.8
The scaling bounds always come from outputs/search/bounds.json.
"""

import argparse
import copy
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import data
import rule
import sim

OUT = Path(__file__).resolve().parents[1] / "outputs" / "search"
SETTINGS = {"population": 500, "generations": 100, "tournament": 7, "elites": 10,
            "crossover": 0.8, "mutation": 0.15, "reproduction": 0.05, "max_height": 7,
            "weights": (0.5, 0.5), "monitor_days": 10, "monitor_replicate": 1000,
            "final_top": 10, "final_replicate": 1000,
            "bounds_replicates": 5}
SCHEDULE, MONITOR = 303, 404          # labels of the run-level random streams
FIRST_TRAINING_REPLICATE = 1000       # test uses replicates 0-4; training never does


def training_dates(world_days):
    days = pd.read_csv(data.OUT / "days.csv", parse_dates=["date"])
    return sorted(days.date[days.split == "train"])


def bounds(world, dates, replicates):
    """Mean R_v and G_hat of LEAST and POP over the training days: the 0 and 1 of the scaling."""
    out = {}
    for name, policy in (("LEAST", sim.least), ("POP", sim.pop)):
        r, g = [], []
        for date in dates:
            day = world.day(date)
            for rep in replicates:
                res = sim.simulate(day, policy, FIRST_TRAINING_REPLICATE + rep)
                r.append(res.mean_r)
                g.append(res.g_hat)
        out[name] = (float(np.mean(r)), float(np.nanmean(g)))
    return out


def fitness(mean_r, g_hat, b, weights=SETTINGS["weights"]):
    r_scaled = (mean_r - b["LEAST"][0]) / (b["POP"][0] - b["LEAST"][0])
    g_scaled = (g_hat - b["LEAST"][1]) / (b["POP"][1] - b["LEAST"][1])
    return weights[0] * (1 - r_scaled) + weights[1] * g_scaled


def schedule(run, dates, generations):
    """(date, replicate) per generation: training days in a random order, a new order after each pass."""
    rng = np.random.default_rng([SCHEDULE, run])
    order = []
    while len(order) <= generations:
        order += list(rng.permutation(len(dates)))
    reps = rng.integers(FIRST_TRAINING_REPLICATE + 100, 10**9, generations + 1)
    return [(dates[order[g]], int(reps[g])) for g in range(generations + 1)]


def monitor_dates(dates, k):
    """k training days drawn once (same for every run): k months at random, one day in each."""
    rng = np.random.default_rng([MONITOR])
    by_month = {}
    for d in dates:
        by_month.setdefault(d.month, []).append(d)
    months = sorted(rng.choice(sorted(by_month), size=k, replace=False))
    return [by_month[m][rng.integers(len(by_month[m]))] for m in months]


def score(policy_or_tree, day, replicate, b, weights=SETTINGS["weights"]):
    policy = rule.GPPolicy(policy_or_tree) if not callable(policy_or_tree) else policy_or_tree
    res = sim.simulate(day, policy, replicate)
    return fitness(res.mean_r, res.g_hat, b, weights), res.mean_r, res.g_hat


def tournament(population, k):
    contestants = random.sample(population, k)
    return min(contestants, key=lambda ind: ind.fitness.values[0])


def run_search(run, settings=SETTINGS):
    world = sim.World.load()
    dates = training_dates(world)
    b = json.loads((OUT / "bounds.json").read_text())
    w, out = tuple(settings["weights"]), Path(settings.get("out") or OUT)
    random.seed(1_000_000 + run)
    tb = rule.toolbox(settings["max_height"])
    plan = schedule(run, dates, settings["generations"])
    watch = [world.day(d) for d in monitor_dates(dates, settings["monitor_days"])]
    population = tb.population(n=settings["population"])
    rows = []
    for g, (date, rep) in enumerate(plan):
        day = world.day(date)
        for ind in population:                       # every rule, elites included, on this instance
            f, _, _ = score(ind, day, rep, b, w)
            ind.fitness.values = (f,)
        best = min(population, key=lambda ind: ind.fitness.values[0])
        _, best_r, best_g = score(best, day, rep, b, w)
        watch_f = [score(best, wd, settings["monitor_replicate"], b, w)[0] for wd in watch]
        rows.append({"run": run, "generation": g, "date": date.date(), "replicate": rep,
                     "best_fitness": best.fitness.values[0], "best_mean_R": best_r, "best_G": best_g,
                     "mean_fitness": float(np.mean([i.fitness.values[0] for i in population])),
                     "monitor_fitness": float(np.mean(watch_f)), "best_size": len(best),
                     "best_rule": rule.to_text(best)})
        if g == settings["generations"]:
            break
        population = breed(population, tb, settings)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"run_{run:02d}.csv", index=False)
    return choose_final(run, population, world, dates, b, settings)


def choose_final(run, population, world, dates, b, settings):
    """For comparison only: the top rules of the last generation (on its one instance) are scored on
    every training day, and the one with the lowest mean fitness is kept. Training days only."""
    unique = {}
    for ind in sorted(population, key=lambda ind: ind.fitness.values[0]):
        unique.setdefault(rule.to_text(ind), ind)
    top = list(unique.values())[:settings["final_top"]]
    days = [world.day(d) for d in dates]
    scored = []
    for ind in top:
        fits = [score(ind, day, settings["final_replicate"], b, tuple(settings["weights"]))[0] for day in days]
        scored.append((float(np.mean(fits)), ind))
    mean_fit, best = min(scored, key=lambda x: x[0])
    return {"run": run, "best_rule": rule.to_text(best), "best_size": len(best),
            "train_fitness": mean_fit, "last_instance_fitness": best.fitness.values[0],
            "candidates": len(top)}


def breed(population, tb, s):
    """Elites copied; the rest by tournament, then crossover, mutation or reproduction."""
    ranked = sorted(population, key=lambda ind: ind.fitness.values[0])
    children = [copy.deepcopy(ind) for ind in ranked[:s["elites"]]]
    while len(children) < s["population"]:
        r = random.random()
        if r < s["crossover"]:
            a, b = (copy.deepcopy(tournament(population, s["tournament"])) for _ in range(2))
            a, b = tb.mate(a, b)
            children += [a, b]
        elif r < s["crossover"] + s["mutation"]:
            (a,) = tb.mutate(copy.deepcopy(tournament(population, s["tournament"])))
            children.append(a)
        else:
            children.append(copy.deepcopy(tournament(population, s["tournament"])))
    for ind in children:
        del ind.fitness.values
    return children[:s["population"]]


def runs_arg(text):
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=runs_arg, default=runs_arg("1-30"))
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--generations", type=int, default=SETTINGS["generations"])
    p.add_argument("--population", type=int, default=SETTINGS["population"])
    p.add_argument("--weights", default="0.5,0.5", help="weights on 1 - R~ and on G~, e.g. 0.2,0.8")
    p.add_argument("--out", default=None, help="output folder (default outputs/search)")
    args = p.parse_args()
    weights = tuple(float(x) for x in args.weights.split(","))
    out = Path(args.out).resolve() if args.out else OUT
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "bounds.json").exists():
        world = sim.World.load()
        b = bounds(world, training_dates(world), range(SETTINGS["bounds_replicates"]))
        (OUT / "bounds.json").write_text(json.dumps(b, indent=2))
        print("bounds", b)
    settings = {**SETTINGS, "generations": args.generations, "population": args.population,
                "weights": weights, "out": str(out)}
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps({**settings, "out": None}, indent=2))
    with ProcessPoolExecutor(args.jobs) as pool:
        finals = list(pool.map(run_search, args.runs, [settings] * len(args.runs)))
    pd.DataFrame(finals).to_csv(out / "final_rules.csv", index=False)
    print(pd.DataFrame(finals)[["run", "train_fitness", "last_instance_fitness", "best_size"]].to_string(index=False))


if __name__ == "__main__":
    main()
