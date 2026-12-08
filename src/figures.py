"""
Convergence curve and the test result table.

Run from the repository root after search.py and test_eval.py:  python3 src/figures.py
Writes outputs/figures/convergence.png and outputs/figures/convergence.csv, and checks the
convergence rule fixed before the runs: over the last 10 generations the median monitor fitness
improves by less than 5% of its improvement over the whole run.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import search  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "outputs" / "figures"


def converged(series):
    """True if the last 10 generations improve by less than 5% of the whole run's improvement."""
    total = series.iloc[0] - series.iloc[-1]
    last = series.iloc[-11] - series.iloc[-1]
    return total > 0 and last < 0.05 * total, total, last


def main():
    runs = pd.concat(pd.read_csv(f) for f in sorted(search.OUT.glob("run_*.csv")))
    by_gen = runs.groupby("generation").monitor_fitness
    curve = pd.DataFrame({"median": by_gen.median(), "q25": by_gen.quantile(0.25), "q75": by_gen.quantile(0.75)})
    OUT.mkdir(parents=True, exist_ok=True)
    curve.to_csv(OUT / "convergence.csv")

    ok, total, last = converged(curve["median"])
    per_run = runs.pivot(index="generation", columns="run", values="monitor_fitness")
    run_ok = sum(converged(per_run[c])[0] for c in per_run)
    print(f"median monitor fitness: generation 0 {curve['median'].iloc[0]:.4f}, "
          f"generation {curve.index[-1]} {curve['median'].iloc[-1]:.4f}")
    print(f"improvement over the run {total:.4f}; over the last 10 generations {last:.4f} "
          f"({last / total:.1%} of it) -> {'converged' if ok else 'NOT converged'}")
    print(f"runs meeting the rule on their own: {run_ok} of {per_run.shape[1]}")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.fill_between(curve.index, curve.q25, curve.q75, alpha=0.25, label="quartiles over 30 runs")
    ax.plot(curve.index, curve["median"], label="median over 30 runs")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness on 10 fixed training days\n(lower is better)")
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.text(curve.index[-1], 0.5, "POP and LEAST (0.5)", ha="right", va="bottom", fontsize=8, color="grey")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png", dpi=200)
    print("wrote", OUT / "convergence.png")


if __name__ == "__main__":
    main()
