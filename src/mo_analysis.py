"""
Analysis of the multi-objective test results (after mo_test.py).

Per run, a method's test front is the non-dominated set of its rules' test objectives
(mean over test days and replicates):
- NSGP-II: the rank-1 rules of the last generation;
- WSGP: the six rules of run r, one per weight.
Measures (Zhang, Mei and Zhang 2019): HV against the reference point of nsgp.SETTINGS, and IGD against
the non-dominated points of all methods and runs; Wilcoxon rank-sum test, alpha 0.05.

Comparison with single-objective GP (weights 0.5/0.5, outputs/test): per run, whether a rule on the
NSGP-II test front dominates the single-objective rule, and the best 0.5 f1 + 0.5 f2 on that front
against the single-objective rule's test fitness.

Run from the repository root (needs SciPy, environment gphh6):  python3 src/mo_analysis.py
Writes outputs/mo_test/summary.txt, per_run.csv, curve.csv and outputs/figures/mo_*.png.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ranksums  # noqa: E402

import mo_test  # noqa: E402
import nsgp  # noqa: E402
import search  # noqa: E402
import test_eval  # noqa: E402

FIG = mo_test.ROOT / "figures"
REF = nsgp.SETTINGS["reference_point"]
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def nondominated(F):
    F = np.asarray(F, float)
    return F[nsgp.nondominated_ranks(F) == 0]


def test_points(scores):
    return scores.groupby("rule")[["f1", "f2"]].mean()


def so_points():
    """Single-objective rule of each run: test f1, f2 and fitness (outputs/test/scores.csv)."""
    b = json.loads((search.OUT / "bounds.json").read_text())
    s = pd.read_csv(test_eval.OUT / "scores.csv")
    s = s[s.rule.str.startswith("GP run")].copy()
    f = np.array([nsgp.objectives(r, g, b) for r, g in zip(s.mean_R, s.G_hat)])
    s["f1"], s["f2"] = f[:, 0], f[:, 1]
    s["run"] = s.rule.str[-2:].astype(int)
    return s.groupby("run")[["f1", "f2", "fitness"]].mean()


def compare(label, a, b, names, lower_better=False):
    stat, p = ranksums(a, b)
    better = names[0] if (np.median(a) < np.median(b)) == lower_better else names[1]
    say(f"  {label}: {names[0]} {np.mean(a):.4f} ({np.std(a, ddof=1):.4f}) vs {names[1]} "
        f"{np.mean(b):.4f} ({np.std(b, ddof=1):.4f}); rank-sum p = {p:.3g}"
        + (f" ({better} better)" if p < 0.05 else " (no significant difference)"))


def main():
    fronts = mo_test.nsgp_fronts()
    final = test_points(pd.read_csv(mo_test.OUT / "final.csv"))
    wsgp = mo_test.wsgp_rules().join(final, on="rule")
    so = so_points()
    runs = sorted(fronts.run.unique())

    nsgp_front = {r: nondominated(final.loc[fronts.rule[(fronts.run == r) & (fronts.generation == 100)]])
                  for r in runs}
    wsgp_front = {r: nondominated(wsgp.loc[wsgp.run == r, ["f1", "f2"]]) for r in runs}
    reference = nondominated(np.vstack(list(nsgp_front.values()) + list(wsgp_front.values())))

    rows = []
    for r in runs:
        nf, wf = nsgp_front[r], wsgp_front[r]
        s = so.loc[r]
        dominating = np.sum(np.all(nf <= s[["f1", "f2"]].values, axis=1)
                            & np.any(nf < s[["f1", "f2"]].values, axis=1))
        rows.append({"run": r, "nsgp_size": len(nf), "wsgp_size": len(wf),
                     "nsgp_hv": nsgp.hv(nf, REF), "wsgp_hv": nsgp.hv(wf, REF),
                     "nsgp_igd": nsgp.igd(nf, reference), "wsgp_igd": nsgp.igd(wf, reference),
                     "so_f1": s.f1, "so_f2": s.f2, "so_fitness": s.fitness,
                     "nsgp_rules_dominating_so": dominating,
                     "nsgp_best_equal_weight": float(np.min(0.5 * nf[:, 0] + 0.5 * nf[:, 1]))})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(mo_test.OUT / "per_run.csv", index=False)

    say(f"Test fronts over {len(runs)} runs; HV reference point {REF}; IGD reference front "
        f"{len(reference)} points (non-dominated over all methods and runs).")
    say(f"Front size on test: NSGP-II mean {per_run.nsgp_size.mean():.1f}, WSGP mean {per_run.wsgp_size.mean():.1f}")
    say("NSGP-II vs WSGP (HV higher is better, IGD lower is better):")
    compare("HV", per_run.nsgp_hv, per_run.wsgp_hv, ("NSGP-II", "WSGP"))
    compare("IGD", per_run.nsgp_igd, per_run.wsgp_igd, ("NSGP-II", "WSGP"), lower_better=True)
    say("WSGP rules by weight (test mean f1, f2 over 30 runs):")
    for w, g in wsgp.groupby("weights", sort=False):
        say(f"  {w:9} f1 {g.f1.mean():.3f}  f2 {g.f2.mean():.3f}")
    say("NSGP-II vs single-objective GP (0.5/0.5):")
    dominated = (per_run.nsgp_rules_dominating_so > 0).sum()
    say(f"  single-objective rule dominated by the NSGP-II test front in {dominated} of {len(runs)} runs "
        f"(median {per_run.nsgp_rules_dominating_so.median():.0f} dominating rules)")
    compare("0.5 f1 + 0.5 f2 (lower is better)", per_run.nsgp_best_equal_weight, per_run.so_fitness,
            ("NSGP-II best on front", "single-objective"), lower_better=True)
    say("  note: the NSGP-II value is picked on the test set from the whole front, the single-objective "
        "value is one rule fixed before testing")

    curve_rows = curves(fronts, final, reference, runs)
    plot_fronts(per_run, nsgp_front, wsgp_front, so, reference)
    plot_curves(curve_rows)
    (mo_test.OUT / "summary.txt").write_text("\n".join(lines) + "\n")


def curves(fronts, final, reference, runs):
    """Test HV and IGD of the rank-1 rules at generations 0, 20, ..., 100 (replicate 0)."""
    path = mo_test.OUT / "curve.csv"
    if not path.exists():
        say("curve.csv not found; no curves")
        return None
    curve = test_points(pd.read_csv(path))
    final0 = test_points(pd.read_csv(mo_test.OUT / "final.csv").query("replicate == 0"))
    rows = []
    for g in mo_test.CURVE_GENERATIONS + [100]:
        points = final0 if g == 100 else curve
        for r in runs:
            F = nondominated(points.loc[fronts.rule[(fronts.run == r) & (fronts.generation == g)]])
            rows.append({"generation": g, "run": r, "hv": nsgp.hv(F, REF), "igd": nsgp.igd(F, reference)})
    rows = pd.DataFrame(rows)
    rows.to_csv(mo_test.OUT / "curve_hv_igd.csv", index=False)
    say("Test HV / IGD of the NSGP-II rank-1 rules by generation (replicate 0; median over runs):")
    for g, d in rows.groupby("generation"):
        say(f"  generation {g:3d}: HV {d.hv.median():.4f}  IGD {d.igd.median():.4f}")
    return rows


def plot_fronts(per_run, nsgp_front, wsgp_front, so, reference):
    """The run with the median test HV for each method, with the single-objective rule of that run."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(*reference[np.argsort(reference[:, 0])][:, ::-1].T, color="0.75", lw=1, label="reference front (all runs)")
    for name, fronts, col, colour, marker in (("NSGP-II", nsgp_front, "nsgp_hv", "#2a6fb0", "o"),
                                             ("WSGP", wsgp_front, "wsgp_hv", "#d0802a", "s")):
        r = int(per_run.sort_values(col).run.iloc[len(per_run) // 2])
        F = fronts[r][np.argsort(fronts[r][:, 0])]
        ax.plot(*F[:, ::-1].T, marker=marker, ms=4, lw=1, color=colour, label=f"{name}, median-HV run {r}")
    ax.scatter(so.f2, so.f1, s=12, color="0.2", marker="x", label="single-objective rules (30 runs)")
    ax.scatter([0, 1], [1, 0], s=40, color="0.2", marker="D")
    ax.annotate("LEAST", (0, 1), textcoords="offset points", xytext=(6, 4))
    ax.annotate("POP", (1, 0), textcoords="offset points", xytext=(-8, 6))
    ax.set_xlabel("f2 = scaled Ĝ, unevenness of visits (lower is fairer); 0 = LEAST, 1 = POP")
    ax.set_ylabel("f1 = 1 − scaled mean $R_v$, visitor satisfaction\n(lower is more satisfied); 0 = POP, 1 = LEAST")
    ax.set_title("Test fronts")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "mo_fronts.png", dpi=200)


def plot_curves(rows):
    if rows is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, col, label in ((axes[0], "hv", "test HV"), (axes[1], "igd", "test IGD")):
        g = sorted(rows.generation.unique())
        ax.violinplot([rows[col][rows.generation == x] for x in g], positions=g, widths=12, showmedians=True)
        ax.set_xlabel("generation")
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("NSGP-II rank-1 rules on the test days, 30 runs")
    fig.tight_layout()
    fig.savefig(FIG / "mo_curves.png", dpi=200)


if __name__ == "__main__":
    main()
