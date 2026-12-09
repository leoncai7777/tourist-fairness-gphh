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
Writes outputs/mo_test/summary.txt, per_run.csv, curve.csv and outputs/figures/multi_objective_*.png.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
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

    consistency(fronts, final)

    curve_rows = curves(fronts, final, reference, runs)
    plot_fronts(per_run, nsgp_front, wsgp_front, so, reference)
    plot_curves(curve_rows)
    plot_final(per_run)
    (mo_test.OUT / "summary.txt").write_text("\n".join(lines) + "\n")


def consistency(fronts, final):
    """Training-test consistency of each run's NSGP-II front (the rank-1 rules of generation 100).
    Training values: the rule's objectives on the last generation's training day, as saved in fronts_XX.csv.
    Zhang et al. (2019) use the mean ratio difference |f1/f2 (train) - f1/f2 (test)|; it is reported but
    breaks here, as the scaled f2 is near 0 for rules close to LEAST. The Spearman rank correlation of the
    rules between training and test, per objective and run, is used instead (ours)."""
    d = fronts[fronts.generation == fronts.generation.max()].join(final, on="rule", rsuffix="_test")
    ratio = (d.f1 / d.f2 - d.f1_test / d.f2_test).abs()
    rho = d.groupby("run").apply(lambda x: pd.Series({
        "f1": x.f1.corr(x.f1_test, method="spearman"), "f2": x.f2.corr(x.f2_test, method="spearman")}))
    say("Training-test consistency of the NSGP-II fronts (generation 100, training day of that generation vs test means):")
    say(f"  ratio difference (Zhang et al. 2019): median {ratio.median():.3f}, mean {ratio.mean():.1f}, "
        f"max {ratio.max():.1f}; {(d.f2.abs() < 0.05).mean():.0%} of rules have |training f2| < 0.05, so the ratio breaks")
    say(f"  Spearman rank correlation, training vs test, median over runs [lowest]: "
        f"f1 {rho.f1.median():.3f} [{rho.f1.min():.3f}], f2 {rho.f2.median():.3f} [{rho.f2.min():.3f}]")


def curves(fronts, final, reference, runs):
    """Test HV and IGD at generations 0, 20, ..., 100 (replicate 0): the NSGP-II rank-1 rules, and for
    WSGP the non-dominated set of the six weights' best rules at that generation."""
    path = mo_test.OUT / "curve.csv"
    if not path.exists():
        say("curve.csv not found; no curves")
        return None
    curve = test_points(pd.read_csv(path))
    final0 = test_points(pd.read_csv(mo_test.OUT / "final.csv").query("replicate == 0"))
    wpath = mo_test.OUT / "wsgp_curve.csv"
    wcurve = test_points(pd.read_csv(wpath)) if wpath.exists() else None
    wrules = pd.concat([mo_test.wsgp_curve_rules(), mo_test.wsgp_rules().assign(generation=100)])
    rows = []
    for g in mo_test.CURVE_GENERATIONS + [100]:
        points = final0 if g == 100 else curve
        for r in runs:
            F = nondominated(points.loc[fronts.rule[(fronts.run == r) & (fronts.generation == g)]])
            rows.append({"method": "NSGP-II", "generation": g, "run": r,
                         "hv": nsgp.hv(F, REF), "igd": nsgp.igd(F, reference)})
            if wcurve is not None:
                wp = final0 if g == 100 else wcurve
                W = nondominated(wp.loc[wrules.rule[(wrules.run == r) & (wrules.generation == g)]])
                rows.append({"method": "WSGP", "generation": g, "run": r,
                             "hv": nsgp.hv(W, REF), "igd": nsgp.igd(W, reference)})
    rows = pd.DataFrame(rows)
    rows.to_csv(mo_test.OUT / "curve_hv_igd.csv", index=False)
    say("Test HV / IGD by generation (replicate 0; median over runs):")
    for (m, g), d in rows.groupby(["method", "generation"]):
        say(f"  {m:8} generation {g:3d}: HV {d.hv.median():.4f}  IGD {d.igd.median():.4f}")
    return rows


# figure style shared with the single-objective trade-off figure
BLUE, ORANGE, GREEN, PURPLE, INK, INK2, GRID = ("#257de0", "#f47230", "#2e9e5b", "#7b4fd0", "#191919",
                                                "#666666", "#e6e6e6")
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
XLABEL = "f2 = scaled Ĝ, unevenness of visits over the sites (lower is fairer)\n0 = LEAST, 1 = POP"
YLABEL = "f1 = 1 − scaled mean $R_v$, visitor satisfaction\n(lower is more satisfied); 0 = POP, 1 = LEAST"


def label(ax, text, xy, dx=8, ha="left"):
    ax.annotate(text, xy, xytext=(dx, 0), textcoords="offset points", ha=ha, va="center", fontsize=8.5,
                color=INK, annotation_clip=False, zorder=5,
                bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))


def reference_points():
    """Test (f1, f2) of POP, LEAST, random, real routes (simulated) and the recorded day itself."""
    import sim
    b = json.loads((search.OUT / "bounds.json").read_text())
    s = pd.read_csv(test_eval.OUT / "summary.csv", index_col=0)
    world = sim.World.load()
    real_g = np.mean([sim.gini_hat(d.observed.x[d.available]) for d in map(world.day, test_eval.test_dates())])
    rows = {name: s.loc[key, ["mean_R", "G_hat"]].values for name, key in
            (("POP", "POP"), ("LEAST", "LEAST"), ("random", "random"), ("real routes (simulated)", "observed order"))}
    rows["real routes"] = (0.0, real_g)                    # R_v = 0 by definition on the recorded day
    return {name: nsgp.objectives(r, g, b) for name, (r, g) in rows.items()}


def plot_fronts(per_run, nsgp_front, wsgp_front, so, reference):
    """The run with the median test HV for each method, with the 30 single-objective rules, LEAST and POP."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    # as in her papers (2019 Fig. 7; 2022 SSCI Fig. 8; 2022 TCYB Fig. 11): the NSGP-II front of the median-HV
    # run as points joined by lines; the WSGP rules (one per weight) as separate points, not joined
    r = int(per_run.sort_values("nsgp_hv").run.iloc[len(per_run) // 2])
    F = nsgp_front[r][np.argsort(nsgp_front[r][:, 1])]
    ax.plot(F[:, 1], F[:, 0], marker="o", ms=4.5, lw=1.2, color=PURPLE, zorder=3, clip_on=False,
            label="NSGP-II front (median-HV run)")
    r = int(per_run.sort_values("wsgp_hv").run.iloc[len(per_run) // 2])
    W = wsgp_front[r]
    ax.scatter(W[:, 1], W[:, 0], s=45, marker="^", color=GREEN, edgecolor="white", lw=0.8, zorder=4,
               clip_on=False, label="WSGP front (median-HV run)")
    ax.scatter(so.f2, so.f1, s=26, color=BLUE, edgecolor="white", lw=0.8, zorder=2, clip_on=False,
               label="single-objective GP rules (30 runs)")
    pts = reference_points()
    refs = ["POP", "LEAST"]
    ax.scatter([pts[n][1] for n in refs], [pts[n][0] for n in refs], s=55, marker="s", color=ORANGE,
               edgecolor="white", lw=1, zorder=4, clip_on=False, label="reference rules")
    label(ax, "LEAST", (pts["LEAST"][1], pts["LEAST"][0]))
    label(ax, "POP", (pts["POP"][1], pts["POP"][0]), dx=-8, ha="right")
    ax.annotate("better", xy=(0.05, 0.05), xytext=(0.2, 0.2), fontsize=8.5, color=INK2, ha="center",
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1))
    # some front rules are a little below 0 (more satisfying than POP or more even than LEAST), so the
    # axes start at -0.1; ticks start at 0
    ax.set_xlim(-0.1, 1.1)
    ax.set_ylim(-0.1, 1.1)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(YLABEL)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Test results: NSGP-II, WSGP and single-objective GP", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "multi_objective_test_fronts.png", dpi=200)


def half_violins(ax, data, positions, colour, side):
    """Violins cut in half (left or right of each position), outlined, with the median (solid) and the
    quartiles (dashed) drawn across the half, as in her split violin plots (2022, 2024)."""
    parts = ax.violinplot(data, positions=positions, widths=14, showextrema=False)
    for body, x, d in zip(parts["bodies"], positions, data):
        v = body.get_paths()[0].vertices
        v[:, 0] = np.clip(v[:, 0], -np.inf, x) if side == "left" else np.clip(v[:, 0], x, np.inf)
        body.set_facecolor(to_rgba(colour, 0.45))
        body.set_edgecolor("#4d4d4d")
        body.set_linewidth(0.8)
        body.set_alpha(None)
        edge = v[np.abs(v[:, 0] - x) > 1e-9]          # the curved side of the half violin
        edge = edge[np.argsort(edge[:, 1])]
        for q, style, lw in zip(np.percentile(d, [25, 50, 75]), [(0, (3, 2)), "-", (0, (3, 2))], [0.8, 1.2, 0.8]):
            xe = np.interp(q, edge[:, 1], edge[:, 0])
            ax.plot([x, xe], [q, q], color="#333333", lw=lw, ls=style)


def plot_curves(rows):
    if rows is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    g = sorted(rows.generation.unique())
    for ax, col, label_ in ((axes[0], "hv", "Test HV (higher is better)"),
                            (axes[1], "igd", "Test IGD (lower is better)")):
        for method, colour, side in (("NSGP-II", PURPLE, "left"), ("WSGP", GREEN, "right")):
            d = rows[rows.method == method]
            if len(d):
                half_violins(ax, [d[col][d.generation == x].values for x in g], g, colour, side)
        ax.set_xticks(g)
        ax.set_xlabel("Generation")
        ax.set_ylabel(label_)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.45) for c in (PURPLE, GREEN)]
    fig.legend(handles, ["NSGP-II", "WSGP"], loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    fig.suptitle("Test HV and IGD over generations (30 runs; solid = median, dashed = quartiles)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG / "multi_objective_hv_igd.png", dpi=200)


def plot_final(per_run):
    """Final test HV and IGD of the two methods over 30 runs: violins with a box plot inside, as in her
    2024 paper (Figs. 9 and 10)."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.4))
    for ax, cols, label_ in ((axes[0], ("nsgp_hv", "wsgp_hv"), "Test HV (higher is better)"),
                             (axes[1], ("nsgp_igd", "wsgp_igd"), "Test IGD (lower is better)")):
        data = [per_run[c].values for c in cols]
        parts = ax.violinplot(data, positions=[1, 2], widths=0.7, showextrema=False)
        for body, colour in zip(parts["bodies"], (PURPLE, GREEN)):
            body.set_facecolor(to_rgba(colour, 0.25))
            body.set_edgecolor(colour)
            body.set_linewidth(1.2)
            body.set_alpha(None)
        bp = ax.boxplot(data, positions=[1, 2], widths=0.18, patch_artist=True, showfliers=True,
                        medianprops=dict(color=INK, lw=1.2), flierprops=dict(marker="o", ms=3, mec=INK2))
        for box, colour in zip(bp["boxes"], (PURPLE, GREEN)):
            box.set_facecolor("white")
            box.set_edgecolor(colour)
        ax.set_xticks([1, 2], ["NSGP-II", "WSGP"])
        ax.set_ylabel(label_)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Final test HV and IGD (30 runs; Wilcoxon rank-sum p < 0.001 for both)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "multi_objective_final_hv_igd.png", dpi=200)


if __name__ == "__main__":
    main()
