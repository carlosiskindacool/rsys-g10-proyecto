"""F17: figures for the final paper, drawn only from the consolidated results of paper_results.

    python -m src.report.paper_results      # first: writes reports/entrega_3/generado/
    python -m src.report.paper_figures      # then: writes reports/entrega_3/figuras/
                                            #   (fig_ablaciones and fig_frontera, .pdf and .png)

fig_ablaciones reads comparaciones_pareadas.csv. fig_frontera reads the F12.2 frontier that
src.report.reranking_frontier already wrote (reports/reranking_frontier_{scopes,selection}.csv and
reranking_frontier.json). Never trains, infers or re-scores lists.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "reports" / "entrega_3" / "generado"
OUT = ROOT / "reports" / "entrega_3" / "figuras"
FRONTIER = ROOT / "reports" / "reranking_frontier"  # prefix of the F12.2 frontier artifacts

# training-time contrasts (re-ranking moves |delta| by ~50 pp and would flatten this scale)
ROWS = [
    ("SQN-B − SASRec", "SQN-B − SASRec"),
    ("SQN-Bias recortada − SQN-B", "Recortada − SQN-B"),
    ("SQN-Bias simétrica − SQN-B", "Simétrica − SQN-B"),
    ("SQN-Bias γ=0 − SQN-B", "Recortada γ=0 − SQN-B"),
    ("SAC-Bias − SASRec", "SAC-Bias − SASRec"),
    ("WeightedCE − SASRec", "WeightedCE − SASRec"),
    ("WeightedCE − SQN-Bias recortada", "WeightedCE − Recortada"),
]
# validated categorical order (dataviz default palette, light): blue, orange, aqua, yellow;
# low-contrast slots carry a distinct marker shape and a legend as secondary encoding.
SCOPES = [("all", "Global", "#257de0", "o", 7.5),
          ("niche", "Niche", "#f47230", "s", 5),
          ("middle", "Middle", "#00b894", "^", 5.5),
          ("mainstream", "Mainstream", "#f2a600", "D", 4.5)]
TEXT, GRID = "#191919", "#e6e6e6"


def forest(paired, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1), sharey=True, gridspec_kw={"wspace": 0.08})
    n = len(ROWS)
    offsets = {"all": 0.27, "niche": 0.09, "middle": -0.09, "mainstream": -0.27}
    for ax, metric, xlabel, scale in ((axes[0], "abs_delta_median", r"$\Delta$ mediana $|\Delta_u|$ (pp)", 1),
                                      (axes[1], "ndcg", r"$\Delta$ nDCG@10 ($\times 10^{-3}$)", 1e3)):
        ax.axvline(0, color="#9c9c9c", lw=1, zorder=1)
        labelled = set()
        for i, (comp, _) in enumerate(ROWS):
            y = n - 1 - i
            for scope, label, color, marker, size in SCOPES:
                r = paired[(paired.comparison == comp) & (paired.scope == scope) & (paired.metric == metric)]
                if r.empty and scope == "all":
                    raise KeyError(f"missing {comp} / {metric} in comparaciones_pareadas.csv")
                if r.empty:  # SQN-B − SASRec comes from final_metrics_val.md, global only
                    continue
                r = r.iloc[0]
                yy = y + offsets[scope]
                ax.plot([r.lo * scale, r.hi * scale], [yy, yy], color=color, lw=2 if scope == "all" else 1.2,
                        solid_capstyle="round", zorder=2)
                ax.plot(r.estimate * scale, yy, marker=marker, ms=size, color=color, mec="white", mew=1,
                        ls="none", zorder=3, label=None if scope in labelled else label)
                labelled.add(scope)
        ax.set_xlabel(xlabel, color=TEXT, fontsize=8)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(colors=TEXT, labelsize=7.5, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#9c9c9c")
        for y in range(n - 1):
            ax.axhline(y + 0.5, color=GRID, lw=0.5, zorder=0)
    axes[0].set_yticks(range(n))
    axes[0].set_yticklabels([label for _, label in ROWS][::-1], fontsize=7.5, color=TEXT)
    axes[0].set_ylim(-0.6, n - 0.4)
    axes[0].text(0.02, 1.01, "← menos desajuste", transform=axes[0].transAxes, fontsize=7, color="#666666",
                 va="bottom")
    axes[1].text(0.98, 1.01, "más calidad →", transform=axes[1].transAxes, fontsize=7, color="#666666",
                 va="bottom", ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.55, -0.02), handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.93, bottom=0.25)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_ablaciones.{ext}", dpi=300)
    plt.close(fig)


# frontier panels and models, in the paper's order; line style is the secondary encoding of the model
PANELS = [("all", "Global"), ("niche", "Niche"), ("middle", "Middle"), ("mainstream", "Mainstream")]
FRONT_MODELS = [("SASRec", "SASRec", "#257de0", "-.", "o", 2.5),
                ("SQN", "SQN-B", "#f47230", "--", "s", 2.2)]


def _comma(x, digits):
    return f"{x:.{digits}f}".replace(".", ",")


def _lam(x):
    return f"{x:g}".replace(".", ",")


def frontier(out, prefix=FRONTIER):
    """Quality–mismatch frontier of the median re-ranking (paper Figure 1), one panel per user group."""
    scopes = pd.read_csv(f"{prefix}_scopes.csv")
    selection = pd.read_csv(f"{prefix}_selection.csv").set_index("model")["lambda"]
    quality = json.loads(Path(f"{prefix}.json").read_text())["quality"]
    max_drop, reference = quality["max_relative_ndcg_drop"], f"SASRec ({quality['reference']})"
    abs_col, ndcg_col = "Median abs %ΔMedian", "nDCG@10"
    groups = scopes[scopes.scope.isin(["global", "group"])]

    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.0, 2.35), gridspec_kw={"wspace": 0.32})
    for ax, (stratum, title) in zip(axes, PANELS):
        rows = groups[groups.stratum == stratum]
        ref = rows[rows.model == reference]
        if len(ref) != 1:
            raise KeyError(f"missing reference {reference} for {stratum} in {prefix}_scopes.csv")
        ref = ref.iloc[0]
        ax.axhline((1 - max_drop) * ref[ndcg_col], color="#8c8c8c", lw=0.9, ls=(0, (4, 3)), zorder=1,
                   label=f"límite: −{_comma(100 * max_drop, 0)} % nDCG de SASRec")
        for model, label, color, ls, marker, ms in FRONT_MODELS:
            r = rows[rows.model == model].sort_values("lambda")
            if r.empty:
                raise KeyError(f"missing frontier of {model} for {stratum}")
            ax.plot(r[abs_col], r[ndcg_col], color=color, lw=1.4, ls=ls, marker=marker, ms=ms, zorder=3,
                    label=f"{label} + reordenamiento")
            lam = selection[model]
            chosen = r[np.isclose(r["lambda"], lam)]
            if len(chosen) != 1:
                raise KeyError(f"selected lambda {lam} of {model} is not on its frontier")
            ax.scatter(chosen[abs_col], chosen[ndcg_col], s=70, facecolors="white", edgecolors=color, lw=1.6,
                       zorder=4, label=rf"{label}: $\lambda^\star$ = {_lam(lam)}")
        ax.scatter([ref[abs_col]], [ref[ndcg_col]], marker="*", s=70, color=TEXT, zorder=5,
                   label="SASRec sin reordenar")
        ax.set_title(title, fontsize=8.5, color=TEXT, loc="left", pad=3)
        ax.set_xlabel(r"mediana $|\Delta_u|$ (%)", fontsize=7.5, color=TEXT)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: _comma(x, 0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: _comma(y, 3)))
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(colors=TEXT, labelsize=7, length=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#9c9c9c")
    axes[0].set_ylabel("nDCG@10", fontsize=7.5, color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    # filled by columns: límite, λ* SASRec, λ* SQN-B on top; the two lines and the star below
    fig.legend(handles, labels, loc="lower center", ncol=3,
               frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01), handlelength=2.6, columnspacing=1.6)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.91, bottom=0.36)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_frontera.{ext}", dpi=300)
    plt.close(fig)


def run(gen=GEN, out=OUT, frontier_prefix=FRONTIER):
    out.mkdir(parents=True, exist_ok=True)
    paired = pd.read_csv(gen / "comparaciones_pareadas.csv")
    forest(paired, out)
    frontier(out, frontier_prefix)
    return sorted(p.name for p in out.iterdir())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gen", type=Path, default=GEN)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    print("\n".join(run(a.gen, a.out)))


if __name__ == "__main__":
    main()
