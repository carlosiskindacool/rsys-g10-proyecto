"""F17: figures for the final paper, drawn only from the consolidated results of paper_results.

    python -m src.report.paper_results      # first: writes reports/entrega_3/generado/
    python -m src.report.paper_figures      # then: writes reports/entrega_3/figuras/
                                            #   (fig_ablaciones and fig_frontera, .pdf and .png)

fig_ablaciones reads comparaciones_pareadas.csv. fig_frontera is Figure 1 of the paper and reads the
F12.2 frontier that src.report.reranking_frontier already wrote (reports/reranking_frontier_{scopes,
quality,selection}.csv and reranking_frontier.json). Never trains, infers or re-scores lists.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402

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


# frontier models in the paper's order: marker shape is the secondary encoding of the model
PANELS = [("all", "Global"), ("niche", "Niche"), ("middle", "Middle"), ("mainstream", "Mainstream")]
FRONT_MODELS = [("SASRec", "SASRec", "#257de0", "-", "o", 3.2),
                ("SQN", "SQN-B", "#f47230", "-", "s", 3.0)]
GOOD, CRITICAL, CRITICAL_TINT, MUTED = "#0aac23", "#dc3c3d", "#fbe4e4", "#666666"
# where each model's label sits in panel (a), in axes fractions (paper layout)
LABEL_AT = {"SQN": (0.17, 0.95), "SASRec": (0.40, 0.33)}


def _comma(x, digits):
    return f"{x:.{digits}f}".replace(".", ",")


def _lam(x):
    return f"{x:g}".replace(".", ",")


def frontier(out, prefix=FRONTIER):
    """Paper Figure 1: (a) global quality–mismatch frontier of the median re-ranking with the lambda
    chosen for each model; (b) relative nDCG@10 drop of both models at the larger chosen lambda, per
    user group, against the admissible drop. Reads the F12.2 frontier artifacts only."""
    scopes = pd.read_csv(f"{prefix}_scopes.csv")
    quality = pd.read_csv(f"{prefix}_quality.csv")
    selection = pd.read_csv(f"{prefix}_selection.csv").set_index("model")["lambda"]
    max_drop = json.loads(Path(f"{prefix}.json").read_text())["quality"]["max_relative_ndcg_drop"]
    abs_col, ndcg_col = "Median abs %ΔMedian", "nDCG@10"
    glob = scopes[(scopes.scope == "global") & (scopes.stratum == "all")]

    fig, (ax, tab) = plt.subplots(2, 1, figsize=(3.4, 4.6), gridspec_kw={"height_ratios": [3.1, 1.75],
                                                                          "hspace": 0.42})
    for model, label, color, ls, marker, ms in FRONT_MODELS:
        r = glob[glob.model == model].sort_values("lambda")
        if r.empty:
            raise KeyError(f"missing global frontier of {model} in {prefix}_scopes.csv")
        ax.plot(r[abs_col], r[ndcg_col], color=color, lw=1.4, ls=ls, marker=marker, ms=ms, zorder=3)
        lam = selection[model]
        chosen = r[np.isclose(r["lambda"], lam)]
        if len(chosen) != 1:
            raise KeyError(f"selected lambda {lam} of {model} is not on its frontier")
        x, y = float(chosen[abs_col].iloc[0]), float(chosen[ndcg_col].iloc[0])
        ax.plot(x, y, marker=marker, ms=7.5, mfc="white", mec=color, mew=1.6, ls="none", zorder=4)
        tx, ty = LABEL_AT[model]
        ax.annotate(f"{label}  λ = {_comma(lam, 2)}", xy=(x, y), xytext=(tx, ty), textcoords="axes fraction",
                    fontsize=6.5, fontweight="bold", color=TEXT, va="center", ha="left",
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.9,
                                "connectionstyle": "angle,angleA=0,angleB=90,rad=0", "shrinkB": 4})
        ax.text(tx, ty - 0.065, f"Desajuste del {_comma(x, 2)} %", transform=ax.transAxes, fontsize=6.5,
                color=TEXT, va="center", ha="left")
    ax.set_xlim(left=0)
    ax.set_xlabel("Desajuste global (%)", fontsize=7, color=TEXT)
    ax.set_ylabel("nDCG@10", fontsize=7, color=TEXT)
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _comma(v, 3)))
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT, labelsize=6.5, length=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#9c9c9c")
    ax.set_title("(a) Configuración elegida para cada modelo", fontsize=7.5, color=TEXT, pad=6)

    # (b) both models at the larger chosen lambda: the one that only some of them admit
    lam_b = float(selection.max())
    tab.axis("off")
    tab.set_xlim(0, 1)
    tab.set_ylim(0, 1)
    tab.set_title(f"(b) ¿Ambos modelos admiten λ = {_comma(lam_b, 2)}?", fontsize=7.5, color=TEXT, pad=6)
    tab.text(0.5, 1.02, f"Caída de nDCG@10 frente a SASRec sin reordenar\nSe admite hasta un "
             f"{_comma(100 * max_drop, 0)} % en cada fila.", fontsize=6, color=MUTED, ha="center", va="top",
             transform=tab.transAxes)
    cols = [(0.02, "Perfil", None)] + [(x0, label, model) for x0, (model, label, *_)
                                       in zip((0.30, 0.66), FRONT_MODELS)]
    top, step = 0.70, 0.15
    for x0, head, model in cols:
        color = next((c for m, _, c, *_ in FRONT_MODELS if m == model), TEXT)
        tab.text(x0, top, head, fontsize=6.5, fontweight="bold", color=TEXT, va="center")
        if model:
            tab.plot([x0, x0 + 0.05], [top - 0.07, top - 0.07], color=color, lw=1.6)
    tab.plot([0, 1], [top - 0.1, top - 0.1], color="#9c9c9c", lw=0.6)
    for i, (stratum, name) in enumerate(PANELS):
        y = top - (i + 1) * step - 0.03
        tab.text(0.02, y, name, fontsize=6.5, color=TEXT, va="center")
        for x0, _, model in cols[1:]:
            q = quality[(quality.model == model) & (quality.group == stratum) & np.isclose(quality["lambda"], lam_b)]
            if len(q) != 1:
                raise KeyError(f"missing quality check of {model} / {stratum} at lambda {lam_b}")
            drop, ok = 100 * float(q.relative_drop.iloc[0]), bool(q.passes.iloc[0])
            if not ok:
                tab.add_patch(plt.Rectangle((x0 - 0.02, y - step / 2 + 0.01), 0.31, step - 0.02,
                                            color=CRITICAL_TINT, lw=0, zorder=0))
            tab.text(x0, y, f"{_comma(drop, 2)} %", fontsize=6.5, color=TEXT, va="center")
            tab.text(x0 + 0.14, y, "✓" if ok else "✗", fontsize=6.5, color=GOOD if ok else CRITICAL,
                     va="center", fontweight="bold")
            tab.text(x0 + 0.18, y, "Cumple" if ok else "Excede", fontsize=6.5, color=TEXT, va="center")
    fig.subplots_adjust(left=0.17, right=0.97, top=0.95, bottom=0.03)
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
