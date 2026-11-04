"""Estilo común de las figuras del informe.

Paleta categórica validada (CVD all-pairs, modo claro): los 3 primeros slots del
sistema por defecto. Con 3 modelos no se necesitan más; si alguna vez hicieran falta,
NO se generan colores nuevos: se agrupa en 'Otros' o se usan small multiples.
"""
import matplotlib
import numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..data.config import ROOT, load_config

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e5e4e0"
NEUTRAL = "#8a8980"
COLORS = {"Random": "#2a78d6", "MostPopular": "#eb6834", "ItemKNN": "#1baf7a"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]

FIGDIR = ROOT / load_config()["paths"]["figures"]


def new_fig(w=7.2, h=4.2, ncols=1, nrows=1, **kw):
    fig, ax = plt.subplots(nrows, ncols, figsize=(w, h), facecolor=SURFACE, **kw)
    for a in np.atleast_1d(ax).ravel():
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, lw=0.6, zorder=0)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color(GRID)
        a.tick_params(colors=TEXT2, labelsize=8.5, length=0)
    return fig, ax


def finish(fig, name, title=None, subtitle=None):
    """Guarda la figura en reports/figures/<name>.png."""
    if title:
        fig.suptitle(title, color=TEXT, fontsize=11.5, fontweight="semibold", x=0.015, ha="left", y=0.985)
    if subtitle:
        fig.text(0.015, 0.915, subtitle, color=TEXT2, fontsize=8.5, ha="left")
    FIGDIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.90 if subtitle else 0.95))
    path = FIGDIR / f"{name}.png"
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return path


def ccdf(ax, v, color, marcas):
    """Curva de supervivencia: % de la población con al menos x. Exacta, sin binning."""
    x = np.sort(np.asarray(v, dtype=float))
    y = 100.0 * (1.0 - np.arange(len(x)) / len(x))
    ax.plot(x, y, color=color, lw=2.0, zorder=4)
    ax.set_xscale("log")
    ax.set_ylim(0, 104)
    for k in marcas:
        if k < x.max():
            pct = 100.0 * (x >= k).mean()
            ax.plot([k], [pct], marker="o", ms=6, color=color, mec="#fcfcfb", mew=1.5, zorder=5)
            ax.annotate(f"≥{k:,}: {pct:.0f}%", xy=(k, pct), xytext=(7, 7),
                        textcoords="offset points", color="#0b0b0b", fontsize=8.5, zorder=6)
    med = np.median(x)
    ax.axhline(50, color="#8a8980", lw=1.0, ls="--", zorder=2)
    ax.annotate(f"mediana = {med:,.0f}", xy=(x.min(), 50), xytext=(2, 5),
                textcoords="offset points", color="#52514e", fontsize=8)
    return med
