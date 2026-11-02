"""F2.3 y F2.4 — Figuras de EDA que faltaban, con los datos del split temporal.

    fig6_mainstreaminess.png      distribución de mainstreaminess y cortes de los terciles (F2.3)
    fig7_cobertura_temporal.png   ventana de actividad por usuario y usuarios activos por año (F2.4)

    python -m src.report.eda_temporal
"""
import numpy as np
import pandas as pd

from ..data.config import load_config
from ..data.temporal import sequences_dir
from ..data.temporal_split import temporal_split_dir
from ..viz import NEUTRAL, SERIES, TEXT, TEXT2, ccdf, finish, new_fig


def fig_mainstreaminess(prof, name="fig6_mainstreaminess"):
    x = prof.mainstreaminess.to_numpy(dtype=float)
    x = x[x > 0]
    cuts = [prof.loc[prof.user_group == g, "mainstreaminess"].max() for g in ("niche", "middle")]
    fig, ax = new_fig(7.2, 3.9)
    bins = np.logspace(np.log10(x.min()), np.log10(x.max()), 60)
    ax.hist(x, bins=bins, color=SERIES[0], zorder=3)
    ax.set_xscale("log")
    top = ax.get_ylim()[1]
    # los dos cortes están cerca: una etiqueta a cada lado para que no se monten
    for c, lab, dx, ha in zip(cuts, ("niche | middle", "middle | mainstream"), (-6, 6), ("right", "left")):
        ax.axvline(c, color=NEUTRAL, lw=1.2, ls="--", zorder=4)
        ax.annotate(f"{lab}\n{c:,.0f}", xy=(c, top * 0.95), xytext=(dx, 0), textcoords="offset points",
                    va="top", ha=ha, color=TEXT, fontsize=8.5)
    ax.set_xlabel("mainstreaminess = mediana de P(i) del historial de train (escala log)", color=TEXT2, fontsize=9)
    ax.set_ylabel("usuarios", color=TEXT2, fontsize=9)
    return finish(fig, name, "Mainstreaminess de los usuarios",
                  f"{len(prof):,} usuarios del split temporal · terciles de igual tamaño")


def fig_temporal_coverage(users, name="fig7_cobertura_temporal"):
    first = pd.to_datetime(users.first_ts, unit="s")
    last = pd.to_datetime(users.last_ts, unit="s")
    days = np.maximum((last - first).dt.total_seconds().to_numpy() / 86400, 1)
    fig, (a1, a2) = new_fig(10.5, 4.0, ncols=2)
    ccdf(a1, days, SERIES[0], (30, 365, 1825))
    a1.set_xlabel("días entre la primera y la última escucha (mínimo 1)", color=TEXT2, fontsize=9)
    a1.set_ylabel("% de usuarios con al menos esa ventana", color=TEXT2, fontsize=9)
    years = np.arange(first.dt.year.min(), last.dt.year.max() + 1)
    active = [int(((first.dt.year <= y) & (last.dt.year >= y)).sum()) for y in years]
    a2.bar(years, active, color=SERIES[1], zorder=3)
    a2.set_xlabel("año", color=TEXT2, fontsize=9)
    a2.set_ylabel("usuarios con actividad en el año", color=TEXT2, fontsize=9)
    peak = int(np.argmax(active))
    a2.annotate(f"{active[peak]:,}", xy=(years[peak], active[peak]), xytext=(0, 4), textcoords="offset points",
                ha="center", color=TEXT, fontsize=8.5)
    return finish(fig, name, "Cobertura temporal de las secuencias",
                  f"{len(users):,} usuarios · actividad = entre su primera y su última escucha")


def run(cfg=None):
    cfg = cfg or load_config()
    prof = pd.read_parquet(temporal_split_dir(cfg) / "user_profiles.parquet")
    users = pd.read_parquet(sequences_dir(cfg) / "users.parquet")
    return fig_mainstreaminess(prof), fig_temporal_coverage(users)


if __name__ == "__main__":
    for p in run():
        print(p)
