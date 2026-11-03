"""F13.1 — Análisis niche/middle/mainstream controlando el largo del historial -> reports/stratified.md.

Los terciles de mainstreaminess están confundidos con el largo del historial: los usuarios mainstream tienen
historiales más cortos, y el largo cambia por sí solo el nDCG y el %ΔMedian. Aquí se comparan los grupos
dentro de quintiles de largo de historial (ítems distintos en train), para H1 y para el split temporal.

    python -m src.report.stratified
"""
import numpy as np
import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.temporal_split import temporal_split_dir
from .baselines_temporal import runs_dir
from .h1_results import _tbl

GROUPS = ["niche", "middle", "mainstream"]
MODELS = ["Random", "MostPopular", "ItemKNN"]


def stratify(per_user, profiles, n_bins=5):
    """Agrega `n_items`, `user_group` y `hist_q` (Q1 = historiales más cortos), por rango y sin empates."""
    df = per_user.drop(columns=["user_group"], errors="ignore").merge(
        profiles[["user_idx", "n_items", "user_group"]], on="user_idx")
    order = np.lexsort((df.user_idx.to_numpy(), df.n_items.to_numpy()))
    pos = np.empty(len(df), dtype=np.int64)
    pos[order] = np.arange(len(df))
    df["hist_q"] = "Q" + ((pos * n_bins) // len(df) + 1).astype(str)
    return df


def group_tables(df):
    """(nDCG medio, mediana de %ΔMedian, rango de historial) por quintil × grupo."""
    ndcg = df.pivot_table(index="hist_q", columns="user_group", values="ndcg", aggfunc="mean")[GROUPS]
    dmed = df.pivot_table(index="hist_q", columns="user_group", values="delta_median", aggfunc="median")[GROUPS]
    rng = df.groupby("hist_q").n_items.agg(["min", "median", "max"])
    for t in (ndcg, dmed):
        t.index = [f"{q} ({int(rng.loc[q, 'min']):,}–{int(rng.loc[q, 'max']):,})" for q in t.index]
        t.index.name = "Quintil (ítems en train)"
    return ndcg, dmed


def _sources(cfg):
    h1 = processed_dir(cfg) / "splits" / "seed_42"
    yield ("H1 (split aleatorio)", pd.read_parquet(h1 / "user_profiles.parquet"),
           {m: h1 / f"eval_k10_{m}.parquet" for m in MODELS})
    tdir = runs_dir(cfg) / "test"
    yield ("Split temporal, corte test", pd.read_parquet(temporal_split_dir(cfg) / "user_profiles.parquet"),
           {m: tdir / m / "per_user.parquet" for m in (*MODELS, "SASRec")})


def run(cfg=None):
    cfg = cfg or load_config()
    L = []; w = L.append
    w("# Grupos de usuario controlando el largo del historial (F13.1)\n")
    w("_Generado por `src/report/stratified.py`. Insumo para corregir la lectura de RQ2b._\n")
    w("Los terciles niche/middle/mainstream se definen por la mediana de popularidad del historial de train. "
      "Esos grupos difieren también en el largo del historial, y el largo cambia por sí solo la calidad y el "
      "sesgo: comparar grupos sin controlarlo mezcla los dos efectos. Aquí cada usuario se ubica además en un "
      "quintil de largo de historial (Q1 = más corto) y los grupos se comparan dentro de cada quintil.\n")
    w("**Advertencia sobre MostPopular.** MostPopular recomienda casi la misma lista a todos, así que el numerador "
      "de %ΔMedian es casi constante, mientras que los grupos se definen justo por el denominador (la mediana del "
      "historial). Que el desplazamiento sea mayor para niche que para mainstream es una consecuencia de la "
      "definición, no un hallazgo sobre el modelo.\n")
    for title, prof, files in _sources(cfg):
        files = {m: f for m, f in files.items() if m in MODELS or f.exists()}   # SASRec solo si ya se evaluó
        if not all(f.exists() for f in files.values()):
            w(f"## {title}\n\n_Sin evaluaciones disponibles: correr primero la evaluación correspondiente._\n")
            continue
        w(f"## {title}\n")
        lens = prof.groupby("user_group").n_items.median().reindex(GROUPS)
        w("Ítems distintos en train (mediana) por grupo: " +
          ", ".join(f"{g} {v:,.0f}" for g, v in lens.items()) + ".\n")
        for m in files:
            df = stratify(pd.read_parquet(files[m]), prof)
            ndcg, dmed = group_tables(df)
            gap_raw = df.groupby("user_group").ndcg.mean().reindex(GROUPS)
            gap_within = (ndcg.max(axis=1) - ndcg.min(axis=1)).max()
            order = int(((dmed["mainstream"] > dmed["middle"]) & (dmed["middle"] > dmed["niche"])).sum())
            w(f"### {m}\n")
            w(f"- nDCG@10 por grupo sin controlar: " +
              ", ".join(f"{g} {v:.4f}" for g, v in gap_raw.items()) +
              f" (brecha {gap_raw.max() - gap_raw.min():.4f}). Dentro de un mismo quintil, la mayor brecha entre "
              f"grupos es {gap_within:.4f}.")
            w(f"- %ΔMedian: el orden mainstream > middle > niche se da en {order} de {len(dmed)} quintiles.\n")
            w("**nDCG@10 medio**\n")
            w(_tbl(ndcg, fmt="{:.4f}") + "\n")
            w("**Mediana de %ΔMedian**\n")
            w(_tbl(dmed, fmt="{:+,.1f}%") + "\n")
    out = ROOT / cfg["paths"]["reports"] / "stratified.md"
    out.write_text("\n".join(L))
    return out


if __name__ == "__main__":
    print(run())
