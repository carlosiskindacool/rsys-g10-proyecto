"""F4.4 — Intervalos de confianza y test pareado por usuario entre modelos -> reports/significance.md.

No corre ningún modelo: lee las métricas por usuario ya guardadas.
    H1 (split aleatorio)        data/processed/splits/seed_42/eval_k10_<modelo>.parquet
    split temporal, corte test  data/processed/runs/temporal/test/<modelo>/per_user.parquet (F3.1)
Las comparaciones que faltan (porque no se ha corrido ese modelo) se omiten y se listan al final.

    python -m src.report.significance
"""
import json

import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..eval.significance import N_BOOT, compare
from .baselines_temporal import runs_dir

SEED = 0
# (A, B): se reporta B − A. Nombre visible -> nombre de archivo o carpeta.
FILES = {"Random": "Random", "MostPopular": "MostPopular", "ItemKNN": "ItemKNN",
         "ItemKNN(k=50)": "ItemKNN_k50", "SASRec": "SASRec", "SQN": "SQN"}
PAIRS = {"H1 (split aleatorio)": [("Random", "MostPopular"), ("MostPopular", "ItemKNN"),
                                  ("ItemKNN", "ItemKNN(k=50)")],
         "Split temporal, corte test": [("Random", "MostPopular"), ("MostPopular", "ItemKNN"),
                                        ("ItemKNN", "ItemKNN(k=50)"), ("ItemKNN", "SASRec"),
                                        ("SASRec", "SQN")]}


def sources(cfg):
    h1 = processed_dir(cfg) / "splits" / "seed_42"
    test = runs_dir(cfg) / "test"
    return {"H1 (split aleatorio)": lambda m: h1 / f"eval_k10_{FILES[m]}.parquet",
            "Split temporal, corte test": lambda m: test / FILES[m] / "per_user.parquet"}


def collect(cfg=None, n_boot=N_BOOT, seed=SEED):
    """{fuente: {(A, B): tabla de compare}} y la lista de comparaciones omitidas."""
    cfg = cfg or load_config()
    out, skipped = {}, []
    for src, path in sources(cfg).items():
        out[src] = {}
        for a, b in PAIRS[src]:
            pa, pb = path(a), path(b)
            if not (pa.exists() and pb.exists()):
                missing = ", ".join(m for m, p in ((a, pa), (b, pb)) if not p.exists())
                skipped.append(f"{src}: {b} − {a} (falta {missing})")
                continue
            out[src][(a, b)] = compare(pd.read_parquet(pa), pd.read_parquet(pb), n_boot=n_boot, seed=seed)
    return out, skipped


def _fmt(metric, v, diff=False):
    sign = "+" if diff and v > 0 else ""
    if "ΔMedian" in metric:
        return f"{sign}{v:,.1f}" + (" pp" if diff else "%")
    if metric.startswith("ARP"):
        return f"{sign}{v:,.0f}"
    return f"{sign}{v:.4f}"


def _p(p):
    return "< 0,0001" if p < 1e-4 else f"{p:.4f}"


def _tbl(t, a, b):
    L = [f"| Métrica | {a} | {b} | {b} − {a} | IC 95 % | excluye 0 | p (Wilcoxon) |",
         "|---|---|---|---|---|---|---|"]
    for m, r in t.iterrows():
        L.append(f"| {m} | {_fmt(m, r.base_a)} | {_fmt(m, r.base_b)} | {_fmt(m, r.estimate, True)} | "
                 f"[{_fmt(m, r.lo, True)}, {_fmt(m, r.hi, True)}] | {'sí' if r.excludes_zero else 'no'} | "
                 f"{_p(r.p_value)} |")
    return "\n".join(L)


def run(cfg=None, n_boot=N_BOOT, seed=SEED):
    cfg = cfg or load_config()
    res, skipped = collect(cfg, n_boot, seed)
    L = []; w = L.append
    w("# Comparaciones pareadas entre modelos (F4.4)\n")
    w(f"_Generado por `src/report/significance.py` ({n_boot} remuestreos, semilla {seed}). "
      "Todas las cifras salen del código._\n")
    w("## Cómo leer las tablas\n")
    w("- Cada fila compara los dos modelos **sobre los mismos usuarios**. La columna B − A es la diferencia "
      "del estadístico con que se reporta la métrica: media para nDCG, Recall y ARP, mediana para %ΔMedian.")
    w("- **IC 95 %**: bootstrap pareado sobre usuarios. Si no contiene el 0, la diferencia no se explica por "
      "qué usuarios tocaron.")
    w("- **p (Wilcoxon)**: test de rangos con signo sobre las diferencias por usuario. Descarta los usuarios "
      "con diferencia 0. En %ΔMedian contrasta las diferencias por usuario, no la diferencia de medianas, "
      "así que puede discrepar del IC: para esa métrica manda el IC.")
    w("- Ninguno de los dos mide la variación entre **entrenamientos**: con una sola semilla por modelo, una "
      "diferencia significativa aquí puede no repetirse con otra semilla (F15).\n")
    for src, comps in res.items():
        if not comps:
            continue
        w(f"## {src}\n")
        for (a, b), t in comps.items():
            w(f"### {b} frente a {a}\n")
            w(f"{int(t.n.iloc[0]):,} usuarios en común.\n")
            w(_tbl(t, a, b) + "\n")
    if skipped:
        w("## Comparaciones omitidas\n")
        w("Faltan las métricas por usuario de alguno de los dos modelos:\n")
        w("\n".join(f"- {s}" for s in skipped) + "\n")
    out = ROOT / cfg["paths"]["reports"] / "significance.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {src: {f"{b} − {a}": t.to_dict(orient="index") for (a, b), t in comps.items()}
          for src, comps in res.items()}
    (runs_dir(cfg) / "significance.json").parent.mkdir(parents=True, exist_ok=True)
    (runs_dir(cfg) / "significance.json").write_text(json.dumps(js, indent=2, default=str))
    print(f"-> {out}")
    return res


if __name__ == "__main__":
    run()
