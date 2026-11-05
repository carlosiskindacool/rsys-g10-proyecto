"""F4.1 y F4.2 — APLT@K, Coverage@K y Gini@K de todas las listas Top-K ya persistidas -> reports/exposure.md.

No corre ningún modelo: lee `topk.parquet` de cada corrida en data/processed/runs/temporal/<corte>/<modelo>/
(F3.1) y calcula la exposición con los grupos de ítem del train temporal (F1.6). Así cualquier modelo que
use `save_run` (baselines, SASRec, SQN) entra solo a la tabla.

Solo entran las corridas evaluadas sobre TODOS los usuarios evaluables del corte. En `val/` también viven
las corridas de entrenamiento y de búsqueda de hiperparámetros (SASRec, SQN), que usan una muestra fija de
usuarios: Coverage y Gini dependen de cuántas listas hay, así que mezclarlas no sería comparable.

    python -m src.report.exposure
"""
import json

import numpy as np
import pandas as pd

from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.exposure import exposure_summary, long_tail_mask, LONG_TAIL_GROUPS
from ..eval.persist import load_topk
from .baselines_temporal import CUTS, K, runs_dir

NAMES = {"SASRec_eval": "SASRec", "ItemKNN_k50": "ItemKNN(k=50)"}


def collect(cfg=None):
    """{corte: DataFrame con una fila por corrida persistida}."""
    cfg = cfg or load_config()
    out = {}
    for cut in CUTS:
        base = runs_dir(cfg) / cut
        runs = sorted(p.parent for p in base.glob("*/topk.parquet"))
        if not runs:
            continue
        d = load_temporal_dataset(cut, cfg)
        items = d.items.sort_values("item_idx")
        is_lt = long_tail_mask(items.item_group)
        eval_users = np.sort(np.asarray(d.eval_user_idx))
        rows, skipped = {}, []
        for r in runs:
            users, recs = load_topk(r)
            if not np.array_equal(np.sort(users), eval_users):     # muestra de entrenamiento o búsqueda
                skipped.append(r.name)
                continue
            row = exposure_summary(recs, len(items), is_lt)
            row["usuarios"] = int(len(users))
            rows[NAMES.get(r.name, r.name)] = row
        if not rows:
            continue
        df = pd.DataFrame(rows).T
        df.index.name = "Modelo"
        out[cut] = df
        out[f"{cut}_catalog"] = {"n_items": int(len(items)),
                                 "long_tail_items": int(is_lt.sum()), "skipped": skipped,
                                 "by_group": {k: int(v) for k, v in items.item_group.value_counts().items()}}
    return out


def _tbl(df):
    k = next(c for c in df.columns if c.startswith("APLT@")).split("@")[1]   # el k con que se guardaron
    head = f"| Modelo | APLT@{k} | Coverage@{k} | Gini@{k} | ítems recomendados | usuarios |"
    sep = "|---|---|---|---|---|---|"
    rows = [f"| {m} | {r[f'APLT@{k}']:.3f} | {r[f'Coverage@{k}']:.2%} | {r[f'Gini@{k}']:.3f} | "
            f"{int(r['ítems recomendados']):,} | {int(r['usuarios']):,} |" for m, r in df.iterrows()]
    return "\n".join([head, sep] + rows)


def run(cfg=None):
    cfg = cfg or load_config()
    res = collect(cfg)
    if not any(c in res for c in CUTS):
        raise SystemExit(f"No hay listas persistidas en {runs_dir(cfg)}. Corre antes "
                         "`python -m src.report.baselines_temporal` (y sasrec_eval / SQN).")
    L = []; w = L.append
    w("# Exposición del catálogo: APLT, Coverage y Gini (F4.1, F4.2)\n")
    w(f"_Generado por `src/report/exposure.py` (k={K}) desde las listas Top-K persistidas (F3.1). "
      "Todas las cifras salen del código._\n")
    w("## Qué mide cada columna\n")
    w(f"- **APLT@{K}**: fracción promedio del Top-{K} que es cola larga (grupos "
      f"{', '.join(f'`{g}`' for g in LONG_TAIL_GROUPS)}, calculados solo con train). Más alto = más cola.")
    w(f"- **Coverage@{K}**: fracción del catálogo completo que aparece en al menos una lista. Más alto = "
      "el modelo abre más el catálogo.")
    w(f"- **Gini@{K}**: concentración de la exposición entre todos los ítems del catálogo. 0 = todos se "
      "recomiendan lo mismo, cerca de 1 = unos pocos acaparan las listas.\n")
    w("Coverage y Gini dependen de cuántas listas hay: solo se comparan entre modelos evaluados sobre los "
      "mismos usuarios (misma columna `usuarios`).\n")
    for cut in ("test", "val"):
        if cut not in res:
            continue
        cat = res[f"{cut}_catalog"]
        w(f"## Corte {cut}\n")
        w(f"Catálogo: {cat['n_items']:,} ítems, de los cuales {cat['long_tail_items']:,} son cola larga "
          f"({cat['long_tail_items'] / cat['n_items']:.1%}).\n")
        w(_tbl(res[cut]) + "\n")
        if cat["skipped"]:
            w(f"Se omitieron {len(cat['skipped'])} corridas que no evalúan a todos los usuarios del corte "
              "(entrenamiento o búsqueda de hiperparámetros).\n")
    out = ROOT / cfg["paths"]["reports"] / "exposure.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    (runs_dir(cfg) / "exposure.json").write_text(json.dumps(
        {c: res[c].to_dict(orient="index") for c in CUTS if c in res}, indent=2, default=float))
    print(f"-> {out}")
    return res


if __name__ == "__main__":
    run()
