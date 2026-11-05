"""Propuesta ADR-009 — acierto en ítems de nicho y nDCG con pesos por propensión -> reports/niche_eval.md.

No corre ningún modelo: lee las listas Top-K persistidas (`topk.parquet`) de las corridas evaluadas sobre todos
los usuarios del corte (como `src.report.exposure`) y calcula las dos opciones de `src/eval/niche.py`. Sirve
para que el equipo decida qué enfoque usar antes de F8. No elige nada en test: ningún hiperparámetro ni modelo
depende de estas cifras.

    python -m src.report.niche_eval
"""
import json

import numpy as np
import pandas as pd

from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.niche import group_hits, hit_matrix, ips_weights, relevance_csr, weighted_ndcg
from ..eval.persist import load_topk
from .baselines_temporal import K, runs_dir

ORDER = ["Random", "MostPopular", "ItemKNN", "ItemKNN(k=50)", "SASRec", "SQN"]
NAMES = {"SASRec_eval": "SASRec", "SQN_eval": "SQN", "ItemKNN_k50": "ItemKNN(k=50)"}
GROUP_ES = {"head": "head", "middle": "middle", "tail": "tail"}


def _runs(base, eval_users):
    """{nombre: (users, recs)} de las corridas con todos los usuarios evaluables del corte."""
    out = {}
    for r in sorted(p.parent for p in base.glob("*/topk.parquet")):
        users, recs = load_topk(r)
        if np.array_equal(np.sort(users), eval_users):
            out[NAMES.get(r.name, r.name)] = (users, recs)
    return dict(sorted(out.items(), key=lambda kv: ORDER.index(kv[0]) if kv[0] in ORDER else 99))


def collect(cfg=None):
    cfg = cfg or load_config()
    nc = cfg["evaluation"]["niche"]
    groups, betas, floor = list(nc["groups"]), [float(b) for b in nc["ips_betas"]], float(nc["ips_pop_floor"])
    res = {}
    for cut in ("test", "val"):
        d = load_temporal_dataset(cut, cfg)
        items = d.items.sort_values("item_idx")
        pop = items.popularity.fillna(0).to_numpy(dtype=np.float64)
        grp = items.item_group.fillna("unseen").to_numpy()
        eval_users = np.sort(np.asarray(d.eval_user_idx))
        runs = _runs(runs_dir(cfg) / cut, eval_users)
        if not runs:
            continue
        te = d.test[d.test.user_idx.isin(eval_users)]
        rel = relevance_csr(te.user_idx.values, te.item_idx.values, len(d.users), len(items))
        rel_items = rel[eval_users].indices
        comp = pd.DataFrame({
            "catálogo": pd.Series(grp).value_counts(normalize=True),
            "descubrimientos": pd.Series(grp[rel_items]).value_counts(normalize=True),
            "popularidad mediana": pd.Series(pop).groupby(grp).median(),
        }).reindex(groups)
        weights = {b: ips_weights(pop, b, floor) for b in betas}
        rows1, rows2 = {}, {}
        for name, (users, recs) in runs.items():
            recs = recs[:, :K]
            hits = hit_matrix(recs, users, rel)
            rows1[name] = group_hits(recs, users, rel, grp, groups, hits=hits)
            rows2[name] = {b: float(np.nanmean(weighted_ndcg(recs, users, rel, weights[b], hits=hits)))
                           for b in betas}
        res[cut] = {"composition": comp, "groups": rows1, "ips": rows2, "users": int(len(eval_users)),
                    "n_relevant": int(len(rel_items))}
    return res, groups, betas, floor


def _pct(x):
    return f"{x:.1%}" if np.isfinite(x) else "—"


def run(cfg=None):
    cfg = cfg or load_config()
    res, groups, betas, floor = collect(cfg)
    if not res:
        raise SystemExit(f"No hay listas persistidas en {runs_dir(cfg)}: corre antes baselines_temporal, "
                         "sasrec_eval y sqn_eval.")
    L = []; w = L.append
    w("# Acierto en ítems de nicho: dos opciones de evaluación (propuesta ADR-009)\n")
    w(f"_Generado por `src/report/niche_eval.py` (k={K}) desde las listas Top-K persistidas. Todas las cifras "
      "salen del código. Es material para decidir el enfoque de evaluación antes de F8; no es parte del "
      "protocolo oficial (ADR-007) ni elige ningún modelo._\n")
    w("La pregunta: el nDCG se mide contra escuchas que ya venían sesgadas hacia lo popular. Si un modelo "
      "anti-sesgo baja el nDCG, ¿es porque recomienda peor, o porque recomienda ítems de nicho que el test no "
      "premia? Contexto y referencias en [ADR-009](../docs/decisions/ADR-009-evaluacion-nicho.md) y "
      "[`docs/literature/evaluacion_sesgo_popularidad.md`](../docs/literature/evaluacion_sesgo_popularidad.md).\n")
    for cut in ("test", "val"):
        if cut not in res:
            continue
        r = res[cut]
        comp = r["composition"]
        w(f"## Corte {cut}\n")
        w(f"{r['users']:,} usuarios y {r['n_relevant']:,} descubrimientos relevantes. Grupos de ítem y "
          "popularidad calculados solo con train.\n")
        w("### Composición: catálogo frente a lo que los usuarios descubren\n")
        w("| Grupo | % del catálogo | % de los descubrimientos del corte | popularidad mediana en train |")
        w("|---|---|---|---|")
        for g in groups:
            c = comp.loc[g]
            w(f"| {g} | {_pct(c['catálogo'])} | {_pct(c['descubrimientos'])} | {c['popularidad mediana']:,.0f} |")
        w("")
        w("### Opción 1: acierto por grupo de popularidad\n")
        w("`% del top-10`: qué parte de las listas cae en cada grupo. `acierta`: fracción de los descubrimientos "
          "del grupo que el modelo puso en el top-10, sumando todos los usuarios (hit rate micro).\n")
        head = " | ".join(f"% del top-10 {g}" for g in groups) + " | " + " | ".join(f"acierta {g}" for g in groups)
        w(f"| Modelo | {head} |")
        w("|---|" + "---|" * (2 * len(groups)))
        for m, gh in r["groups"].items():
            w(f"| {m} | " + " | ".join(_pct(gh[g]["share_topk"]) for g in groups) + " | "
              + " | ".join(f"{gh[g]['hit_rate']:.2%}" for g in groups) + " |")
        w("")
        w("### Opción 2: nDCG@10 con pesos por propensión (IPS)\n")
        w(f"Cada acierto pesa max(P(i), {floor:g})^(−β), con P(i) la popularidad en train. β = 0 es el nDCG@10 del "
          "protocolo.\n")
        hp, tp = comp.loc["head", "popularidad mediana"], comp.loc["tail", "popularidad mediana"]
        ratios = ", ".join(f"β = {b:g}: {(hp / tp) ** b:.1f}×" for b in betas if b > 0)
        w(f"Peso de un acierto tail típico frente a uno head típico (popularidad mediana {tp:,.0f} frente a "
          f"{hp:,.0f}): {ratios}.\n")
        w("| Modelo | " + " | ".join(f"β = {b:g}" for b in betas) + " |")
        w("|---|" + "---|" * len(betas))
        for m, v in r["ips"].items():
            w(f"| {m} | " + " | ".join(f"{v[b]:.4f}" for b in betas) + " |")
        w("")
    w("## Cómo leerlo\n")
    w("- **Opción 1** responde directo si el modelo acierta los descubrimientos de nicho que el usuario de verdad "
      "hizo. Si un modelo anti-sesgo sube su `% del top-10 tail` y también su `acierta tail`, esa cola larga no "
      "es al azar. No ve los ítems de nicho que le habrían gustado al usuario y nunca encontró.")
    w("- **Opción 2** resume en una cifra cómo puntuaría el modelo si el usuario se hubiera topado con todos los "
      "ítems por igual. Depende de β, que hay que fijar antes de ver F8, y los ítems muy raros agregan varianza.")
    w("- **Anclas**: MostPopular no acierta nada en tail; Random reparte las listas como el catálogo y casi no "
      "acierta. Bajar el sesgo solo cuenta como bueno si el acierto en tail sube, no solo la exposición (APLT).")
    w("- Una corrida por modelo, sin intervalos de confianza: con el enfoque decidido, la comparación final "
      "lleva bootstrap por usuario y varias semillas (F4.4).")
    out = ROOT / cfg["paths"]["reports"] / "niche_eval.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    js = {c: {"groups": v["groups"], "ips": {m: {str(b): x for b, x in d.items()} for m, d in v["ips"].items()},
              "composition": v["composition"].to_dict(orient="index")} for c, v in res.items()}
    (runs_dir(cfg) / "niche_eval.json").write_text(json.dumps(js, indent=2, default=float))
    print(f"-> {out}")
    return res


if __name__ == "__main__":
    run()
