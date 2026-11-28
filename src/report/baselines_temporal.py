"""F3.3 — Baselines clásicos bajo el split temporal y el protocolo de ADR-007 -> reports/baselines_temporal.md.

Random, MostPopular e ItemKNN (k=100 y k=50) se ajustan solo con train y se evalúan en los cortes `val` y
`test`. Las listas Top-K, las métricas por usuario y la configuración quedan en
data/processed/runs/temporal/<corte>/<modelo>/ (F3.1); si la configuración no cambió, se reutilizan.

    python -m src.report.baselines_temporal
"""
import json

import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..data.temporal_split import temporal_split_dir
from ..eval.persist import load_run, save_run
from ..eval.runner import aggregate, aggregate_by_group, evaluate
from ..models import ItemKNN, MostPopular, RandomRecommender
from .h1_results import ORDER, _tbl, fig_accuracy_vs_bias, fig_delta_por_grupo

K = 10
SEED = 42
CUTS = ("val", "test")


def runs_dir(cfg):
    return processed_dir(cfg) / "runs" / "temporal"


def build_models(cfg):
    sd = temporal_split_dir(cfg)
    return {"Random": RandomRecommender(seed=SEED),
            "MostPopular": MostPopular(),
            "ItemKNN": ItemKNN(topk=100, shrink=100.0, cache=sd / "itemknn_k100_s100.npz"),
            "ItemKNN(k=50)": ItemKNN(topk=50, shrink=100.0, cache=sd / "itemknn_k50_s100.npz")}


def run_config(name, model, d):
    return {"model": name, "label": getattr(model, "label", name), "k": K, "seed": SEED, "cut": d.cut,
            "history": "train" if d.cut == "val" else "train+val", "exclude_seen": True,
            "params_fit_on": "train", "split_fingerprint": d.split_fingerprint, "protocol": "ADR-007",
            "users": int(len(d.eval_user_idx))}


def evaluate_all(cfg=None, reuse=True, verbose=True):
    """{corte: {modelo: métricas por usuario}}. Corre o reutiliza cada evaluación."""
    cfg = cfg or load_config()
    out = {}
    for cut in CUTS:
        d = load_temporal_dataset(cut, cfg)
        out[cut] = {}
        for name, m in build_models(cfg).items():
            conf = run_config(name, m, d)
            rdir = runs_dir(cfg) / cut / name.replace("(", "_").replace(")", "").replace("=", "")
            if reuse and (rdir / "config.json").exists() and load_run(rdir)[0] == conf:
                out[cut][name] = load_run(rdir)[1]
                if verbose:
                    print(f"{cut}/{name}: reutilizado", flush=True)
                continue
            m.fit(d)
            m.set_history(d.history_csr)
            pu, recs = evaluate(m, d, k=K, batch=1000, verbose=verbose, suite="legacy")
            save_run(rdir, d.eval_user_idx, recs, pu, conf)
            out[cut][name] = pu
            if verbose:
                print(f"{cut}/{name}: {aggregate(pu, K)}", flush=True)
    return out


def run(cfg=None, reuse=True):
    cfg = cfg or load_config()
    per_user = evaluate_all(cfg, reuse=reuse)
    summary, bygroup = {}, {}
    for cut, models in per_user.items():
        summary[cut] = pd.DataFrame({m: aggregate(pu, K) for m, pu in models.items()}).T
        summary[cut].index.name = "Modelo"
        bygroup[cut] = {m: aggregate_by_group(pu, K) for m, pu in models.items()}
    (runs_dir(cfg) / "summary.json").write_text(json.dumps(
        {c: {m: {k: float(v) for k, v in r.items()} for m, r in s.iterrows()} for c, s in summary.items()},
        indent=2))

    h1 = json.loads((processed_dir(cfg) / "splits" / f"seed_{SEED}" / "h1_summary.json").read_text())
    cols = [f"nDCG@{K}", f"Recall@{K}", "Median %ΔMedian", f"ARP@{K}"]
    t = summary["test"]
    f8 = fig_accuracy_vs_bias(t, K, name="fig8_accuracy_vs_bias_temporal")
    f9 = fig_delta_por_grupo({m: bygroup["test"][m] for m in ORDER}, name="fig9_delta_por_grupo_temporal")

    L = []; w = L.append
    w("# Baselines bajo el split temporal (F3.3)\n")
    w(f"_Generado por `src/report/baselines_temporal.py` (k={K}, seed={SEED}). Protocolo: "
      "[ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md). Split: "
      "[ADR-006](../docs/decisions/ADR-006-split-temporal.md). Todas las cifras salen del código._\n")
    w("## Protocolo en una línea\n")
    w("Parámetros, popularidad y perfiles solo con train; la entrada de cada usuario es todo lo que escuchó "
      "antes del corte (train en `val`, train + val en `test`); se rankea el catálogo completo menos lo ya "
      f"escuchado; relevantes = descubrimientos del tramo. {int(t['usuarios'].iloc[0]):,} usuarios.\n")
    w("## Corte test (resultado)\n")
    w(_tbl(t[cols]) + "\n")
    w(f"![Calidad frente a sesgo, split temporal]({f8.relative_to(ROOT / 'reports').as_posix()})\n")
    w("## Corte val (el que se usa para elegir hiperparámetros)\n")
    w(_tbl(summary["val"][cols]) + "\n")
    w("## Comparación con H1\n")
    w("H1 usaba un split aleatorio 80/20 por usuario: test eran ítems del propio período del usuario, no "
      "descubrimientos futuros. Las cifras no son comparables una a una; lo que se compara es el orden y la "
      "forma del compromiso calidad-sesgo.\n")
    comp = pd.DataFrame({
        "nDCG@10 H1": {m: h1[m][f"nDCG@{K}"] for m in t.index if m in h1},
        "nDCG@10 temporal": t[f"nDCG@{K}"],
        "%ΔMedian H1": {m: h1[m]["Median %ΔMedian"] for m in t.index if m in h1},
        "%ΔMedian temporal": t["Median %ΔMedian"],
    })
    comp.index.name = "Modelo"
    w(_tbl(comp) + "\n")
    w("## Por tercil de mainstreaminess (corte test)\n")
    for metric in ("Median %ΔMedian", f"nDCG@{K}"):
        g = pd.DataFrame({m: bygroup["test"][m][metric] for m in t.index}).T
        g = g[["niche", "middle", "mainstream"]]
        g.index.name = "Modelo"
        w(f"**{metric}**\n")
        w(_tbl(g, fmt="{:+,.1f}%" if "%" in metric else "{:.4f}") + "\n")
    w(f"![%ΔMedian por grupo, split temporal]({f9.relative_to(ROOT / 'reports').as_posix()})\n")
    w("Los grupos por tercil están confundidos con el largo del historial; la lectura controlada está en "
      "[`stratified.md`](stratified.md) (F13.1).\n")
    out = ROOT / cfg["paths"]["reports"] / "baselines_temporal.md"
    out.write_text("\n".join(L))
    return out, summary


if __name__ == "__main__":
    path, s = run()
    print(path)
    for c, df in s.items():
        print(f"\n== {c}\n{df.to_string()}")
