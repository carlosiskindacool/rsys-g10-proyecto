"""F5.3 — Búsqueda de hiperparámetros de SASRec sobre validation -> reports/sasrec_hparams.md.

Parte de una configuración base (config/data.yaml -> sequential) y varía UN hiperparámetro a la vez
(lr, d, batch, W), con una muestra pequeña de usuarios de entrenamiento (`sequential.search`). Batch y
lr se afectan entre sí, así que el batch se prueba dos veces: con el lr de la base y con el lr
escalado por raíz cuadrada del cociente de batches. Todo se valida en el corte `val` sobre la misma
muestra fija de usuarios (ADR-007); el corte `test` no se consulta.

Con la mejor configuración entrena el modelo final con la muestra completa (`sequential.n_users`) y lo
compara en `val` con MostPopular e ItemKNN sobre los mismos usuarios. Cada corrida deja su carpeta en
data/processed/runs/temporal/val/<modelo>/ (model.pt, config.json, history.json...); si la configuración
no cambió, se reutiliza, así que la búsqueda se puede interrumpir y retomar.

    python -m src.report.sasrec_hparams
"""
import json
import math

import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..data.temporal_split import temporal_split_dir
from ..eval.runner import aggregate
from ..models import ItemKNN, MostPopular
from ..models.sequential import SASRecRecommender, train_config
from ..models.sequential.train import identity, run_config, samples, validate
from .h1_results import _tbl

FACTORS = (("lr", "lr"), ("d", "d"), ("batch_size", "batch"), ("window", "W"))


def runs_dir(cfg):
    return processed_dir(cfg) / "runs" / "temporal" / "val"


def base_params(cfg):
    seq = cfg["sequential"]
    return {"lr": seq["train"]["lr"], "batch_size": seq["batch_size"], "window": seq["window"], **seq["model"]}


def specs(cfg):
    """[(factor, valor, parámetros)]: la base y un hiperparámetro cambiado a la vez."""
    base, grid = base_params(cfg), cfg["sequential"]["search"]
    out = [("base", "—", dict(base))]
    for key, label in FACTORS:
        for v in grid[key]:
            out.append((label, v, {**base, key: v}))
            if key == "batch_size":      # el lr óptimo crece con el batch: variante con lr escalado
                lr = base["lr"] * math.sqrt(v / base["batch_size"])
                out.append(("batch + lr√", f"{v} / {lr:.1e}", {**base, key: v, "lr": lr}))
    for _, _, p in out:
        if p["d"] % p["heads"]:
            raise ValueError(f"heads ({p['heads']}) debe dividir a d ({p['d']})")
    return out


def tag(p, n):
    return (f"SASRec_w{p['window']}_d{p['d']}_l{p['layers']}_h{p['heads']}_lr{p['lr']:.1e}"
            f"_b{p['batch_size']}_u{n}")


def make(cfg, d, p, tcfg, run_dir, verbose):
    return SASRecRecommender(window=p["window"], d=p["d"], heads=p["heads"], layers=p["layers"],
                             dropout=p["dropout"], device=cfg["sequential"]["train"]["device"],
                             train=tcfg, run_dir=run_dir, verbose=verbose)


def run_or_reuse(cfg, d, p, tcfg, run_dir, verbose=True):
    """Entrena la configuración o reutiliza la corrida guardada si es idéntica."""
    rec = make(cfg, d, p, tcfg, run_dir, verbose)
    want = identity(run_config(rec, d, tcfg))
    f = run_dir / "config.json"
    if f.exists() and (run_dir / "history.json").exists():
        saved = json.loads(f.read_text())
        if identity(saved) == want:
            if verbose:
                print(f"{run_dir.name}: reutilizada", flush=True)
            return saved, json.loads((run_dir / "history.json").read_text())
    if verbose:
        print(f"\n== {run_dir.name}", flush=True)
    rec.fit(d)
    return json.loads(f.read_text()), rec.history


def reference(cfg, d, users):
    """MostPopular e ItemKNN en val sobre `users` (la misma muestra que valida SASRec)."""
    sd = temporal_split_dir(cfg)
    out = {}
    for name, m in (("MostPopular", MostPopular()),
                    ("ItemKNN", ItemKNN(topk=100, shrink=100.0, cache=sd / "itemknn_k100_s100.npz", verbose=True))):
        m.fit(d)
        m.set_history(d.history_csr)
        out[name] = validate(m, d, users)[2]
    return out


def row(factor, value, p, conf, hist):
    b = conf.get("best") or {}
    return {"Factor": factor, "Valor": value, "lr": f"{p['lr']:.1e}", "d": p["d"], "batch": p["batch_size"],
            "W": p["window"], "Mejor época": "—" if b.get("epoch") is None else b["epoch"] + 1,
            "Épocas": len(hist["epochs"]), "nDCG@10": b.get("ndcg", float("nan")),
            "Recall@10": b.get("recall", float("nan")), "Tiempo (min)": hist.get("seconds", 0) / 60,
            "Estado": hist["status"]}


def run(cfg=None, verbose=True):
    cfg = cfg or load_config()
    seq, sc = cfg["sequential"], cfg["sequential"]["search"]
    d = load_temporal_dataset("val", cfg)
    assert d.cut == "val"          # el corte test no se toca en la búsqueda
    rows, results = [], []
    for factor, value, p in specs(cfg):
        tcfg = train_config(cfg, lr=p["lr"], batch_size=p["batch_size"], n_train_users=sc["n_users"],
                            max_epochs=sc["max_epochs"], patience=sc["patience"])
        conf, hist = run_or_reuse(cfg, d, p, tcfg, runs_dir(cfg) / tag(p, sc["n_users"]), verbose)
        rows.append(row(factor, value, p, conf, hist))
        results.append((p, conf))
    t = pd.DataFrame(rows)
    ok = t[t.Estado != "diverged"]
    best_i = int(ok["nDCG@10"].idxmax())
    best_p = results[best_i][0]

    # modelo final: la mejor configuración con la muestra completa de entrenamiento
    ft = train_config(cfg, lr=best_p["lr"], batch_size=best_p["batch_size"])
    f_conf, f_hist = run_or_reuse(cfg, d, best_p, ft, runs_dir(cfg) / "SASRec", verbose)
    val_u = samples(cfg, ft)[1]
    refs = reference(cfg, d, val_u)

    L = []; w = L.append
    base = t.iloc[0]
    w("# Búsqueda de hiperparámetros de SASRec (F5.3)\n")
    w("_Generado por `src/report/sasrec_hparams.py`. Todas las cifras salen del código y se miden en el corte "
      "`val` ([ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md)); el corte `test` no se consulta._\n")
    w("## Protocolo\n")
    w(f"- **Pérdida:** cross-entropy sobre los 56.512 ítems con lo ya escuchado oculto, en cada descubrimiento "
      "de train (ADR-001, ADR-002). **Optimizador:** Adam, lr fijo, sin weight decay.")
    w(f"- **Validación:** nDCG@10 y Recall@10 en `val` sobre {seq['val_users']:,} usuarios fijos (seed "
      f"{seq['seed'] + 1}), la misma muestra para todo modelo. Se queda el mejor nDCG@10 por época; para tras "
      "`patience` validaciones sin mejora.")
    w(f"- **Búsqueda:** muestra de {sc['n_users']:,} usuarios de entrenamiento, hasta {sc['max_epochs']} épocas "
      f"(patience {sc['patience']}); un hiperparámetro a la vez respecto de la base (lr {seq['train']['lr']:g}, "
      f"d {seq['model']['d']}, batch {seq['batch_size']}, W {seq['window']}, {seq['model']['layers']} capas, "
      f"{seq['model']['heads']} cabezas, dropout {seq['model']['dropout']}). `heads` divide a todos los `d`.")
    w("- **Batch y lr:** el batch se prueba con el lr de la base («batch») y con el lr escalado por "
      "√(batch/batch_base) («batch + lr√»).")
    w(f"- **Dispositivo:** `{f_conf.get('device', '?')}`. Las semillas fijan inicialización y orden; en aceleradores "
      "los resultados pueden variar levemente entre corridas.\n")
    w("## Resultados de la búsqueda (val)\n")
    show = t.copy()
    show["Δ nDCG vs base"] = show["nDCG@10"] / base["nDCG@10"] - 1
    for c, f in (("nDCG@10", "{:.4f}"), ("Recall@10", "{:.4f}"), ("Tiempo (min)", "{:.1f}"),
                 ("Δ nDCG vs base", "{:+.1%}")):
        show[c] = show[c].map(f.format)
    show = show.set_index("Factor")
    w(_tbl(show, fmt="{}") + "\n")
    w(f"Mejor configuración: **{tag(best_p, sc['n_users'])}** (nDCG@10 {t.loc[best_i, 'nDCG@10']:.4f}).\n")
    w("Limitación: es una búsqueda de un factor a la vez con una muestra pequeña y pocas épocas; no explora "
      "interacciones entre hiperparámetros (salvo batch × lr) y favorece configuraciones que aprenden rápido.\n")

    w("## Modelo final y referencia (val, mismos usuarios)\n")
    b = f_conf["best"] or {}
    fin = {"SASRec (final)": {"nDCG@10": b.get("ndcg", float("nan")), "Recall@10": b.get("recall", float("nan"))}}
    fm = pd.DataFrame({**fin, **{k: {"nDCG@10": v["nDCG@10"], "Recall@10": v["Recall@10"]} for k, v in refs.items()}}).T
    fm.index.name = "Modelo"
    w(f"SASRec final: muestra de {ft['n_train_users']:,} usuarios de entrenamiento, hasta {ft['max_epochs']} épocas, "
      f"mejor época {b.get('epoch', -1) + 1}, estado `{f_hist['status']}`, "
      f"{f_hist.get('seconds', 0) / 60:.0f} min. Checkpoint: `data/processed/runs/temporal/val/SASRec/model.pt`.\n")
    w(_tbl(fm[["nDCG@10", "Recall@10"]]) + "\n")
    beats = all(fm.loc["SASRec (final)", "nDCG@10"] > fm.loc[m, "nDCG@10"] for m in refs)
    if beats:
        w("SASRec supera a MostPopular e ItemKNN en nDCG@10.\n")
    else:
        w("> ⚠ **SASRec no supera a todos los baselines en nDCG@10.** Antes de seguir hay que revisar el "
          "entrenamiento (pérdida, ocultos, ventana, épocas).\n")
    w("### Curva de validación del modelo final\n")
    ep = pd.DataFrame(f_hist["epochs"])
    if len(ep):
        cur = pd.DataFrame({"nDCG@10": ep.ndcg, "Recall@10": ep.recall, "Minutos": ep.seconds / 60})
        cur.index = [f"época {i + 1}" for i in ep.epoch]
        cur.index.name = "Época"
        w(_tbl(cur, fmt="{:.4f}") + "\n")

    w("## Configuración elegida\n")
    w(f"lr **{best_p['lr']:.1e}**, d **{best_p['d']}**, batch **{best_p['batch_size']}**, "
      f"W **{best_p['window']}**, {best_p['layers']} capas, {best_p['heads']} cabezas, dropout {best_p['dropout']}.\n")
    if best_p["window"] != seq["window"]:
        w(f"> ⚠ La W elegida ({best_p['window']}) difiere de `sequential.window` ({seq['window']}) en "
          "`config/data.yaml`: actualizarla.\n")
    out = ROOT / cfg["paths"]["reports"] / "sasrec_hparams.md"
    out.write_text("\n".join(L))
    return out, t, f_conf, refs


if __name__ == "__main__":
    print(run()[0])
