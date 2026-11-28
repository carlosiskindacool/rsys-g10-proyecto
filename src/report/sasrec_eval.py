"""F5.4 — Evaluación de SASRec con los 115.779 usuarios, bajo el protocolo de ADR-007 -> reports/sasrec_eval.md.

Recarga el checkpoint de F5.3 (`runs/temporal/val/SASRec/model.pt`, pesos ajustados solo con train) y lo
evalúa en los dos cortes con la misma API que los baselines (`evaluate`, `save_run`):

    val   historial = train;         relevantes = descubrimientos de val   (sirve para elegir)
    test  historial = train + val;   relevantes = descubrimientos de test  (el resultado oficial)

Cada corte guarda listas Top-K, métricas por usuario y config en
    runs/temporal/test/SASRec/        (mismo layout que los baselines; lo lee `stratified.py`)
    runs/temporal/val/SASRec_eval/    (en val, `SASRec/` es la carpeta del checkpoint y no se toca)
y se reutiliza si el checkpoint, el split y los usuarios no cambiaron: **el corte test no se vuelve a
correr** salvo que cambie el checkpoint.

Los baselines (Random, MostPopular, ItemKNN) salen de `baselines_temporal.evaluate_all`, que también los
reutiliza. Pendiente fuera de este script: el análisis por tramo de historial de la brecha con ItemKNN.

    python -m src.report.sasrec_eval
"""
import hashlib
import json
import time

import pandas as pd

from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.persist import load_run, save_run
from ..eval.runner import aggregate, aggregate_by_group, evaluate
from ..models.sequential import SASRecRecommender
from ..models.sequential.train import CKPT, identity
from .baselines_temporal import K, evaluate_all, run_config, runs_dir
from .h1_results import _tbl
from .sasrec_curves import checkpoint_dir, run as make_curves

BASELINES = ("Random", "MostPopular", "ItemKNN")
CUTS = ("val", "test")


def eval_dir(cfg, cut):
    return runs_dir(cfg) / cut / ("SASRec" if cut == "test" else "SASRec_eval")


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def eval_config(rec, d, cfg):
    """Config de la evaluación: la de los baselines (F3.1) + de qué checkpoint y entrenamiento viene."""
    ck = checkpoint_dir(cfg)
    trained = json.loads((ck / "config.json").read_text())
    conf = run_config("SASRec", rec, d)
    conf.update(arch=trained["arch"], train=trained["train"], trained_on_cut="val",
                checkpoint=str((ck / CKPT).relative_to(ROOT)), checkpoint_md5=_md5(ck / CKPT))
    return conf


def evaluate_sasrec(cfg, cut, reuse=True, verbose=True):
    """Métricas por usuario de SASRec en el corte, sobre todos los usuarios elegibles."""
    d = load_temporal_dataset(cut, cfg)
    rec = SASRecRecommender.from_run(checkpoint_dir(cfg), device=cfg["sequential"]["train"]["device"])
    conf = eval_config(rec, d, cfg)
    out = eval_dir(cfg, cut)
    if reuse and (out / "config.json").exists() and (out / "per_user.parquet").exists():
        saved, per_user = load_run(out)
        keys = ("model", "cut", "split_fingerprint", "users", "checkpoint_md5", "arch", "train")
        if all(saved.get(k) == conf[k] for k in keys):
            if verbose:
                print(f"{cut}/SASRec: reutilizado", flush=True)
            return per_user, saved
    t0 = time.time()
    rec.fit(d)                               # carga los pesos; el store cubre los usuarios del corte
    rec.set_history(d.history_csr)           # lo escuchado antes del corte
    per_user, recs = evaluate(rec, d, k=K, batch=1000, verbose=verbose, suite="legacy")
    conf.update(seconds=time.time() - t0, device=rec.device)
    save_run(out, d.eval_user_idx, recs, per_user, conf)
    if verbose:
        print(f"{cut}/SASRec: {aggregate(per_user, K)}", flush=True)
    return per_user, conf


def run(cfg=None, reuse=True):
    cfg = cfg or load_config()
    base = evaluate_all(cfg, reuse=reuse)
    per_user, confs = {}, {}
    for cut in CUTS:
        per_user[cut] = {m: base[cut][m] for m in BASELINES}
        per_user[cut]["SASRec"], confs[cut] = evaluate_sasrec(cfg, cut, reuse)
    summary = {c: pd.DataFrame({m: aggregate(pu, K) for m, pu in models.items()}).T for c, models in per_user.items()}
    for s in summary.values():
        s.index.name = "Modelo"
    fig_loss, fig_val = make_curves(cfg)
    ck = json.loads((checkpoint_dir(cfg) / "config.json").read_text())
    cols = [f"nDCG@{K}", f"Recall@{K}", "Median %ΔMedian", f"ARP@{K}"]
    n = int(summary["test"]["usuarios"].iloc[0])
    figs = ROOT / "reports" / "figures"

    L = []; w = L.append
    w("# Evaluación de SASRec con todos los usuarios (F5.4)\n")
    w(f"_Generado por `src/report/sasrec_eval.py` (k={K}). Protocolo: "
      "[ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md). Todas las cifras salen del código._\n")
    w("## Protocolo\n")
    w("Los pesos de SASRec se ajustaron solo con train y en el corte `val` (F5.3, "
      "[`sasrec_hparams.md`](sasrec_hparams.md)); aquí solo se recargan. La entrada de cada usuario es todo lo que "
      "escuchó antes del corte (train en `val`, train + val en `test`); se rankea el catálogo completo menos lo ya "
      f"escuchado; relevantes = descubrimientos del tramo. **{n:,} usuarios**, los mismos que los baselines "
      "(`P(i)` y el historial de %ΔMedian, solo de train).\n")
    w(f"Checkpoint: `{confs['test']['checkpoint']}` (md5 `{confs['test']['checkpoint_md5'][:12]}…`), mejor "
      f"época {ck['best']['epoch'] + 1} de F5.3. En F5.3 se midió nDCG@10 {ck['best']['ndcg']:.4f} sobre 5.000 "
      f"usuarios de val; con todos los usuarios de val da {summary['val'].loc['SASRec', f'nDCG@{K}']:.4f}.\n")
    w("## Corte test (resultado oficial)\n")
    w("Se corre una sola vez, con la configuración ya cerrada en F5.3; no se usó para elegir nada.\n")
    w(_tbl(summary["test"][cols]) + "\n")
    w("## Corte val\n")
    w(_tbl(summary["val"][cols]) + "\n")
    w("## Por tercil de mainstreaminess (corte test)\n")
    bygroup = {m: aggregate_by_group(pu, K) for m, pu in per_user["test"].items()}
    for metric in ("Median %ΔMedian", f"nDCG@{K}"):
        g = pd.DataFrame({m: bygroup[m][metric] for m in bygroup}).T[["niche", "middle", "mainstream"]]
        g.index.name = "Modelo"
        w(f"**{metric}**\n")
        w(_tbl(g, fmt="{:+,.1f}%" if "%" in metric else "{:.4f}") + "\n")
    w("Los terciles están confundidos con el largo del historial; la lectura controlada está en "
      "[`stratified.md`](stratified.md) (F13.1); `python -m src.report.stratified` incluye a SASRec cuando existe su "
      "evaluación de test (necesita también las salidas de H1).\n")
    w("## Evolución del entrenamiento (F5.3)\n")
    w(f"![Pérdida de entrenamiento por paso]({fig_loss.relative_to(ROOT / 'reports').as_posix()})\n")
    w(f"![nDCG@10 de validación por época]({fig_val.relative_to(ROOT / 'reports').as_posix()})\n")
    ep = pd.DataFrame(json.loads((checkpoint_dir(cfg) / 'history.json').read_text())["epochs"])
    w(f"La pérdida baja en escalón al comienzo de cada época, un patrón típico de memorización de la muestra de "
      f"entrenamiento ({ck['train']['n_train_users']:,} usuarios); el nDCG@10 de validación sube solo de "
      f"{ep.ndcg.iloc[0]:.4f} a {ep.ndcg.max():.4f} entre la primera y la mejor época. Es una lectura de las curvas, "
      "no una prueba: no se probó con más usuarios de entrenamiento.\n")
    w("## Límites\n")
    w("- **La brecha con ItemKNN es grande** y todavía no se analizó por tramo de historial; los tests de F5.2–F5.3 "
      "verifican que no hay fuga temporal, pero conviene ese análisis antes de citarla en el informe.")
    w(f"- Evaluación en `{confs['test'].get('device', '?')}` en {confs['test'].get('seconds', 0):.0f} s (test) y "
      f"{confs['val'].get('seconds', 0):.0f} s (val), cuando se calculó; si se reutilizó, el tiempo es el de la corrida original.\n")
    out = ROOT / cfg["paths"]["reports"] / "sasrec_eval.md"
    out.write_text("\n".join(L))
    return out, summary


if __name__ == "__main__":
    path, s = run()
    print(path)
    for c, df in s.items():
        print(f"\n== {c}\n{df.to_string()}")
