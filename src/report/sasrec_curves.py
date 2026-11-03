"""F5.4 — Evolución del entrenamiento de SASRec desde history.json -> reports/figures/fig10, fig11.

    fig10_sasrec_loss.png      pérdida de entrenamiento por paso (promedio de cada `log_every` pasos)
    fig11_sasrec_val_ndcg.png  nDCG@10 en val por época (el punto marcado es el checkpoint guardado)

Lee `data/processed/runs/temporal/val/SASRec/{history.json,config.json}`; no reentrena nada.

    python -m src.report.sasrec_curves
"""
import json

import numpy as np

from ..data.config import load_config
from ..models.sequential import SequenceStore, TrainLoader, pick_users
from ..viz import NEUTRAL, SERIES, TEXT, TEXT2, finish, new_fig
from .baselines_temporal import runs_dir


def checkpoint_dir(cfg):
    return runs_dir(cfg) / "val" / "SASRec"


def steps_per_epoch(cfg, conf):
    """Pasos de una época: reconstruye el loader con la misma muestra de usuarios de la corrida."""
    t = conf["train"]
    users = pick_users(cfg, t["n_train_users"], cfg["sequential"]["seed"])
    loader = TrainLoader(SequenceStore.load(cfg, users=users), conf["arch"]["window"], t["batch_size"],
                         limit=t["limit"])
    return len(loader)


def subtitle(conf):
    a, t = conf["arch"], conf["train"]
    return (f"SASRec W={a['window']} d={a['d']} capas={a['layers']} · lr {t['lr']:g} · batch {t['batch_size']} · "
            f"{t['n_train_users']:,} usuarios de train")


def fig_loss(hist, spe, conf, name="fig10_sasrec_loss"):
    x = np.array([(r["epoch"] * spe + r["step"]) for r in hist["log"]])
    y = np.array([r["loss"] for r in hist["log"]])
    fig, ax = new_fig(7.6, 4.2)
    for e in range(1, max(r["epoch"] for r in hist["log"]) + 1):
        ax.axvline(e * spe, color=NEUTRAL, lw=0.6, ls=":", zorder=1)
    ax.plot(x, y, color=SERIES[0], lw=1.8, zorder=4)
    ax.annotate(f"{y[0]:.2f}", xy=(x[0], y[0]), xytext=(6, 4), textcoords="offset points", color=TEXT, fontsize=8.5)
    ax.annotate(f"{y[-1]:.2f}", xy=(x[-1], y[-1]), xytext=(-4, 8), textcoords="offset points", ha="right",
                color=TEXT, fontsize=8.5)
    ax.set_xlabel(f"paso de entrenamiento  (líneas punteadas = fin de época; {spe:,} pasos por época; "
                  f"cada punto promedia {conf['train']['log_every']} pasos)",
                  color=TEXT2, fontsize=9)
    ax.set_ylabel("cross-entropy de entrenamiento", color=TEXT2, fontsize=9)
    return finish(fig, name, "Pérdida de entrenamiento por paso", subtitle(conf))


def fig_val(hist, conf, name="fig11_sasrec_val_ndcg"):
    ep = hist["epochs"]
    x = np.array([e["epoch"] + 1 for e in ep])
    y = np.array([e["ndcg"] for e in ep])
    best = hist["best_epoch"] + 1
    fig, ax = new_fig(7.6, 4.2)
    ax.plot(x, y, color=SERIES[0], lw=1.8, marker="o", ms=5, zorder=4)
    yb = y[x == best][0]
    ax.plot([best], [yb], marker="o", ms=10, color=SERIES[1], mec="#fcfcfb", mew=1.6, zorder=6)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))
    ax.annotate(f"mejor: época {best}, nDCG@10 {yb:.4f}", xy=(best, yb), xytext=(-10, 14),
                textcoords="offset points", ha="right", color=TEXT, fontsize=9, zorder=7)
    ax.set_xticks(x)
    ax.set_xlabel("época", color=TEXT2, fontsize=9)
    ax.set_ylabel("nDCG@10 en val (5.000 usuarios fijos)", color=TEXT2, fontsize=9)
    return finish(fig, name, "nDCG@10 de validación por época", subtitle(conf))


def run(cfg=None):
    cfg = cfg or load_config()
    d = checkpoint_dir(cfg)
    hist = json.loads((d / "history.json").read_text())
    conf = json.loads((d / "config.json").read_text())
    return fig_loss(hist, steps_per_epoch(cfg, conf), conf), fig_val(hist, conf)


if __name__ == "__main__":
    for p in run():
        print(p)
