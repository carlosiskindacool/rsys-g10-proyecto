"""F5.3 — Entrenamiento next-item de SASRec (reutilizable por SQN en F6.3).

Pérdida (ADR-001, ADR-002): cross-entropy sobre los 56.512 ítems en cada punto de decisión (primera
escucha), con lo ya escuchado oculto del softmax. El objetivo nunca está oculto, así que la pérdida es
siempre finita en un modelo sano.

El bucle vive aquí y `SASRecRecommender.fit` lo invoca. Para SQN basta pasar otro `step_loss`
(p. ej. L_s + L_Q) con la misma firma `step_loss(model, batch) -> tensor`.

Decisiones (config/data.yaml -> sequential.train):
    optimizador     Adam, sin weight decay ni scheduler; lr fijo
    épocas          máximo `max_epochs`; una época = todos los puntos de decisión de train de la muestra
    validación      cada `eval_every` épocas, nDCG@10 en el corte `val` sobre una muestra FIJA de usuarios
    parada          `patience` validaciones seguidas sin mejora de nDCG@10; se restaura el mejor modelo
    divergencia     si la pérdida deja de ser finita, la corrida se detiene con status "diverged"

Guardado (compatible con F3.1/F5.4), en `run_dir` = data/processed/runs/temporal/val/<modelo>/:
    model.pt         pesos del mejor modelo (state_dict: lo carga `SASRecRecommender(checkpoint=...)`)
    config.json      configuración de F3.1 (modelo, k, corte, huella del split...) + arquitectura,
                     entrenamiento, usuarios y mejor época: basta para reconstruir el modelo
    history.json     pérdida cada `log_every` pasos y métricas de val por época
    topk.parquet, per_user.parquet   listas y métricas del mejor modelo en la muestra de val (`save_run`)
"""
import copy
import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from ...eval.persist import save_run
from ...eval.runner import aggregate, evaluate
from .data import SequenceStore, TrainLoader, pick_users

K = 10
CKPT = "model.pt"


def next_item_loss(logits, target):
    """Cross-entropy (softmax) de los logits (B, n_items) contra el ítem descubierto (B,)."""
    return F.cross_entropy(logits, target)


def next_item_step_loss(model, batch):
    return next_item_loss(model(batch["seq"], batch["exclude"]), batch["target"])


def resolve_device(device):
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train_config(cfg, **overrides):
    """Parámetros de una corrida: `sequential.train` + tamaños de muestra, con `overrides` encima."""
    seq, t = cfg["sequential"], cfg["sequential"]["train"]
    out = {"optimizer": t["optimizer"], "lr": t["lr"], "batch_size": seq["batch_size"],
           "max_epochs": t["max_epochs"], "patience": t["patience"], "eval_every": t["eval_every"],
           "log_every": t["log_every"], "seed": seq["seed"], "n_train_users": seq["n_users"],
           "n_val_users": seq["val_users"], "limit": None}
    # Opt-in selection window for phase-based methods and their matched SQN control.
    # Omit the key by default to preserve historical run identities.
    unknown = set(overrides) - set(out) - {"selection_start_update"}
    if unknown:
        raise KeyError(f"parámetros de entrenamiento desconocidos: {sorted(unknown)}")
    out.update(overrides)
    start = out.get("selection_start_update", 0)
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise ValueError("selection_start_update must be an integer >= 0")
    if out["optimizer"] != "adam":
        raise ValueError("solo se implementó Adam")
    return out


def samples(cfg, tcfg):
    """(usuarios de train, usuarios de val). Las muestras no dependen de la semilla de la corrida."""
    s = cfg["sequential"]["seed"]
    return pick_users(cfg, tcfg["n_train_users"], s), pick_users(cfg, tcfg["n_val_users"], s + 1)


def _md5(a):
    return hashlib.md5(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()


def run_config(rec, data, tcfg):
    """config.json: la de F3.1 de los baselines + lo necesario para reconstruir y comparar la corrida."""
    train_u, val_u = samples(data.cfg, tcfg)
    return {"model": rec.name, "label": rec.label, "k": K, "seed": tcfg["seed"], "cut": data.cut,
            "history": "train" if data.cut == "val" else "train+val", "exclude_seen": True,
            "params_fit_on": "train", "split_fingerprint": data.split_fingerprint, "protocol": "ADR-007",
            "users": int(len(val_u)), "users_md5": _md5(val_u),
            "arch": {"n_items": int(len(data.items)), "window": rec.window, **rec.arch},
            "train": {**tcfg, "train_users_md5": _md5(train_u),
                      "loss": getattr(rec, "loss_name", "next_item_cross_entropy"),
                      **getattr(rec, "train_extra", {})},
            "checkpoint": CKPT}


def identity(config):
    """Lo que distingue una corrida de otra: sirve para reutilizar resultados ya calculados."""
    return {k: config[k] for k in ("model", "cut", "split_fingerprint", "users_md5", "arch", "train")}


def validate(rec, data, users):
    """(métricas por usuario, listas, resumen) en el corte de `data` sobre `users`."""
    d = copy.copy(data)
    d.eval_user_idx = users
    per_user, recs = evaluate(rec, d, k=K, batch=1000)
    return per_user, recs, aggregate(per_user, K)


def train_loop(rec, data, tcfg, step_loss=None, run_dir=None, verbose=True, loader_cls=TrainLoader, monitor=None):
    """Entrena `rec.model` con los puntos de decisión de train y devuelve el historial.

    Requiere `rec.store` con los usuarios de validación y el corte `val` (ADR-007: el test no se mira).
    `loader_cls(store, window, batch_size, seed=, limit=, device=)` arma los batches; SQN pasa uno que
    agrega las claves de la transición (F6.2/F6.3). Por defecto, `TrainLoader`.
    `monitor` (opcional, F6.4: `src/models/sqn/monitor.py`) recibe `before_backward` y `after_backward` en cada
    paso y su `result()` se guarda en `history.json -> monitor`. Sin monitor el bucle es idéntico al de F5.3.
    """
    if data.cut != "val":
        raise ValueError("el entrenamiento se valida y se elige en el corte 'val' (ADR-007)")
    step_loss = step_loss or next_item_step_loss
    cfg, model = data.cfg, rec.model
    train_u, val_u = samples(cfg, tcfg)
    config = run_config(rec, data, tcfg)
    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])
    loader = loader_cls(SequenceStore.load(cfg, users=train_u), rec.window, tcfg["batch_size"],
                        seed=tcfg["seed"], limit=tcfg["limit"], device=rec.device)
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"])
    hist = {"status": "ok", "log": [], "epochs": [], "best_epoch": None}
    best, best_state, bad, t0 = -1.0, None, 0, time.time()
    updates, best_training_state = 0, None
    selection_start = tcfg.get("selection_start_update", 0)
    state_fn = getattr(step_loss, "training_state", None)
    after_step = getattr(step_loss, "after_optimizer_step", None)
    if verbose:
        print(f"  {rec.label}: {len(loader.rows):,} puntos, {len(loader):,} pasos/época, "
              f"{len(val_u):,} usuarios de val, dispositivo {rec.device}", flush=True)
    for epoch in range(tcfg["max_epochs"]):
        loader.set_epoch(epoch)
        model.train()
        run, n = 0.0, 0
        for step, batch in enumerate(loader, 1):
            opt.zero_grad(set_to_none=True)
            loss = step_loss(model, batch)
            if not math.isfinite(loss.item()):
                hist["status"] = "diverged"
                hist["diverged_at"] = {"epoch": epoch, "step": step}
                break
            if monitor is not None:
                monitor.before_backward(model, step_loss, epoch, step)
            loss.backward()
            if monitor is not None:
                monitor.after_backward(model, step_loss, epoch, step)
            opt.step()
            updates += 1
            if after_step is not None:
                after_step(model, run_dir)
            run, n = run + loss.item(), n + 1
            if step % tcfg["log_every"] == 0:
                hist["log"].append({"epoch": epoch, "step": step, "loss": run / n})
                if verbose:
                    print(f"    época {epoch} paso {step}/{len(loader)}: pérdida {run / n:.4f}", flush=True)
                run, n = 0.0, 0
        if hist["status"] == "diverged":
            if verbose:
                print(f"    pérdida no finita en época {epoch}: se detiene la corrida", flush=True)
            break
        if (epoch + 1) % tcfg["eval_every"]:
            continue
        _, _, m = validate(rec, data, val_u)
        epoch_metrics = {"epoch": epoch, "ndcg": float(m[f"nDCG@{K}"]), "recall": float(m[f"Recall@{K}"]),
                         "median_delta": float(m["Median %ΔMedian"]), "seconds": time.time() - t0}
        if "Median abs %ΔMedian" in m:
            epoch_metrics.update(median_abs_delta=float(m["Median abs %ΔMedian"]),
                                 delta_p25=float(m["p25 %ΔMedian"]), delta_p75=float(m["p75 %ΔMedian"]))
        if f"ARP@{K}" in m:  # historical suite only
            epoch_metrics["arp"] = float(m[f"ARP@{K}"])
        eligible = updates >= selection_start
        if selection_start:
            epoch_metrics.update(completed_updates=updates, selection_eligible=eligible)
        if state_fn is not None:
            epoch_metrics["training_state"] = state_fn()
        hist["epochs"].append(epoch_metrics)
        if verbose:
            print(f"    época {epoch}: val nDCG@{K} {m[f'nDCG@{K}']:.4f}  Recall@{K} {m[f'Recall@{K}']:.4f}", flush=True)
        if not eligible:
            continue  # no early stopping or checkpoint selection before the agreed window
        if m[f"nDCG@{K}"] > best:
            best, bad, hist["best_epoch"] = float(m[f"nDCG@{K}"]), 0, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if state_fn is not None:
                best_training_state = state_fn()
            if run_dir is not None:
                run_dir.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, run_dir / CKPT)
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                hist["status"] = "early_stop"
                break
    hist["seconds"] = time.time() - t0
    if best_state is None and selection_start and hist["status"] != "diverged":
        hist["status"] = "incomplete_selection"
    if state_fn is not None:
        hist["training_state"] = state_fn()
        config["training_state"] = state_fn()
        config["checkpoint_training_state"] = best_training_state
    if selection_start:
        hist["completed_updates"] = updates
    if monitor is not None:
        hist["monitor"] = monitor.result()
    if best_state is not None:
        model.load_state_dict(best_state)
        per_user, recs, m = validate(rec, data, val_u)
        hist["best"] = {"epoch": hist["best_epoch"], "ndcg": float(m[f"nDCG@{K}"]),
                        "recall": float(m[f"Recall@{K}"])}
        if best_training_state is not None:
            hist["best"]["training_state"] = best_training_state
        if run_dir is not None:
            config.update(best=hist["best"], status=hist["status"], epochs_run=len(hist["epochs"]),
                          seconds=hist["seconds"], device=rec.device)
            save_run(run_dir, val_u, recs, per_user, config)       # topk, per_user y config.json (F3.1)
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "history.json").write_text(json.dumps(hist, indent=2))
        if best_state is None:                                      # divergió antes de tener un mejor modelo
            config.update(best=None, status=hist["status"], epochs_run=len(hist["epochs"]) if selection_start else 0,
                          seconds=hist["seconds"])
            (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
    return hist
