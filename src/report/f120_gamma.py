"""#120 (F10.6): SQN-Bias with gamma = 0 against the frozen gamma = 0.5 configuration (ADR-016), on validation.

    python -m src.report.f120_gamma
    python -m src.report.f120_gamma --gamma05-eval data/processed/runs/f54_full/evaluation   # paired arm

With gamma = 0 the TD target is y = r: Q learns the immediate reward and nothing propagates through
time. Everything else is the frozen configuration: clipped reward at 15 %, SQN-B budget, seed 42.

The gamma = 0.5 arm is the run of reports/f54_full (ADR-016). Its full-cohort lists live outside this
repo. Without them this report compares gamma = 0 against SQN-B with the same paired bootstrap that
f54_full used for gamma = 0.5, and puts the two intervals side by side as an unpaired reference.
With `--gamma05-eval` it adds the paired comparison gamma = 0 against gamma = 0.5.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..eval.final import ABS_LABEL, FinalScorer, aggregate_final, quality_gate, scope_frames
from ..eval.final_statistics import bootstrap_final
from ..eval.persist import load_topk, save_run
from ..models.sequential.train import _md5
from .final_metrics import _hash, _table
from .sqn_eval import _md5 as checkpoint_md5
from .sqn_full_reward import REWARD, RUNS, TEMPORAL, _resolve, config, recommend, validate_budget

CASE = "gamma0_relative_clipped_15pct"
RUN = RUNS / "f120" / CASE
OUT = ROOT / "reports/f120"
GAMMA05_REPORT = ROOT / "reports/f54_full"
METRICS = ["ndcg", "recall", "abs_delta_median", "delta_median"]
NAMES = {"SQN": "SQN-B", "SASRec": "SASRec", CASE: "γ = 0", "gamma05": "γ = 0,5"}


def settings(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", default=str(RUN), help="gamma = 0 run (default: %(default)s)")
    ap.add_argument("--out", default=str(OUT), help="report directory (default: %(default)s)")
    ap.add_argument("--eval-dir", help="where to save the gamma = 0 full-cohort lists "
                                       "(default: <run-dir>/../evaluation/<run name>)")
    ap.add_argument("--gamma05-eval", help="full-cohort evaluation of the frozen gamma = 0.5 run "
                                           "(topk.parquet + config.json); enables the paired arm")
    a = ap.parse_args(argv)
    run_dir = _resolve(a.run_dir)
    return dict(run=run_dir, out=_resolve(a.out),
                evaluation=_resolve(a.eval_dir) if a.eval_dir else run_dir.parent / "evaluation" / run_dir.name,
                gamma05=_resolve(a.gamma05_eval) if a.gamma05_eval else None, argv=list(argv or []))


def validate_gamma0(control, candidate, reward=REWARD):
    """Same checks as the reward evaluator, except that gamma must be 0 instead of SQN-B's value."""
    if candidate["train"]["gamma"] != 0:
        raise ValueError("Expected gamma = 0")
    aligned = json.loads(json.dumps(candidate))
    aligned["train"]["gamma"] = control["train"]["gamma"]
    validate_budget(control, aligned, reward)


def frozen_reward(reward=REWARD, report=GAMMA05_REPORT):
    """The reward file must be the one ADR-016 froze (hash recorded by reports/f54_full)."""
    expected = json.loads((report / "manifest.json").read_text())["reward_sha256"]
    if _hash(reward) != expected:
        raise ValueError("Reward file differs from the configuration frozen in ADR-016")
    return expected


def epoch_table(history):
    """Validation quality, time and loss terms per epoch (epochs counted from 1)."""
    records = pd.DataFrame(history["monitor"]["records"])
    terms = records.groupby("epoch").agg(
        L_s=("L_s", "mean"), L_Q=("L_Q", "mean"), q_sa_mean=("q_sa_mean", "mean"),
        reward_mean=("reward_mean", "mean"), grad_encoder=("grad_encoder", "mean"),
        grad_q_head=("grad_q_head", "mean"),
        max_y_minus_r=("y_mean", lambda s: float(np.abs(s - records.loc[s.index, "reward_mean"]).max())))
    rows, previous = [], 0.0
    for row in history["epochs"]:
        rows.append(dict(epoch=row["epoch"] + 1, ndcg=row["ndcg"], recall=row["recall"],
                         median_abs_delta=row.get("median_abs_delta"), epoch_seconds=row["seconds"] - previous,
                         selected=row["epoch"] == history["best_epoch"], **terms.loc[row["epoch"]].to_dict()))
        previous = row["seconds"]
    return pd.DataFrame(rows)


def gamma05_reference(report=GAMMA05_REPORT):
    """Gamma = 0.5 against SQN-B, as reports/f54_full measured it (same bootstrap, same users)."""
    paired = pd.read_csv(report / "paired.csv")
    return paired[paired.metric.isin(METRICS)].assign(comparison="γ = 0,5 − SQN-B")


def load_gamma05(path, users, data):
    saved = config(path)
    if (saved.get("cut") != "val" or saved.get("k") != 10 or not saved.get("exclude_seen")
            or saved.get("split_fingerprint") != data.split_fingerprint
            or saved["train"].get("gamma") != 0.5 or saved["train"]["reward"].get("candidate") != "relative_clipped"):
        raise ValueError("The gamma = 0.5 evaluation is not the frozen clipped run")
    manifest = json.loads((GAMMA05_REPORT / "manifest.json").read_text())
    if saved.get("checkpoint_sha256") != manifest["checkpoint_sha256"]["relative_clipped_15pct"]:
        raise ValueError("The gamma = 0.5 lists come from a checkpoint other than the one ADR-016 froze")
    ids, lists = load_topk(path)
    if not np.array_equal(ids, users):
        raise ValueError("The gamma = 0.5 lists do not cover the full validation cohort")
    return lists


def paired(control, candidate, protocol, label):
    out = []
    for kind, scope, subset in scope_frames(candidate):
        if kind == "group_history":
            continue
        base = control[control.user_idx.isin(subset.user_idx)]
        out.append(bootstrap_final(base, subset, metrics=METRICS, **protocol["bootstrap"]).assign(scope=scope))
    return pd.concat(out, ignore_index=True).assign(comparison=label)


def run(argv=None):
    opts = settings(argv)
    run_dir, out = opts["run"], opts["out"]
    candidate = config(run_dir)
    validate_gamma0(config(TEMPORAL / "SQN"), candidate)
    reward_sha = frozen_reward()
    data = load_temporal_dataset("val")
    if candidate["split_fingerprint"] != data.split_fingerprint:
        raise ValueError("Training and evaluation splits differ")
    users = np.asarray(data.eval_user_idx)
    scorer = FinalScorer(data)
    protocol = data.cfg["evaluation"]["final"]

    frames, hashes = {}, {}
    for name in ("SQN", "SASRec"):
        ref, source = TEMPORAL / name, TEMPORAL / f"{name}_eval"
        saved = config(source)
        hashes[name] = _hash(ref / "model.pt")
        ids, lists = load_topk(source)
        if (checkpoint_md5(ref / "model.pt") != saved["checkpoint_md5"] or saved["cut"] != "val"
                or saved["model"] != name or saved["k"] != 10 or not saved["exclude_seen"]
                or saved["split_fingerprint"] != data.split_fingerprint or not np.array_equal(ids, users)):
            raise ValueError(f"Incompatible saved reference: {name}")
        frames[name] = scorer.score(lists, ids, 10)

    hashes[CASE] = _hash(run_dir / "model.pt")
    lists = recommend(data, users, candidate["device"], run_dir)
    frame = scorer.score(lists, users, 10)
    frames[CASE] = frame
    ids, expected_lists = load_topk(run_dir)
    rows = np.searchsorted(users, ids)
    if not np.array_equal(users[rows], ids):
        raise ValueError("Missing checkpoint-selection users")
    matched_lists = float((lists[rows] == expected_lists).all(axis=1).mean())
    selection_ndcg = float(frame.set_index("user_idx").loc[ids, "ndcg"].mean())
    if abs(selection_ndcg - candidate["best"]["ndcg"]) > 1e-5:
        raise ValueError("Reloaded checkpoint does not reproduce selection quality")
    save_run(opts["evaluation"], users, lists, frame, {
        **candidate, "checkpoint_sha256": hashes[CASE], "users": len(users),
        "users_md5": _md5(users), "evaluation_suite": "ADR-010"})

    has_gamma05 = opts["gamma05"] is not None
    if has_gamma05:
        frames["gamma05"] = scorer.score(load_gamma05(opts["gamma05"], users, data), users, 10)

    scores = pd.DataFrame([dict(model=NAMES[name], kind=kind, scope=scope, **aggregate_final(subset))
                           for name, per_user in frames.items() for kind, scope, subset in scope_frames(per_user)])
    gates = pd.concat([quality_gate(frames[ref], frame, protocol["max_relative_ndcg_drop"]).assign(reference=NAMES[ref])
                       for ref in ("SASRec", "SQN")], ignore_index=True)
    intervals = [paired(frames["SQN"], frame, protocol, "γ = 0 − SQN-B"), gamma05_reference()]
    if has_gamma05:
        intervals.append(paired(frames["gamma05"], frame, protocol, "γ = 0 − γ = 0,5"))
    intervals = pd.concat(intervals, ignore_index=True)
    history = json.loads((run_dir / "history.json").read_text())
    epochs = epoch_table(history)

    out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out / "metrics.csv", index=False)
    gates.to_csv(out / "quality.csv", index=False)
    intervals.to_csv(out / "paired.csv", index=False)
    epochs.to_csv(out / "epochs.csv", index=False)
    gamma05_manifest = json.loads((GAMMA05_REPORT / "manifest.json").read_text())
    (out / "manifest.json").write_text(json.dumps(dict(
        validation_users=len(users), checkpoint_sha256=hashes, training=candidate,
        selection_ndcg_reloaded=selection_ndcg, selection_lists_exact_fraction=matched_lists,
        reward_sha256=reward_sha, gamma05_checkpoint_sha256=gamma05_manifest["checkpoint_sha256"]["relative_clipped_15pct"],
        gamma05_paired=has_gamma05, gamma05_eval=str(opts["gamma05"]) if has_gamma05 else None,
        max_abs_y_minus_reward=float(epochs.max_y_minus_r.max())), indent=2) + "\n")
    (out / "README.md").write_text(render(scores, gates, intervals, epochs, candidate, history, has_gamma05, opts["argv"]))
    print(_table(scores[scores.kind.isin(["global", "group"])][["scope", "model", "nDCG@10", ABS_LABEL]]), flush=True)


def _ci(intervals, comparison, metric):
    sub = intervals[(intervals.comparison == comparison) & (intervals.metric == metric)]
    return sub.set_index("scope")[["estimate", "lo", "hi"]]


def render(scores, gates, intervals, epochs, candidate, history, has_gamma05, argv):
    primary = scores[scores.kind.isin(["global", "group"])][
        ["scope", "model", "usuarios", "nDCG@10", "Recall@10", ABS_LABEL, "Median %ΔMedian"]]
    side = []
    for metric in ("abs_delta_median", "ndcg"):
        g0, g5 = _ci(intervals, "γ = 0 − SQN-B", metric), _ci(intervals, "γ = 0,5 − SQN-B", metric)
        for scope in g0.index:
            side.append({"métrica": metric, "scope": scope,
                         "γ = 0 − SQN-B": f"{g0.loc[scope, 'estimate']:+.4f} [{g0.loc[scope, 'lo']:.4f}, {g0.loc[scope, 'hi']:.4f}]",
                         "γ = 0,5 − SQN-B": (f"{g5.loc[scope, 'estimate']:+.4f} [{g5.loc[scope, 'lo']:.4f}, {g5.loc[scope, 'hi']:.4f}]"
                                             if scope in g5.index else "—")})
    best = history["best_epoch"] + 1
    minutes = epochs.epoch_seconds.mean() / 60
    loss = epochs[["epoch", "ndcg", "L_s", "L_Q", "q_sa_mean", "reward_mean", "grad_encoder", "grad_q_head", "epoch_seconds"]]
    lines = [
        "# γ = 0 frente a γ = 0,5 en SQN-Bias (#120, F10.6)", "",
        "Control del mecanismo temporal. Con γ = 0 el objetivo de Q es y = r: Q aprende solo la recompensa inmediata y",
        "nada se propaga en el tiempo. Todo lo demás es la configuración congelada en",
        "[ADR-016](../../docs/decisions/ADR-016-configuracion-sqn-bias-controles.md): desviación recortada al 15 %,",
        "presupuesto de SQN-B, semilla 42. Validación temporal, Top-10, los 115.779 usuarios de validation.", "",
        f"Se ejecutaron {candidate['epochs_run']} épocas. El mejor nDCG en la muestra de selección de 5.000 usuarios",
        f"ocurrió en la época {best} (contada desde 1), con {candidate['best']['ndcg']:.4f}.",
        f"Máxima diferencia observada entre el objetivo y la recompensa por lote: {epochs.max_y_minus_r.max():.2e} "
        "(confirma y = r).", "",
        "## Métricas en la cohorte completa", "", _table(primary), "",
        "## Criterio de calidad (ADR-010)", "", _table(gates), "",
        "## Efecto frente a SQN-B", "",
        "Intervalos pareados al 95 % por usuario (bootstrap de usuarios, no variación entre semillas). Una diferencia",
        "negativa en el desajuste absoluto es una mejora. La columna de γ = 0,5 viene de",
        "[reports/f54_full](../f54_full/README.md): mismo control, mismos usuarios y mismo bootstrap.",
        "**Las dos columnas no están pareadas entre sí**: un solapamiento de intervalos no es un test de la diferencia.", "",
        _table(pd.DataFrame(side)), ""]
    if has_gamma05:
        direct = intervals[(intervals.comparison == "γ = 0 − γ = 0,5") & intervals.metric.isin(["ndcg", "abs_delta_median"])]
        lines += ["## Comparación pareada γ = 0 frente a γ = 0,5", "",
                  _table(direct[["scope", "metric", "estimate", "lo", "hi"]]), ""]
    else:
        lines += ["## Comparación pareada γ = 0 frente a γ = 0,5", "",
                  "Pendiente: las listas de γ = 0,5 en la cohorte completa no están en la máquina que generó este reporte.",
                  "Se agregan con `--gamma05-eval <carpeta con topk.parquet y config.json>`.", ""]
    lines += [
        "## Pérdidas y tiempos por época", "",
        f"Promedios por época del monitor de entrenamiento. Tiempo medio por época: {minutes:.1f} min "
        f"({candidate['device']}); total {candidate['seconds'] / 3600:.2f} h. Los tiempos de γ = 0,5 se midieron en otra",
        "máquina y no son comparables.", "",
        _table(loss), "",
        "La comparación tras aplicar el mismo re-ranking (F12.2) queda para cuando esté el checkpoint de γ = 0,5.", "",
        f"Para reproducir, ejecutar `{' '.join(['python -m src.report.f120_gamma', *argv])}`.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    run(sys.argv[1:])
