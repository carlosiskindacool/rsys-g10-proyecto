"""Compare the completed #121 validation run with SASRec and the two SQN controls.

python -m src.report.weighted_ce_comparison
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..eval.final import ABS_LABEL, FinalScorer, aggregate_final, quality_gate, scope_frames
from ..eval.final_statistics import CORE, bootstrap_final
from ..eval.persist import load_topk
from ..models.sqn.profile_reward import read_profile_reward
from .final_metrics import _compatibility, _hash, _table
from .sqn_eval import _md5 as checkpoint_md5

RUNS = ROOT / "data/processed/runs"
TEMPORAL = RUNS / "temporal/val"
EXPERIMENT = RUNS / "f121"
REWARD = ROOT / "reports/f54_calibration/rewards/relative_clipped_15pct.yaml"
OUT = ROOT / "reports/f121"


def read_json(path):
    return json.loads(path.read_text())


def verify_training(run):
    trained = read_json(run / "config.json")
    baseline = read_json(TEMPORAL / "SASRec/config.json")
    for key in ("arch", "cut", "seed", "users_md5", "k", "history", "exclude_seen",
                "split_fingerprint", "protocol"):
        if trained[key] != baseline[key]:
            raise ValueError(f"Training protocol differs from SASRec: {key}")
    for key, value in baseline["train"].items():
        if key != "loss" and trained["train"].get(key) != value:
            raise ValueError(f"Training setting differs from SASRec: {key}")
    setup = trained["train"]
    if (trained["model"] != "WeightedCE" or trained["status"] not in ("ok", "early_stop")
            or setup["reward"] != read_profile_reward(REWARD)
            or setup["q_head"] or setup["td"] or setup["weighting"] != {
                "transform": "identity", "normalization": "batch_mean",
                "negative": "error", "zero_sum": "error",
            }):
        raise ValueError("Unexpected WeightedCE run or configuration")
    return trained


def run():
    training = EXPERIMENT / "relative_clipped_15pct_seed42"
    trained = verify_training(training)
    data = load_temporal_dataset("val")
    users = np.sort(np.asarray(data.eval_user_idx))
    scorer = FinalScorer(data)
    k = data.cfg["evaluation"]["k"]
    final = data.cfg["evaluation"]["final"]
    sources = {
        "SASRec": (TEMPORAL / "SASRec_eval", TEMPORAL / "SASRec"),
        "SQN-B": (TEMPORAL / "SQN_eval", TEMPORAL / "SQN"),
        "SQN recortada 15%": (RUNS / "f54_full/evaluation", RUNS / "f54_full/relative_clipped_15pct"),
        "WeightedCE": (EXPERIMENT / "evaluation_relative_clipped_15pct_seed42", training),
    }

    frames, metadata = {}, {}
    for name, (evaluation, checkpoint) in sources.items():
        cfg = read_json(evaluation / "config.json")
        model = checkpoint / "model.pt"
        fingerprint = _hash(model)
        ids, lists = load_topk(evaluation)
        if (not np.array_equal(users, ids) or lists.shape[1] != k
                or cfg["cut"] != "val" or cfg["history"] != "train" or not cfg["exclude_seen"]
                or cfg["k"] != k or cfg["split_fingerprint"] != data.split_fingerprint
                or (cfg.get("checkpoint_md5") and cfg["checkpoint_md5"] != checkpoint_md5(model))
                or (cfg.get("checkpoint_sha256") and cfg["checkpoint_sha256"] != fingerprint)):
            raise ValueError(f"Invalid validation cohort or reference checkpoint: {name}")
        if name == "WeightedCE":
            if cfg["train"] != trained["train"] or Path(cfg["checkpoint_source"]).name != training.name:
                raise ValueError("Evaluation was generated from a different WeightedCE run")
            selection_users, selection_lists = load_topk(training)
            rows = np.searchsorted(ids, selection_users)
            if not np.array_equal(ids[rows], selection_users):
                raise ValueError("Selection users are missing from the evaluation")
            exact_fraction = float((lists[rows] == selection_lists).all(axis=1).mean())
        frame = scorer.score(lists, ids, k)
        _compatibility(evaluation, frame)
        frames[name] = frame
        metadata[name] = {
            "checkpoint_sha256": fingerprint, "topk_sha256": _hash(evaluation / "topk.parquet"),
            "config_sha256": _hash(evaluation / "config.json"), "path": str(evaluation.relative_to(ROOT)),
        }

    observed = frames["WeightedCE"].set_index("user_idx").loc[selection_users, "ndcg"].mean()
    if abs(observed - trained["best"]["ndcg"]) > 1e-5:
        raise ValueError("The checkpoint does not reproduce selection nDCG")
    scopes = {name: {(kind, key): sub for kind, key, sub in scope_frames(frame)}
              for name, frame in frames.items()}
    scores = pd.DataFrame([dict(model=name, kind=kind, scope=key, **aggregate_final(sub, k))
                           for name, parts in scopes.items() for (kind, key), sub in parts.items()])
    candidate = frames["WeightedCE"]
    gate = quality_gate(frames["SASRec"], candidate, final["max_relative_ndcg_drop"])
    intervals = []
    for name in list(sources)[:-1]:
        for (kind, key), sub in scopes["WeightedCE"].items():
            if kind != "group_history":
                ci = bootstrap_final(scopes[name][kind, key], sub, metrics=CORE, **final["bootstrap"])
                intervals.append(ci.assign(reference=name, scope=key))
        print(f"Comparación pareada contra {name} completa", flush=True)
    intervals = pd.concat(intervals, ignore_index=True)
    provenance = read_json(training / "provenance.json")
    history = read_json(training / "history.json")
    epochs = pd.DataFrame(history["epochs"])
    epochs["epoch"] += 1
    epochs["selected"] = epochs["epoch"] == trained["best"]["epoch"] + 1
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / "metrics.csv", index=False)
    gate.to_csv(OUT / "quality.csv", index=False)
    intervals.to_csv(OUT / "paired.csv", index=False)
    epochs.drop(columns=["training_state"], errors="ignore").to_csv(OUT / "epochs.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "cut": "val", "users": len(users), "k": k, "split_fingerprint": data.split_fingerprint,
        "training": trained, "provenance": provenance, "sources": metadata, "bootstrap": final["bootstrap"],
        "selection_ndcg_reloaded": observed, "selection_lists_exact_fraction": exact_fraction,
    }, indent=2) + "\n")

    primary = scores.loc[scores.kind.isin(["global", "group"]),
                         ["scope", "model", "usuarios", "nDCG@10", "Recall@10", ABS_LABEL, "Median %ΔMedian"]]
    bias = intervals.loc[(intervals.reference == "SASRec") & (intervals.metric == "abs_delta_median")]
    verdict = gate.merge(bias[["scope", "estimate", "lo", "hi"]], left_on="group", right_on="scope")
    tol = 100 * final["max_relative_ndcg_drop"]
    verdict["Δ nDCG relativo (%)"] = -100 * verdict.relative_drop
    verdict = verdict.rename(columns={"group": "Grupo", "estimate": "Δ desajuste (pp)",
                                      "lo": "IC95% inferior", "hi": "IC95% superior",
                                      "passes": f"Cumple tolerancia {tol:g}%"})
    cl = ["Grupo", "Δ nDCG relativo (%)", "Δ desajuste (pp)", "IC95% inferior", "IC95% superior",
          f"Cumple tolerancia {tol:g}%"]
    (OUT / "README.md").write_text("\n".join([
        "# Control supervisado ponderado · #121", "",
        f"Validación temporal sobre {len(users):,} usuarios, Top-{k}, semilla {trained['seed']}. "
        "SASRec es la referencia directa. SQN-B y SQN con la señal recortada sitúan el resultado frente a los controles de RL.",
        "", f"Se ejecutaron {trained['epochs_run']} épocas en {trained['seconds'] / 3600:.2f} horas de entrenamiento. "
        f"El checkpoint corresponde a la época {trained['best']['epoch'] + 1}. "
        "Los parámetros y las muestras coinciden con los del SASRec histórico. "
        "WeightedCE pondera la pérdida por la recompensa recortada al 15% dividida por la media del lote.",
        "", "## Frente a SASRec", "", _table(verdict[cl]), "",
        "Las diferencias de desajuste son puntos porcentuales. Valores negativos indican listas más cercanas al historial. "
        "La tolerancia se aplica a nDCG@10 global y en cada grupo. Los intervalos pareados cubren variación entre usuarios "
        "para esta semilla.", "", "## Métricas de cada modelo", "", _table(primary), "",
        "[Intervalos frente a las tres referencias](paired.csv) · [Resultados por quintil de historial](metrics.csv) · "
        "[Evolución por época](epochs.csv) · [Manifiesto](manifest.json).", "",
        "[Frontera de reordenamiento](reranking.md) · [Comandos de reproducción](protocol.md).", "",
        "Para reproducir este informe, ejecutar `python -m src.report.weighted_ce_comparison` con las listas y los checkpoints locales.", "",
    ]))
    print(_table(verdict[cl]), flush=True)


if __name__ == "__main__":
    run()
