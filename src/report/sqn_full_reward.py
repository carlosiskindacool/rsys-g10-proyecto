"""Full-budget follow-up to #54 on validation. Run after SQN training.

    python -m src.report.sqn_full_reward                       # recortada (F8.6, Elias): reports/f54_full
    python -m src.report.sqn_full_reward --case symmetric_ratio_15pct \
        --run-dir data/processed/runs/f64_full/symmetric_ratio_15pct --out reports/f64_full   # simétrica (#64)

Defaults reproduce the original clipped-reward report exactly. Each case needs its own --out.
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
from ..models.sequential.data import SequenceStore
from ..models.sequential.train import _md5
from ..models.sqn import SQNRecommender
from ..models.sqn.profile_reward import read_profile_reward
from .final_metrics import _hash, _table
from .sqn_eval import _md5 as checkpoint_md5


RUNS = ROOT / "data/processed/runs"
CASE = "relative_clipped_15pct"
RUN = RUNS / "f54_full" / CASE
TEMPORAL = RUNS / "temporal/val"
OUT = ROOT / "reports/f54_full"
REWARDS = ROOT / "reports/f54_calibration/rewards"
REWARD = REWARDS / f"{CASE}.yaml"
PILOT = RUNS / "f54"
TITLES = {"relative_clipped": "desviación recortada", "symmetric_ratio": "razón simétrica"}


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def settings(argv=None):
    """Paths of one full-budget case. Without arguments they are the original clipped-reward ones."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case", default=CASE, help="reward case name (default: %(default)s)")
    ap.add_argument("--run-dir", help="trained candidate (default: data/processed/runs/f54_full/<case>)")
    ap.add_argument("--reward-config", help="reward YAML (default: reports/f54_calibration/rewards/<case>.yaml)")
    ap.add_argument("--out", help="report directory (default: reports/f54_full)")
    ap.add_argument("--eval-dir", help="full-cohort lists (default: <run-dir>/../evaluation)")
    ap.add_argument("--pilot-dir", help="pilot lists of #54; the pilot table is omitted if absent")
    a = ap.parse_args(argv)
    case = a.case
    run_dir = _resolve(a.run_dir) if a.run_dir else RUNS / "f54_full" / case
    out = _resolve(a.out) if a.out else OUT
    if case != CASE and out == OUT:
        ap.error("a case other than the original needs its own --out; reports/f54_full belongs to the clipped run")
    return dict(case=case, run=run_dir,
                reward=_resolve(a.reward_config) if a.reward_config else REWARDS / f"{case}.yaml",
                out=out, evaluation=_resolve(a.eval_dir) if a.eval_dir else run_dir.parent / "evaluation",
                pilot=_resolve(a.pilot_dir) if a.pilot_dir else PILOT, argv=list(argv or []))


def _command(argv):
    return " ".join(["python -m src.report.sqn_full_reward", *argv])


def config(path):
    return json.loads((path / "config.json").read_text())


def validate_budget(control, candidate, reward=REWARD):
    for key in ("model", "cut", "arch", "users_md5", "users", "k", "seed",
                "exclude_seen", "history", "split_fingerprint", "protocol"):
        if candidate[key] != control[key]:
            raise ValueError(f"Unmatched training/evaluation setting: {key}")
    train = candidate["train"].copy()
    expected = control["train"].copy()
    if train.pop("reward") != read_profile_reward(reward):
        raise ValueError("Reward differs from the calibrated candidate")
    if expected.pop("reward") != {"discover": 1.0, "relisten": 2.0} or train != expected:
        raise ValueError("Expected full SQN-B training settings")
    if candidate["status"] not in ("ok", "early_stop"):
        raise ValueError("Training did not finish normally")


def recommend(data, users, device, run_dir=RUN):
    model = None
    lists = np.empty((len(users), 10), dtype=np.int64)
    for start in range(0, len(users), 5000):
        block = users[start:start + 5000]
        store = SequenceStore.load(data.cfg, users=block)
        if model is None:
            model = SQNRecommender.from_run(run_dir, store=store, device=device).fit(data)
        else:
            model.store = store
        for offset in range(0, len(block), 1000):
            batch = block[offset:offset + 1000]
            lists[start + offset:start + offset + len(batch)] = model.recommend_batch(batch, 10)
        print(f"Validation {start + len(block)}/{len(users)}", flush=True)
    return lists


def run(argv=None):
    opts = settings(argv)
    CASE, RUN, REWARD, OUT = opts["case"], opts["run"], opts["reward"], opts["out"]  # noqa: N806 (per-case)
    candidate = config(RUN)
    validate_budget(config(TEMPORAL / "SQN"), candidate, REWARD)
    title = TITLES.get(read_profile_reward(REWARD)["candidate"], CASE)
    data = load_temporal_dataset("val")
    users = np.asarray(data.eval_user_idx)
    scorer = FinalScorer(data)
    if candidate["split_fingerprint"] != data.split_fingerprint:
        raise ValueError("Training and evaluation splits differ")
    frames, hashes = {}, {}
    for name in ("SQN", "SASRec"):
        ref = TEMPORAL / name
        source = TEMPORAL / f"{name}_eval"
        saved = config(source)
        hashes[name] = _hash(ref / "model.pt")
        ids, lists = load_topk(source)
        if (checkpoint_md5(ref / "model.pt") != saved["checkpoint_md5"] or saved["cut"] != "val"
                or saved["model"] != name or saved["k"] != 10 or not saved["exclude_seen"]
                or saved["split_fingerprint"] != data.split_fingerprint or not np.array_equal(ids, users)):
            raise ValueError(f"Incompatible saved reference: {name}")
        frames[name] = scorer.score(lists, ids, 10)

    hashes[CASE] = _hash(RUN / "model.pt")
    lists = recommend(data, users, candidate["device"], RUN)
    frame = scorer.score(lists, users, 10)
    frames[CASE] = frame
    ids, expected_lists = load_topk(RUN)
    rows = np.searchsorted(users, ids)
    if not np.array_equal(users[rows], ids):
        raise ValueError("Missing checkpoint-selection users")
    matched_lists = float((lists[rows] == expected_lists).all(axis=1).mean())
    selection_ndcg = float(frame.set_index("user_idx").loc[ids, "ndcg"].mean())
    if abs(selection_ndcg - candidate["best"]["ndcg"]) > 1e-5:
        raise ValueError("Reloaded checkpoint does not reproduce selection quality")
    save_run(opts["evaluation"], users, lists, frame, {
        **candidate, "checkpoint_sha256": hashes[CASE], "users": len(users),
        "users_md5": _md5(users), "evaluation_suite": "ADR-010",
    })

    scores, intervals, gates = [], [], []
    protocol = data.cfg["evaluation"]["final"]
    for name, per_user in frames.items():
        for kind, scope, subset in scope_frames(per_user):
            scores.append(dict(model=name, kind=kind, scope=scope, **aggregate_final(subset)))
    for ref in ("SQN", "SASRec"):
        gates.append(quality_gate(frames[ref], frame, protocol["max_relative_ndcg_drop"]).assign(reference=ref))
    for kind, scope, subset in scope_frames(frame):
        if kind == "group_history":
            continue
        control = frames["SQN"][frames["SQN"].user_idx.isin(subset.user_idx)]
        ci = bootstrap_final(control, subset, metrics=["ndcg", "recall", "abs_delta_median", "delta_median"],
                             **protocol["bootstrap"])
        intervals.append(ci.assign(scope=scope))
    scores = pd.DataFrame(scores)
    gates = pd.concat(gates, ignore_index=True)
    intervals = pd.concat(intervals, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / "metrics.csv", index=False)
    gates.to_csv(OUT / "quality.csv", index=False)
    intervals.to_csv(OUT / "paired.csv", index=False)
    metadata = dict(validation_users=len(users), checkpoint_sha256=hashes, training=candidate,
                    selection_ndcg_reloaded=selection_ndcg, selection_lists_exact_fraction=matched_lists,
                    reward_sha256=_hash(REWARD))
    (OUT / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    epochs = []
    for name, directory in (("SQN-B", TEMPORAL / "SQN"), (CASE, RUN)):
        history = json.loads((directory / "history.json").read_text())
        for row in history["epochs"]:
            epochs.append(dict(model=name, epoch=row["epoch"] + 1, ndcg=row["ndcg"],
                               recall=row["recall"], elapsed_seconds=row["seconds"],
                               selected=row["epoch"] == history["best_epoch"]))
    pd.DataFrame(epochs).to_csv(OUT / "epochs.csv", index=False)
    pilot_dirs = [opts["pilot"] / "B", opts["pilot"] / CASE]
    if all((d / "topk.parquet").exists() for d in pilot_dirs):
        pilot_ids, _ = load_topk(pilot_dirs[0])
        if not set(pilot_ids).issubset(users):
            raise ValueError("Pilot users missing from full validation")
        cohort_rows = []
        for name, folder in (("SQN", pilot_dirs[0]), (CASE, pilot_dirs[1])):
            pilot_users, pilot_lists = load_topk(folder)
            if not np.array_equal(pilot_users, pilot_ids):
                raise ValueError("Pilot cohorts differ")
            pilot = scorer.score(pilot_lists, pilot_ids, 10)
            full = frames[name][frames[name].user_idx.isin(pilot_ids)]
            for budget, group in (("piloto", pilot), ("completo", full)):
                cohort_rows.append(dict(presupuesto=budget, modelo=name, **aggregate_final(group)))
        cohort = pd.DataFrame(cohort_rows)[["presupuesto", "modelo", "usuarios", "nDCG@10", ABS_LABEL]]
        cohort.to_csv(OUT / "pilot_users.csv", index=False)
        pilot_lines = [_table(cohort), "", "Las cuatro filas evalúan a las mismas personas. Los presupuestos cambian tanto la muestra de entrenamiento como el número de actualizaciones."]
    else:
        missing = ", ".join(f"`{d.relative_to(ROOT) if d.is_relative_to(ROOT) else d}`" for d in pilot_dirs
                            if not (d / "topk.parquet").exists())
        pilot_lines = [f"Se omite: las listas del piloto no están disponibles en la máquina que generó este reporte ({missing})."]
    primary = scores.loc[scores.kind.isin(["global", "group"]),
                         ["scope", "model", "usuarios", "nDCG@10", "Recall@10", ABS_LABEL, "Median %ΔMedian"]]
    lines = [f"# SQN con {title} al presupuesto completo de SQN-B", "",
             "Seguimiento exploratorio del piloto #54. Una semilla (42), validación temporal y Top-10.",
             "La candidata se eligió después del piloto. Se mantuvieron el alfa calibrado y el protocolo de SQN-B.",
             f"Se ejecutaron {candidate['epochs_run']} épocas. El mejor nDCG en la muestra de selección de 5.000 usuarios ocurrió en la época {candidate['best']['epoch'] + 1}.",
             "", _table(primary), "", "## Criterio de calidad", "", _table(gates), "",
             "La tolerancia acordada es una caída relativa máxima de 5% en nDCG frente a SASRec en las cuatro filas.",
             "SQN-B es el control para estimar el efecto de agregar la recompensa.", "",
             "## Diferencias de la candidata frente a SQN-B", "",
             "Intervalos pareados al 95% por usuario. Una diferencia negativa en el desajuste absoluto favorece a la candidata.",
             "", _table(intervals[intervals.metric.isin(["ndcg", "abs_delta_median"])][["scope", "metric", "estimate", "lo", "hi"]]),
             "", "## Comparación en los 1.000 usuarios originales del piloto", "",
             *pilot_lines, "",
             "[Evolución de la calidad en los mismos 5.000 usuarios](epochs.csv).", "",
             f"Para reproducir la evaluación, ejecutar `{_command(opts['argv'])}`.",
             "El manifiesto registra la configuración completa, los checkpoints y la verificación de recarga.", ""]
    (OUT / "README.md").write_text("\n".join(lines))
    print(_table(primary), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
