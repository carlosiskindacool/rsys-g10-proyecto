"""F10.9 (#125): SAC and SQN trained with the same clipped 15% reward -> reports/sac_comparison.md.

    python -m src.report.sac_comparison

Validation only. Rescores the saved SAC-Bias, SASRec and SQN-B lists with the final suite (ADR-010),
pairs SAC-Bias with the two local references, and places SQN-Bias, SAC-B and WeightedCE through their
versioned aggregate reports (their lists live on other machines, so those comparisons are unpaired).
The re-ranking frontier of SAC-Bias is produced beforehand by `src.report.reranking_frontier` with
`reports/sac_comparison/rerank.yaml`; this report reads its selection.
"""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..eval.final import ABS_LABEL, FinalScorer, aggregate_final, quality_gate, scope_frames
from ..eval.final_statistics import CORE, bootstrap_final
from ..eval.persist import load_topk
from ..models.sequential.train import samples
from ..models.sqn.profile_reward import read_profile_reward
from .final_metrics import _compatibility, _hash, _table

RUNS = ROOT / "data/processed/runs"
TEMPORAL = RUNS / "temporal/val"
SAC_RUN = RUNS / "sac_clipped/full_T384_seed42"
SAC_EVAL = RUNS / "sac_clipped/eval_val_full_T384_seed42"
REWARD = ROOT / "reports/f54_calibration/rewards/relative_clipped_15pct.yaml"
OUT = ROOT / "reports/sac_comparison"
REPORT = ROOT / "reports/sac_comparison.md"
NAME = "SAC-Bias"
# Training settings that must coincide between SAC-Bias and SQN-Bias (ADR-016); the loss is the
# mechanism under study and is reported, not required to match.
SHARED = ("optimizer", "lr", "batch_size", "max_epochs", "patience", "eval_every", "seed", "n_train_users",
          "n_val_users", "limit", "train_users_md5", "gamma", "target_every", "double_q", "reward")
MONITOR = ("q_sa_mean", "q_sa_p99", "q_negative_fraction", "weight_negative_fraction", "weight_min",
           "weight_max", "L_CE", "L_actor", "L_TD", "grad_total")


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_training():
    """SAC-Bias must share data, budget, reward and gamma with SQN-Bias; returns both configs."""
    sac = read_json(SAC_RUN / "config.json")
    sqn = read_json(ROOT / "reports/f54_full/manifest.json")["training"]
    reward = read_profile_reward(REWARD)
    for key in SHARED:
        if sac["train"].get(key) != sqn["train"].get(key):
            raise ValueError(f"SAC-Bias and SQN-Bias differ in {key}")
    if sac["train"]["reward"] != reward:
        raise ValueError("SAC-Bias reward is not the ADR-016 clipped reward")
    if sac["arch"] != read_json(TEMPORAL / "SQN/config.json")["arch"]:
        raise ValueError("SAC-Bias architecture differs from SQN")
    if (sac["model"] != "SAC" or sac["status"] not in ("ok", "early_stop")
            or sac["train"]["warmup_updates"] != 384 or sac["train"]["q_weight_mode"] != "raw"
            or not sac["checkpoint_training_state"]["weighted_updates"]):
        raise ValueError("SAC-Bias is not a completed T384 raw-Q SAC checkpoint")
    if not read_json(SAC_RUN / "sqn_reference_integrity.json")["unchanged"]:
        raise ValueError("SQN reference artifacts changed during the SAC run")
    return sac, sqn


def configuration_table(sac, sqn):
    sac_b = read_json(ROOT / "reports/sac_b_full_comparison.json")["configuration"]["SAC_B"]["train"]
    rows = []
    for key in ("loss", "training_mode", "warmup_updates", "q_weight_mode", "negative_q", "td_weight",
                "selection_start_update", "inference_head", *SHARED):
        values = [sqn["train"].get(key), sac["train"].get(key), sac_b.get(key)]
        if key == "reward":
            values = [v.get("candidate", "B") + f" α={v['alpha']}" if v and "alpha" in v else "B=(1,2)"
                      for v in values]
        values = ["—" if v is None else str(v) for v in values]
        role = "fijo" if key in SHARED and values[0] == values[1] else "mecanismo"
        rows.append({"parámetro": key, "SQN-Bias": values[0], NAME: values[1], "SAC-B": values[2], "rol": role})
    return pd.DataFrame(rows)


def lists(data, k):
    users = np.sort(np.asarray(data.eval_user_idx))
    sources = {"SASRec": (TEMPORAL / "SASRec_eval", TEMPORAL / "SASRec"),
               "SQN-B": (TEMPORAL / "SQN_eval", TEMPORAL / "SQN"),
               NAME: (SAC_EVAL, SAC_RUN)}
    scorer, frames, meta = FinalScorer(data), {}, {}
    for name, (evaluation, checkpoint) in sources.items():
        cfg = read_json(evaluation / "config.json")
        ids, recs = load_topk(evaluation)
        if (not np.array_equal(users, ids) or recs.shape[1] != k or cfg["cut"] != "val"
                or cfg["history"] != "train" or cfg["split_fingerprint"] != data.split_fingerprint):
            raise ValueError(f"invalid validation cohort: {name}")
        if name == NAME and Path(cfg["checkpoint_source"]).resolve() != SAC_RUN.resolve():
            raise ValueError("SAC-Bias evaluation comes from another run")
        frames[name] = scorer.score(recs, ids, k)
        _compatibility(evaluation, frames[name])
        meta[name] = {"lists": str(evaluation.relative_to(ROOT)), "topk_sha256": _hash(evaluation / "topk.parquet"),
                      "checkpoint_sha256": _hash(checkpoint / "model.pt")}
    return users, frames, meta


def external_scores():
    """Aggregate validation metrics of controls whose lists are not available on this machine."""
    parts = []
    for name, path, model, kind_col in (
            ("SQN-Bias", "reports/f54_full/metrics.csv", "relative_clipped_15pct", "kind"),
            ("SAC-B", "reports/sac_b_full_comparison_scopes.csv", "SAC_B", "scope_kind"),
            ("WeightedCE", "reports/f121/metrics.csv", "WeightedCE", "kind")):
        f = pd.read_csv(ROOT / path)
        f = f[(f.model == model) & f[kind_col].isin(["global", "group"])].copy()
        if len(f) != 4:
            raise ValueError(f"{path}: expected global and three groups for {model}")
        parts.append(f.assign(model=name, source=path)[["model", "scope", "usuarios", "nDCG@10", "Recall@10",
                                                        ABS_LABEL, "Median %ΔMedian", "source"]])
    return pd.concat(parts, ignore_index=True)


def stability(history):
    records = pd.DataFrame(history["monitor"]["records"])
    nonfinite = int(sum((~np.isfinite(records[c].astype(float))).sum() for c in MONITOR))
    by_epoch = records.groupby("epoch")[list(MONITOR)].mean().reset_index()
    by_epoch["epoch"] += 1
    spread = pd.DataFrame([{"señal": c, "mínimo": records[c].min(), "p01": records[c].quantile(.01),
                            "mediana": records[c].median(), "p99": records[c].quantile(.99),
                            "máximo": records[c].max()} for c in MONITOR])
    return records, by_epoch, spread, nonfinite


def figure(history, records, path):
    sqn = pd.read_csv(ROOT / "reports/f54_full/epochs.csv")
    sqn = sqn[sqn.model == "relative_clipped_15pct"]
    epochs = pd.DataFrame(history["epochs"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    axes[0, 0].plot(epochs.epoch + 1, epochs.ndcg, marker="o", ms=3, label=NAME)
    axes[0, 0].plot(sqn.epoch, sqn.ndcg, marker="s", ms=3, label="SQN-Bias")
    axes[0, 1].plot(records["update"], records.L_CE, label="CE", lw=.8)
    axes[0, 1].plot(records["update"], records.L_TD, label="TD", lw=.8)
    axes[1, 0].plot(records["update"], records.q_sa_mean, label="media", lw=.8)
    axes[1, 0].plot(records["update"], records.q_sa_p99, label="p99", lw=.8)
    axes[1, 1].plot(records["update"], 100 * records.weight_negative_fraction, lw=.8, label="pesos < 0")
    titles = ["Selección (5.000 usuarios de validation)", "Pérdidas de SAC-Bias", "Q(s,a) en acciones registradas",
              "Pesos negativos del actor"]
    ylabels = ["nDCG@10", "pérdida", "Q", "% del lote"]
    for ax, title, y in zip(axes.flat, titles, ylabels):
        ax.set(title=title, ylabel=y)
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0, 0].set_xlabel("época")
    for ax in list(axes.flat)[1:]:
        ax.set_xlabel("actualización")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def reranking():
    rows = []
    for path in ("reports/reranking_frontier_selection.csv", "reports/f121/reranking_frontier_selection.csv",
                 "reports/sac_comparison/reranking_frontier_selection.csv"):
        f = pd.read_csv(ROOT / path)
        rows.append(f.assign(source=path))
    sel = pd.concat(rows, ignore_index=True)
    sel["model"] = sel.model.replace({"SAC_Bias": NAME, "SQN": "SQN-B"})
    if NAME not in set(sel.model):
        raise ValueError("run the SAC-Bias re-ranking frontier first (see the module docstring)")
    return sel


def run():
    sac, sqn = verify_training()
    data = load_temporal_dataset("val")
    k = data.cfg["evaluation"]["k"]
    final = data.cfg["evaluation"]["final"]
    users, frames, meta = lists(data, k)
    _, selection_users = samples(data.cfg, sac["train"])
    observed = float(frames[NAME].set_index("user_idx").loc[selection_users, "ndcg"].mean())
    if abs(observed - sac["best"]["ndcg"]) > 1e-5:
        raise ValueError("reevaluation does not reproduce the checkpoint-selection nDCG")

    scopes = {n: {key: sub for kind, key, sub in scope_frames(f) if kind != "group_history"}
              for n, f in frames.items()}
    local = pd.DataFrame([{"model": n, "scope": key, **aggregate_final(sub, k)}
                          for n, parts in scopes.items() for key, sub in parts.items()])
    local["source"] = "listas locales"
    scores = pd.concat([local[["model", "scope", "usuarios", "nDCG@10", "Recall@10", ABS_LABEL,
                               "Median %ΔMedian", "source"]], external_scores()], ignore_index=True)
    # The local SASRec/SQN-B lists were regenerated from their checkpoints; compare with the versioned figures.
    published = pd.read_csv(ROOT / "reports/f121/metrics.csv")
    published = published[(published.kind == "global") & published.model.isin(["SASRec", "SQN-B"])].set_index("model")
    regenerated = local[local.scope == "all"].set_index("model")
    reproduction = pd.DataFrame([{"modelo": m, "métrica": c, "versionado": published.loc[m, c],
                                  "regenerado": regenerated.loc[m, c],
                                  "diferencia": regenerated.loc[m, c] - published.loc[m, c]}
                                 for m in ("SASRec", "SQN-B") for c in ("nDCG@10", ABS_LABEL, "Median %ΔMedian")])
    gate = quality_gate(frames["SASRec"], frames[NAME], final["max_relative_ndcg_drop"])
    paired = []
    for ref in ("SASRec", "SQN-B"):
        for key, sub in scopes[NAME].items():
            ci = bootstrap_final(scopes[ref][key], sub, metrics=CORE, **final["bootstrap"])
            paired.append(ci.assign(reference=ref, scope=key))
        print(f"Paired bootstrap against {ref} done", flush=True)
    paired = pd.concat(paired, ignore_index=True)

    history = read_json(SAC_RUN / "history.json")
    records, by_epoch, spread, nonfinite = stability(history)
    epochs = pd.DataFrame(history["epochs"]).drop(columns=["training_state"], errors="ignore")
    epochs["epoch"] += 1
    epochs["selected"] = epochs.epoch == sac["best"]["epoch"] + 1
    provenance = read_json(SAC_RUN / "provenance.json")
    sel = reranking()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    fig_path = OUT / "figures/sac_training.png"
    figure(history, records, fig_path)
    config = configuration_table(sac, sqn)
    for name, frame in (("configuration", config), ("metrics", scores), ("reference_reproduction", reproduction), ("quality", gate), ("paired", paired),
                        ("epochs", epochs), ("monitor_by_epoch", by_epoch), ("monitor_spread", spread)):
        frame.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / "manifest.json").write_text(json.dumps({
        "cut": "val", "users": len(users), "k": k, "split_fingerprint": data.split_fingerprint,
        "training": sac, "provenance": provenance, "sources": meta, "bootstrap": final["bootstrap"],
        "selection_ndcg_recorded": sac["best"]["ndcg"], "selection_ndcg_reloaded": observed,
        "monitor_nonfinite_values": nonfinite, "reward_sha256": _hash(REWARD),
    }, indent=2, allow_nan=False) + "\n")

    # Decision rule derived from #125 and ADR-010 (written after seeing validation figures): SAC moves to the central comparison only if it
    # passes the quality criterion and lowers the median |delta_u| against SASRec with a paired interval
    # excluding zero, while also beating the controls trained with the same reward (SQN-Bias, WeightedCE).
    glob = scores[scores.scope == "all"].set_index("model")
    bias = paired[(paired.metric == "abs_delta_median") & (paired.scope == "all")].set_index("reference")
    passes_quality = bool(gate.passes.all())
    lowers_vs_sasrec = bool(bias.loc["SASRec", "hi"] < 0)
    beats_controls = bool(glob.loc[NAME, ABS_LABEL] < min(glob.loc["SQN-Bias", ABS_LABEL],
                                                           glob.loc["WeightedCE", ABS_LABEL]))
    adopted = passes_quality and lowers_vs_sasrec and beats_controls

    tol = 100 * final["max_relative_ndcg_drop"]
    verdict = gate.merge(paired[(paired.reference == "SASRec") & (paired.metric == "abs_delta_median")]
                         [["scope", "estimate", "lo", "hi"]], left_on="group", right_on="scope")
    verdict["Δ nDCG relativo (%)"] = -100 * verdict.relative_drop
    verdict = verdict.rename(columns={"group": "grupo", "estimate": "Δ desajuste (pp)", "lo": "IC95% inf.",
                                      "hi": "IC95% sup.", "passes": f"cumple tolerancia {tol:g}%"})
    verdict = verdict[["grupo", "Δ nDCG relativo (%)", "Δ desajuste (pp)", "IC95% inf.", "IC95% sup.",
                       f"cumple tolerancia {tol:g}%"]]
    sqn_pairs = paired[(paired.reference == "SQN-B") & paired.metric.isin(["ndcg", "abs_delta_median"])
                       & (paired.scope == "all")][["metric", "estimate", "lo", "hi", "eligible_users"]]
    primary = scores[scores.scope == "all"].drop(columns=["scope"])
    groups = scores[scores.scope != "all"][["scope", "model", "nDCG@10", ABS_LABEL, "Median %ΔMedian"]]
    groups = groups.sort_values(["scope", "model"], kind="mergesort")
    base_bias = glob[ABS_LABEL]
    rr = sel.copy()
    rr["sin re-ranking: mediana abs Δ (%)"] = rr.model.map(
        {"SASRec": base_bias["SASRec"], "SQN-B": base_bias["SQN-B"], "WeightedCE": base_bias["WeightedCE"],
         NAME: base_bias[NAME]})
    rr = rr.rename(columns={"abs_delta": "con re-ranking: mediana abs Δ (%)", "ndcg": "con re-ranking: nDCG@10",
                            "drop_all": "caída nDCG global (fracción)", "n_passing": "λ que cumplen"})
    rr = rr[["model", "lambda", "λ que cumplen", "sin re-ranking: mediana abs Δ (%)",
             "con re-ranking: mediana abs Δ (%)", "con re-ranking: nDCG@10", "caída nDCG global (fracción)"]]
    hours = sac["seconds"] / 3600
    sqn_epochs = pd.read_csv(ROOT / "reports/f54_full/epochs.csv")
    sqn_hours = sqn_epochs[sqn_epochs.model == "relative_clipped_15pct"].elapsed_seconds.max() / 3600
    state = sac["checkpoint_training_state"]
    decision = (f"**{NAME} pasa a la comparación central.**" if adopted else
                f"**{NAME} no pasa a la comparación central.** Se registra la evidencia y no se abre un barrido "
                "adicional de T, semillas ni recompensas. Como SAC no se adopta como método principal, no corresponde "
                "la comparación γ = 0 frente a 0,5 dentro de SAC.")

    lines = [
        "# SAC frente a SQN con la recompensa recortada · #125", "",
        "Generado por `python -m src.report.sac_comparison`. Validación temporal, Top-10, semilla 42. "
        "Test no se usó para elegir nada.", "",
        "## Configuración", "",
        "SAC-Bias sigue a Xin et al. (2020), sección 3.2, con T = 384 actualizaciones de SQN antes de ponderar el "
        "actor por Q, el T elegido en el piloto B. Comparte con SQN-Bias los datos, la muestra de usuarios, la "
        "arquitectura, la recompensa recortada al 15 % (ADR-016), γ, el presupuesto máximo y la regla de selección. "
        "El script lo verifica antes de evaluar. Solo cambian las filas marcadas como mecanismo.", "",
        _table(config), "",
        f"SAC-Bias corrió {sac['epochs_run']} épocas en {hours:.2f} horas ({provenance['platform']}, "
        f"{sac['device']}) y paró por paciencia. El checkpoint es el de la época {sac['best']['epoch'] + 1}, con "
        f"{state['completed_updates']:,} actualizaciones, {state['weighted_updates']:,} de ellas con el actor "
        f"ponderado. SQN-Bias corrió 20 épocas en {sqn_hours:.2f} horas en otro equipo, así que el tiempo no "
        "compara costos de los métodos.", "",
        "## Sin re-ranking", "",
        "SAC-Bias, SASRec y SQN-B se reevaluaron desde sus listas en este equipo. SQN-Bias, SAC-B y WeightedCE "
        "vienen de sus reportes versionados (columna `source`), sin intervalos pareados frente a SAC-Bias. "
        f"Recargar el checkpoint reproduce el nDCG de selección ({observed:.6f}).", "",
        _table(primary), "",
        "Las listas de SASRec y SQN-B se regeneraron en este equipo desde sus checkpoints. Diferencia con las cifras "
        "versionadas en `reports/f121/metrics.csv`:", "",
        _table(reproduction), "",
        "### Frente a SASRec, por grupo", "",
        _table(verdict), "",
        "Las diferencias de desajuste son puntos porcentuales de la mediana de |Δ_u|; negativas son listas más "
        "cercanas al historial. Intervalos pareados por usuario (bootstrap), condicionados a una semilla.", "",
        "### Frente a SQN-B, global", "",
        _table(sqn_pairs), "",
        "### Por grupo, todos los modelos", "",
        _table(groups), "",
        "## Con el mismo re-ranking", "",
        "Re-ranking por mediana de #123 sobre el Top-100 de cada modelo, con la misma grilla de λ, la misma tolerancia "
        "frente a SASRec y la regla de selección de ADR-010 ([frontera de SAC-Bias](sac_comparison/reranking.md)). "
        "SQN-Bias no tiene frontera porque su checkpoint no está en este equipo.", "",
        _table(rr), "",
        "## Estabilidad y costo", "",
        f"Valores no finitos en la telemetría: {nonfinite}. Distribución de Q, pesos, pérdidas y gradientes sobre "
        f"{len(records):,} registros:", "",
        _table(spread), "",
        "![Entrenamiento de SAC-Bias](sac_comparison/figures/sac_training.png)", "",
        "[Promedios por época](sac_comparison/monitor_by_epoch.csv) · [Épocas](sac_comparison/epochs.csv)", "",
        "## Decisión", "",
        "Regla aplicada, a partir del criterio de cierre de #125 y de ADR-010. Se escribió después de ver las cifras "
        "de validación, así que es una propuesta para el equipo. SAC pasa a la comparación central solo si cumple el criterio "
        "de calidad, baja la mediana de |Δ_u| frente a SASRec con un intervalo pareado que excluye cero y además "
        "queda bajo los dos controles entrenados con la misma recompensa (SQN-Bias y WeightedCE).", "",
        f"- Cumple el criterio de calidad global y por grupo: {'sí' if passes_quality else 'no'}.",
        f"- Baja el desajuste frente a SASRec con IC excluyendo cero: {'sí' if lowers_vs_sasrec else 'no'} "
        f"({bias.loc['SASRec', 'estimate']:.2f} pp, IC [{bias.loc['SASRec', 'lo']:.2f}, {bias.loc['SASRec', 'hi']:.2f}]).",
        f"- Queda bajo SQN-Bias ({glob.loc['SQN-Bias', ABS_LABEL]:.2f}) y WeightedCE "
        f"({glob.loc['WeightedCE', ABS_LABEL]:.2f}): {'sí' if beats_controls else 'no'} "
        f"({NAME}: {glob.loc[NAME, ABS_LABEL]:.2f}).", "",
        decision, "",
        "## Límites", "",
        "- Una semilla por método; los intervalos miden variación entre usuarios, no entre entrenamientos.",
        "- Las comparaciones con SQN-Bias, SAC-B y WeightedCE no son pareadas.",
        "- El tiempo de entrenamiento depende del equipo y de la carga; no es una medida de costo del método.", "",
        "## Artefactos", "",
        "`reports/sac_comparison/`: configuración, métricas, criterio de calidad, intervalos pareados, épocas, "
        "telemetría, frontera de re-ranking y manifiesto con hashes. Checkpoint, listas y métricas por usuario: "
        f"`{SAC_RUN.relative_to(ROOT)}` y `{SAC_EVAL.relative_to(ROOT)}` (no versionados).", "",
    ]
    REPORT.write_text("\n".join(lines))
    print(_table(verdict), flush=True)
    print(decision, flush=True)


if __name__ == "__main__":
    run()
