"""F8.6. Evaluate the five frozen SQN runs on the common pilot validation cohort."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..data.config import ROOT
from ..eval.final import ABS_LABEL, FinalScorer, aggregate_final, quality_gate, scope_frames
from ..eval.final_statistics import bootstrap_final
from ..data.loader import load_temporal_dataset
from ..eval.persist import load_topk
from .final_metrics import _hash, _table


def read(path):
    return json.loads(path.read_text())


def check_run(case, config, history, calibration, control):
    protocol = calibration["protocol"]
    expected = dict(seed=protocol["seed"], lr=protocol["lr"], batch_size=protocol["batch_size"],
                    gamma=protocol["gamma"], double_q=protocol["double_q"], limit=protocol["decisions_per_epoch"],
                    max_epochs=protocol["epochs"], n_train_users=protocol["train_users"],
                    n_val_users=protocol["validation_users"], reward=case["reward"])
    train = config["train"]
    if any(train[key] != value for key, value in expected.items()):
        raise ValueError(f"frozen training protocol mismatch: {case['name']}")
    if (config["model"] != "SQN" or config["cut"] != "val" or config["status"] != "ok"
            or config["epochs_run"] != expected["max_epochs"] or config["split_fingerprint"] != calibration["split"]
            or config["history"] != "train" or not config["exclude_seen"] or config["k"] != 10):
        raise ValueError(f"incomplete or incompatible run: {case['name']}")
    shared_arch = {k:calibration["architecture"][k] for k in ("window","d","layers","heads","dropout")}
    if (any(config["arch"][k] != v for k,v in shared_arch.items()) or train.get("next_topk") is not None
            or train["optimizer"] != "adam" or train["eval_every"] != 1
            or config["users"] != protocol["validation_users"]):
        raise ValueError("architecture, optimization or evaluation protocol mismatch")
    for key in ("arch", "users_md5", "split_fingerprint"):
        if config[key] != control[key]:
            raise ValueError(f"unmatched {key}")
    if {k:v for k,v in train.items() if k!="reward"} != {k:v for k,v in control["train"].items() if k!="reward"}:
        raise ValueError("training configuration differs beyond reward")
    epochs = history["epochs"]
    if (len(epochs) != expected["max_epochs"] or not np.isfinite([e["ndcg"] for e in epochs]).all()
            or history["best_epoch"] != epochs[int(np.argmax([e["ndcg"] for e in epochs]))]["epoch"]):
        raise ValueError("checkpoint selection differs from frozen rule")


def run():
    calibration_dir = ROOT/"reports/f54_calibration"
    calibration = read(calibration_dir/"manifest.json")
    p = calibration["protocol"]
    data = load_temporal_dataset("val")
    scorer = FinalScorer(data)
    base = ROOT/"data/processed/runs/f54"
    ref_dir = ROOT/"data/processed/runs/temporal/val/SASRec_eval"
    baseline_config = read(base/"B/config.json")
    eligible = np.sort(data.eval_user_idx)
    cohort = np.sort(np.random.default_rng(p["seed"]+1).choice(eligible,p["validation_users"],replace=False))
    train_users = np.sort(np.random.default_rng(p["seed"]).choice(eligible,p["train_users"],replace=False))
    assert hashlib.sha256(train_users.astype(np.int64).tobytes()).hexdigest() == calibration["users_sha256"]
    assert hashlib.md5(train_users.astype(np.int64).tobytes()).hexdigest() == baseline_config["train"]["train_users_md5"]
    ref_cfg = read(ref_dir/"config.json")
    assert ref_cfg["split_fingerprint"] == data.split_fingerprint == calibration["split"]
    assert ref_cfg["model"] == "SASRec" and ref_cfg["cut"]=="val" and ref_cfg["exclude_seen"]
    ref_users, ref_lists = load_topk(ref_dir)
    ix = np.searchsorted(ref_users,cohort)
    assert np.array_equal(ref_users[ix],cohort)
    frames = {"SASRec":scorer.score(ref_lists[ix],cohort,10)}
    gates, estimates, paired, diagnostics, epochs, results = [], [], [], [], [], []
    hashes = {"SASRec_eval_topk":_hash(ref_dir/"topk.parquet"),
              "calibration":_hash(calibration_dir/"manifest.json")}
    for case in calibration["cases"]:
        name = case["name"]
        folder=base/name
        conf,hist=read(folder/"config.json"),read(folder/"history.json")
        check_run(case,conf,hist,calibration,baseline_config)
        users,recs=load_topk(folder)
        assert np.array_equal(users,cohort)
        frame = scorer.score(recs,users,10)
        frames[name]=frame
        assert np.isclose(frame.ndcg.mean(),conf["best"]["ndcg"])
        hashes[name]={f:_hash(folder/f) for f in ("model.pt","config.json","history.json","topk.parquet","per_user.parquet")}
        summary=aggregate_final(frame)
        b=aggregate_final(frames["B"])
        row=dict(case=name,alpha=case["alpha"],best_epoch=hist["best_epoch"]+1,
                 ndcg=summary["nDCG@10"],recall=summary["Recall@10"],abs_delta=summary[ABS_LABEL],
                 difference_pp=summary[ABS_LABEL]-b[ABS_LABEL],signed_delta=summary["Median %ΔMedian"])
        for reference in ("SASRec","B"):
            gate=quality_gate(frames[reference],frame,data.cfg["evaluation"]["final"]["max_relative_ndcg_drop"])
            gates.append(gate.assign(case=name,reference=reference))
            row["passes_"+reference]=bool(gate.passes.all())
        results.append(row)
        for e in hist["epochs"]:
            epochs.append(dict(case=name,epoch_1based=e["epoch"]+1,**e))
        mon=pd.DataFrame(hist["monitor"]["records"])
        probe=pd.DataFrame(hist["monitor"]["probes"])
        if not np.isfinite(mon[["L_s","L_Q","q_sa_p99","grad_total"]]).all().all():
            raise ValueError("nonfinite diagnostics")
        diagnostics.append(dict(case=name,seconds=hist["seconds"],updates=calibration["total_updates"],
                                epoch1_seconds=hist["epochs"][0]["seconds"],ce_last_window=mon.L_s.iloc[-1],
                                td_last_window=mon.L_Q.iloc[-1],max_window_q99=mon.q_sa_p99.max(),
                                max_window_grad=mon.grad_total.max(),max_probe_td_grad=probe.grad_LQ.max(),
                                reward_window_min=mon.reward_mean.min(),reward_window_max=mon.reward_mean.max()))
        if name != "B":
            base_scopes={(s,g):f for s,g,f in scope_frames(frames["B"])}
            for scope,group,sub in scope_frames(frame):
                if scope in ("global","group"):
                    ci=bootstrap_final(base_scopes[scope,group],sub,metrics=["abs_delta_median","ndcg"],
                                       **data.cfg["evaluation"]["final"]["bootstrap"])
                    paired.append(ci.assign(case=name,scope=group))
    for name,frame in frames.items():
        for scope,group,sub in scope_frames(frame):
            estimates.append(dict(case=name,scope=scope,stratum=group,**aggregate_final(sub)))
    reports=ROOT/"reports"
    dest=reports/"f54_pilot"
    dest.mkdir(exist_ok=True)
    tables={"results":pd.DataFrame(results),"quality":pd.concat(gates),"paired":pd.concat(paired),
            "strata":pd.DataFrame(estimates),"training":pd.DataFrame(diagnostics),"epochs":pd.DataFrame(epochs)}
    for key,table in tables.items():
        table.to_csv(dest/(key+".csv"),index=False)
    provenance=dict(training_commit="2e72cff", split=calibration["split"], hashes=hashes,
                    cohort_sha256=hashlib.sha256(cohort.astype(np.int64).tobytes()).hexdigest(),
                    device=baseline_config["device"], seed=p["seed"], train_users=p["train_users"],
                    val_users=len(cohort), updates_per_run=calibration["total_updates"],
                    updates_a=calibration["updates_a"],updates_b=calibration["updates_b"])
    (dest/"manifest.json").write_text(json.dumps(provenance,indent=2)+"\n")
    outcome=tables["results"]
    acceptable=outcome[(outcome.case!="B") & (outcome.difference_pp<0) & outcome.passes_SASRec]
    decision=("Ninguna candidata reduce el desajuste global frente a B cumpliendo el límite de calidad acordado."
              if acceptable.empty else "Mejor punto admisible: "+acceptable.sort_values("abs_delta").iloc[0]["case"])
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name,frame in tables["epochs"].groupby("case",sort=False):
        axes[0].plot(frame.epoch_1based,frame.ndcg,label=name)
        axes[1].plot(frame.epoch_1based,frame.median_abs_delta,label=name)
    axes[0].set(xlabel="Época",ylabel="nDCG@10")
    axes[1].set(xlabel="Época",ylabel="Mediana de |Δ| (%)")
    axes[1].legend(fontsize=7)
    fig.savefig(dest/"validation.png",dpi=140)
    plt.close(fig)
    bias_groups=tables["paired"].query('metric == "abs_delta_median"').pivot(index="case",columns="scope",values="estimate").reset_index()
    groups=tables["quality"].pivot(index=["reference","case"],columns="group",values="relative_drop").reset_index()
    global_pairs=tables["paired"].query('scope == "all" and metric == "abs_delta_median"')[["case","estimate","lo","hi"]]
    ref_ndcg=frames["SASRec"].ndcg.mean()
    base_ndcg=frames["B"].ndcg.mean()
    lines=["# Piloto SQN de recompensas de popularidad · #54","",decision,"",
           f"Validación pareada sobre {len(cohort)} usuarios. Semilla 42, seis épocas, Top-10 original, "
           "mejor época por nDCG@10. El desajuste es la mediana entre usuarios de la desviación absoluta "
           "porcentual respecto a su historial. difference_pp es candidata menos SQN-B del mismo piloto.",
           "",_table(outcome),"","## Calidad global y por grupo","",
           "Caída relativa en fracción respecto a cada referencia (negativa = mejora). "
           "ADR-010 requiere ≤0,05 frente al SASRec de referencia en las cuatro columnas. "
           "Se muestran también los cambios frente al control SQN-B entrenado con el mismo presupuesto. "
           "El SASRec histórico usó 10.000 usuarios de train; todas las métricas aquí usan los mismos 1.000 usuarios de validación.",
           "",_table(groups),"","## Cambio del desajuste por grupo","",
           "Diferencia de medianas de |Δ| frente a SQN-B, en puntos porcentuales; valores negativos indican menor desajuste.",
           "",_table(bias_groups),"","IC 95% de la diferencia global en puntos porcentuales, bootstrap pareado sobre usuarios:", "",
           _table(global_pairs), "",
           f"SASRec obtiene {ref_ndcg:.5f} de nDCG global en esta cohorte y el control B {base_ndcg:.5f}. "
           "La brecha ya aparece con la recompensa de relevancia. El presupuesto y la muestra de entrenamiento de SASRec y del piloto difieren, "
           "por lo que la comparación con B es la que permite estudiar el cambio de recompensa en condiciones pareadas.",
           "","## Entrenamiento","",_table(tables["training"]),"",
           "![Validación por época](f54_pilot/validation.png)","",
           "Los monitores registran ventanas de 25 pasos y sondas de gradiente cada 50. "
           "Los [rangos de reward por transición](f54_calibration/distributions.csv) corresponden a estos mismos ejemplos. "
           "Las tablas incluyen [grupos, quintiles y métricas regionales](f54_pilot/strata.csv), "
           "[bootstrap pareado frente a B](f54_pilot/paired.csv) y [huellas de checkpoints y listas](f54_pilot/manifest.json). "
           "Los IC cuantifican variación entre usuarios con el checkpoint seleccionado sobre esta muestra. "
           "La incertidumbre entre semillas y el efecto en test quedan abiertos.","",
           "Reproducir con los [cinco comandos congelados](f54_calibration/README.md) y "
           "`.venv/bin/python -m src.report.reward_study`.",""]
    (reports/"reward_study.md").write_text("\n".join(lines))
    print(decision)
    print(outcome.to_string(index=False))


if __name__=="__main__":
    run()
