"""Evaluate full SAC-B against the existing SQN-B/SASRec checkpoints on validation.

python -m src.report.sac_b_full_compare --wait
Inference streams user histories; reference checkpoints are loaded, never trained.
"""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..eval.final import ABS_LABEL, FinalScorer, aggregate_final, scope_frames, quality_gate
from ..eval.final_statistics import bootstrap_final
from ..eval.persist import load_topk, save_run
from ..models.sac import SACRecommender
from ..models.sequential.data import SequenceStore
from ..models.sequential.recommender import SASRecRecommender
from ..models.sequential.train import _md5,samples
from ..models.sqn import SQNRecommender
from .final_metrics import _table


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wait_training(record):
    last_update=-1
    while True:
        p=Path(record)/"live.json"
        if not p.exists():raise ValueError("training telemetry does not exist")
        live=json.loads(p.read_text())
        if live.get("status")=="failed":raise RuntimeError(live.get("error","training failed"))
        n=live.get("training_state",{}).get("completed_updates",0)
        if n!=last_update:
            row=live.get("latest_batch",{})
            print(f"Monitor {live['updated_at']}: updates={n}, Q={row.get('q_sa_mean')}, negative={row.get('q_negative_fraction')}, validation={live['validation_rounded_from_stdout'][-1:]}",flush=True)
            last_update=n
        if live.get("training_complete"):
            if live["status"] not in ("ok","early_stop"):raise RuntimeError("no valid completed checkpoint")
            # Wait for the training process to release its GPU/data memory.
            try:os.kill(live["pid"],0)
            except ProcessLookupError:return
            time.sleep(3);continue
        try:os.kill(live["pid"],0)
        except ProcessLookupError:raise RuntimeError("training process ended without completion metadata")
        time.sleep(30)


def frozen_config(manifest):
    p=ROOT/"config/data.yaml"
    expected=manifest["provenance"]["source_sha256"]["config/data.yaml"]
    if sha(p)==expected:return yaml.safe_load(p.read_text())
    commit=manifest["provenance"]["base_commit"]
    if not re.fullmatch(r"[0-9a-f]{40}",commit):raise ValueError("invalid source commit")
    content=subprocess.check_output(["git","show",f"{commit}:config/data.yaml"],cwd=ROOT)
    if hashlib.sha256(content).hexdigest()!=expected:raise ValueError("frozen data configuration not available")
    return yaml.safe_load(content)


def validate_pair(reference,candidate):
    if reference["arch"]!=candidate["arch"] or reference["split_fingerprint"]!=candidate["split_fingerprint"]:
        raise ValueError("architecture or split differs")
    for key in ("reward","gamma","double_q","n_train_users","n_val_users","train_users_md5",
                "batch_size","max_epochs","patience","lr","seed","optimizer"):
        if reference["train"].get(key)!=candidate["train"].get(key):raise ValueError(f"training mismatch: {key}")
    if candidate["train"].get("warmup_updates")!=384 or candidate["train"].get("q_weight_mode")!="raw":
        raise ValueError("candidate is not the authorized T384/raw SAC")
    if candidate["status"] not in ("ok","early_stop") or not candidate["checkpoint_training_state"]["weighted_updates"]:
        raise ValueError("candidate is not a completed SAC checkpoint")


def evaluate_all(record,run_dir,cfg,device="mps",chunk=5000,batch=1000):
    data=load_temporal_dataset("val",cfg)
    users=np.asarray(data.eval_user_idx)
    sources={"SAC_B":Path(run_dir),"SQN_B":ROOT/"data/processed/runs/temporal/val/SQN",
             "SASRec":ROOT/"data/processed/runs/temporal/val/SASRec"}
    classes={"SAC_B":SACRecommender,"SQN_B":SQNRecommender,"SASRec":SASRecRecommender}
    conf={n:json.loads((p/"config.json").read_text()) for n,p in sources.items()}
    validate_pair(conf["SQN_B"],conf["SAC_B"])
    if any(c["split_fingerprint"]!=data.split_fingerprint for c in conf.values()):
        raise ValueError("checkpoint/evaluation split differs")
    hashes={n:sha(p/"model.pt") for n,p in sources.items()}
    out=Path(record)/"evaluation";out.mkdir(parents=True,exist_ok=True)
    predictions={};frames={};missing=[]
    for name in sources:
        path=out/name
        if (path/"config.json").exists() and (path/"topk.parquet").exists():
            old=json.loads((path/"config.json").read_text());u,r=load_topk(path)
            if old.get("checkpoint_sha256")!=hashes[name] or old["split_fingerprint"]!=data.split_fingerprint or not np.array_equal(u,users):
                raise ValueError("saved evaluation identity differs")
            predictions[name]=r
        else:
            predictions[name]=np.empty((len(users),10),dtype=np.int64);missing.append(name)
    models={}
    for start in range(0,len(users),chunk):
        if not missing:break
        group=users[start:start+chunk]
        store=SequenceStore.load(cfg,users=group)
        for name in missing:
            if name not in models:
                models[name]=classes[name].from_run(sources[name],store=store,device=device).fit(data)
            else:models[name].store=store
            for s in range(0,len(group),batch):
                predictions[name][start+s:start+s+min(batch,len(group)-s)]=models[name].recommend_batch(group[s:s+batch],10)
        print(f"Validation inference: {min(start+chunk,len(users))}/{len(users)} users, models={missing}",flush=True)
    scorer=FinalScorer(data)
    for name,r in predictions.items():
        frames[name]=scorer.score(r,users,10)
        c=conf[name]
        ec={**c,"cut":"val","history":"train","users":len(users),"users_md5":_md5(users),
            "evaluation_suite":"ADR-010","checkpoint_source":str(sources[name]),
            "checkpoint":str(sources[name]/"model.pt"),"checkpoint_sha256":hashes[name],"device":device}
        save_run(out/name,users,r,frames[name],ec)
    if any(sha(p/"model.pt")!=hashes[n] for n,p in sources.items()):raise RuntimeError("checkpoint changed during evaluation")
    for m in models.values():m.store=None
    models.clear();gc.collect()
    if torch.backends.mps.is_available():torch.mps.empty_cache()
    return data,conf,frames,hashes,sources


def report(record,run_dir,output=None,device="mps"):
    record,run_dir=Path(record),Path(run_dir)
    manifest=json.loads((record/"manifest.json").read_text());cfg=frozen_config(manifest)
    integrity=json.loads((run_dir/"sqn_reference_integrity.json").read_text())
    if not integrity["unchanged"]:raise ValueError("SQN reference integrity failed")
    data,conf,frames,hashes,sources=evaluate_all(record,run_dir,cfg,device)
    hist={n:json.loads((p/"history.json").read_text()) for n,p in sources.items()}
    output=Path(output) if output else ROOT/"reports/sac_b_full_comparison.md"
    output.parent.mkdir(parents=True,exist_ok=True)
    scores=[];scopes=[];paired=[]
    for name,f in frames.items():
        scores.append({"model":name,**aggregate_final(f)})
        for kind,scope,part in scope_frames(f):
            scopes.append({"model":name,"scope_kind":kind,"scope":scope,**aggregate_final(part)})
    stats=cfg["evaluation"]["final"]["bootstrap"]
    for kind,scope,part in scope_frames(frames["SAC_B"]):
        ref=frames["SQN_B"][frames["SQN_B"].user_idx.isin(part.user_idx)]
        b=bootstrap_final(ref,part,n_boot=stats["n_boot"],seed=stats["seed"],alpha=stats["alpha"])
        b.insert(0,"scope_kind",kind);b.insert(1,"scope",scope);paired.append(b)
        print(f"Paired bootstrap: {kind}/{scope}",flush=True)
    paired=pd.concat(paired,ignore_index=True);scores=pd.DataFrame(scores);scopes=pd.DataFrame(scopes)
    gates=[]
    for name in ("SQN_B","SAC_B"):
        g=quality_gate(frames["SASRec"],frames[name]);g.insert(0,"model",name);gates.append(g)
    gates=pd.concat(gates,ignore_index=True)
    reproduction=[]
    for name,c in conf.items():
        _,vu=samples(cfg,c["train"])
        observed=float(frames[name].set_index("user_idx").loc[vu].ndcg.mean())
        expected=c["best"]["ndcg"]
        reproduction.append({"model":name,"checkpoint_selection_users":len(vu),"training_best_ndcg":expected,
                             "reevaluated_ndcg":observed,"difference":observed-expected})
    reproduction=pd.DataFrame(reproduction)
    if (reproduction["difference"].abs()>1e-5).any():
        reproduction.to_csv(output.with_name(output.stem+"_checkpoint_validation_failed.csv"),index=False)
        raise ValueError("reevaluation does not reproduce checkpoint-selection quality")
    for suffix,df in (("summary",scores),("scopes",scopes),("paired",paired),("quality_gate",gates),("checkpoint_validation",reproduction)):
        df.to_csv(output.with_name(output.stem+"_"+suffix+".csv"),index=False)
    comp={"created_at":datetime.now(timezone.utc).isoformat(),"cut":"val","users":len(data.eval_user_idx),
          "checkpoints_sha256":hashes,"configuration":conf,"training_manifest":manifest,
          "sqn_reference_unchanged":True,"metrics":json.loads(scores.to_json(orient="records")),
          "quality_gate":json.loads(gates.to_json(orient="records")),"checkpoint_validation":json.loads(reproduction.to_json(orient="records"))}
    output.with_suffix(".json").write_text(json.dumps(comp,indent=2,allow_nan=False)+"\n")
    figure=output.parent/"figures"/(output.stem+".png");figure.parent.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for name in ("SQN_B","SAC_B"):
        h=hist[name];r=h["monitor"]["records"]
        axes[0,0].plot([e["epoch"]+1 for e in h["epochs"]],[e["ndcg"] for e in h["epochs"]],marker="o",ms=3,label=name)
        x=[e.get("update",e.get("t")) for e in r]
        axes[0,1].plot(x,[e.get("L_CE",e.get("L_s")) for e in r],label=name)
        axes[1,0].plot(x,[e["q_sa_mean"] for e in r],label=name)
        if name=="SAC_B":axes[1,1].plot(x,[100*e["weight_negative_fraction"] for e in r],label="SAC applied weights < 0")
    for ax,title,y in zip(axes.flat,["Checkpoint-selection validation (5000 users)","Unweighted CE","Critic values on logged actions","Negative actor weights"],["nDCG@10","CE","Mean Q(s,a)","Batch fraction (%)"]):
        ax.set(title=title,ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0,0].set_xlabel("Epoch");[ax.set_xlabel("Completed update") for ax in list(axes.flat)[1:]]
    fig.savefig(figure,dpi=150);plt.close(fig)
    primary=["model","nDCG@10","Recall@10",ABS_LABEL,"Median %ΔMedian","p25 %ΔMedian","p75 %ΔMedian"]
    core_pairs=paired[(paired.scope_kind=="global")&paired.metric.isin(["ndcg","recall","abs_delta_median","delta_median"])][["metric","estimate","lo","hi","eligible_users"]]
    group=scopes[scopes.scope_kind=="group"][["model","scope","usuarios","nDCG@10",ABS_LABEL,"Median %ΔMedian"]]
    training=pd.DataFrame([{"model":n,"epochs_run":len(hist[n]["epochs"]),"best_epoch_1based":hist[n]["best_epoch"]+1,
                            "status":hist[n]["status"],"hours":hist[n]["seconds"]/3600} for n in ("SQN_B","SAC_B")])
    lines=["# SAC-B T384 frente al SQN-B existente", "", "Generado por `src.report.sac_b_full_compare`. Solo validation, modelos entrenados con train; sin nueva evaluación ni decisiones con test.","",
           "## Configuración y entrenamiento", "", "Se conserva el checkpoint SQN-B existente. SAC usa B=(1,2), gamma0.5, la misma arquitectura, seed42, muestras de10000 usuarios train/5000 val, batch512, lr0.001 y máximo20 épocas/paciencia6. T384 se eligió como candidato en el piloto B. La selección usa nDCG de validation; por eso los intervalos siguientes están condicionados a esas decisiones y a una sola corrida por método.","",_table(training),"",
           "Se informa el número real de épocas: el mismo presupuesto máximo/parada no garantiza idénticas actualizaciones si una corrida para antes. Adam continuo y MSE completa conservan las adaptaciones declaradas en ADR-012. Q crudo no se recorta ni normaliza.","",
           "## Evaluación común", "",f"{len(data.eval_user_idx):,} usuarios, catálogo completo menos historial previo, Top10. Los tres checkpoints se reevaluaron en el mismo entorno, en bloques de historias; no se reentrenaron las referencias. Popularidad, perfiles, regiones, grupos y quintiles se fijan solo con train.","",_table(scores[primary]),"",
           "Diferencias pareadas SAC-B menos SQN-B. En magnitud del desajuste, valores negativos favorecen SAC; el signo de delta tiene referencia cero, no un objetivo de minimizarlo sin límite. IC95% por usuarios; no son variación entre semillas ni prueba causal o de no inferioridad:","",_table(core_pairs),"",
           "## Calidad por grupo y criterio acordado", "",_table(group),"",_table(gates),"",
           "El criterio de calidad mantiene caída relativa <=5% frente a SASRec globalmente y en los tres grupos. El CSV de scopes incluye grupo × quintil, elegibilidad y calidad regional; el CSV paired conserva los intervalos por scope y métricas regionales.","",
           f"![Entrenamiento y diagnóstico](figures/{figure.name})", "",
           "Una caída de la pérdida total no demuestra mejor recomendación: SAC cambia su escala al ponderar CE. Los pesos negativos invierten la contribución supervisada de esos ejemplos; su frecuencia y las curvas se conservan sin transformaciones silenciosas.","",
           "## Verificación y alcance", "",_table(reproduction),"",
           "La tabla anterior contrasta el checkpoint reevaluado en la muestra original de selección con la métrica de sus logs; cualquier diferencia queda visible. Los checkpoints y los archivos SQN-B de referencia conservan hashes. Las listas y métricas por usuario están en el directorio de evaluación del experimento y no reemplazan los archivos históricos.","",
           "Este contraste estudia el mecanismo con B, que no contiene señal anti-sesgo. Una mejora observada de desajuste no prueba por sí sola mitigación competitiva ni se transfiere automáticamente a otra recompensa. Faltan réplicas, recompensas anti-sesgo seleccionadas, el control supervisado y la comparación con re-ranking del alcance completo #125.","",
           "## Reproducción", "", "```bash", ".venv/bin/python -m src.report.sac_b_full_compare", "```", "",
           f"Entrenamiento: `{run_dir}`. Registro vivo/log: `{record}`. Checkpoints: `{hashes}`.",""]
    output.write_text("\n".join(lines));print(output);print(scores[primary].to_string(index=False));return comp


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--wait",action="store_true")
    ap.add_argument("--record-dir",type=Path,default=ROOT/"data/processed/runs/sac_b_full/T384_seed42")
    ap.add_argument("--run-dir",type=Path,default=ROOT/"data/processed/runs/temporal/val/SAC_B_T384_seed42")
    ap.add_argument("--output",type=Path)
    ap.add_argument("--device",choices=["cpu","mps","cuda"],default="mps")
    a=ap.parse_args()
    if a.wait:wait_training(a.record_dir)
    report(a.record_dir,a.run_dir,a.output,a.device)
