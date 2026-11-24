"""Generate the B-only SAC calibration report from fixed-budget saved runs.

python -m src.report.sac_b_pilot_report --run-dir data/processed/runs/sac_b_pilot/v1
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..eval.final import ABS_LABEL, aggregate_final, quality_gate, scope_frames
from ..eval.final_statistics import bootstrap_final, CORE
from ..eval.persist import load_topk
from ..models.sac import SACRecommender
from ..models.sequential.data import SequenceStore
from ..models.sqn import SQNRecommender
from .final_metrics import _table


def _sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _by_network(state):
    return {n:sum(p.get(n,0) for p in state["updates_by_phase_and_network"].values()) for n in ("a","b")}


def report(base,output=None):
    base=Path(base);output=Path(output) if output else ROOT/"reports/sac_b_pilot.md"
    manifest=json.loads((base/"manifest.json").read_text());spec=manifest["spec"]
    integrity=json.loads((base/"reference_integrity.json").read_text())
    if not integrity["unchanged"]:raise ValueError("original SQN integrity failed")
    source_current=all(_sha(ROOT/p)==h for p,h in manifest["provenance"]["source_sha256"].items())
    if not source_current:raise ValueError("training source changed since this pilot")
    train_names=["SQN_B_control"]+[f"SAC_B_T{n}" for n in spec["warmup_updates"]]
    context_names=["SQN_B_existing","SASRec_existing"]
    frames={};configs={};histories={};rows=[];epoch_rows=[];scope_rows=[]
    for name in train_names+context_names:
        path=base/name
        c=json.loads((path/"config.json").read_text());configs[name]=c
        f=pd.read_parquet(path/"per_user.parquet").sort_values("user_idx").reset_index(drop=True)
        if frames and not f.user_idx.equals(next(iter(frames.values())).user_idx):
            raise ValueError("cohort differs between models")
        frames[name]=f
        for kind,scope,part in scope_frames(f):
            scope_rows.append({"model":name,"scope_kind":kind,"scope":scope,**aggregate_final(part)})
        point=aggregate_final(f)
        row={"model":name,"role":"budget_matched" if name in train_names else "context_larger_budget",
             "nDCG@10":point["nDCG@10"],"Recall@10":point["Recall@10"],ABS_LABEL:point[ABS_LABEL],
             "Median %ΔMedian":point["Median %ΔMedian"],"users":len(f)}
        if name in train_names:
            h=json.loads((path/"history.json").read_text());histories[name]=h
            if h["training_state"]["completed_updates"]!=manifest["total_updates"]:raise ValueError("unequal budgets")
            for key,value in spec["train"].items():
                if c["train"][key]!=value:raise ValueError(f"training mismatch: {name}/{key}")
            if c["train"]["reward"]!=spec["reward"] or c["train"]["gamma"]!=spec["gamma"]:
                raise ValueError("reward/gamma mismatch")
            if c["arch"]!=configs[train_names[0]]["arch"]:raise ValueError("architecture mismatch")
            if c["checkpoint_training_state"]["completed_updates"]<spec["train"]["selection_start_update"]:
                raise ValueError("checkpoint selected outside common window")
            if name.startswith("SAC") and c["checkpoint_training_state"]["weighted_updates"]<1:
                raise ValueError("SAC checkpoint has no weighted updates")
            records=h["monitor"]["records"]
            applied=[r for r in records if r["phase"]==("sac" if name.startswith("SAC") else "sqn")]
            steps=sum(r["steps"] for r in applied)
            row.update(warmup=c["train"].get("warmup_updates",0),completed_updates=h["training_state"]["completed_updates"],
                       weighted_updates=h["training_state"]["weighted_updates"],best_epoch_1based=h["best_epoch"]+1,
                       last_epoch_ndcg=h["epochs"][-1]["ndcg"],trainer_seconds=h["seconds"],
                       mean_raw_q_negative_fraction=sum(r["q_negative_fraction"]*r["steps"] for r in applied)/steps,
                       mean_applied_negative_fraction=sum(r["weight_negative_fraction"]*r["steps"] for r in applied)/steps,
                       last_q_mean=records[-1]["q_sa_mean"],last_CE=records[-1]["L_CE"],
                       finite_losses=all(r[k] is not None and np.isfinite(r[k]) for r in records for k in ("L_CE","L_actor","L_TD")))
            for e in h["epochs"]:
                epoch_rows.append({"model":name,**{k:v for k,v in e.items() if k!="training_state"}})
        else:
            row.update(original_n_train_users=c["train"]["n_train_users"],original_max_epochs=c["train"]["max_epochs"])
        rows.append(row)
    digests={configs[n]["train"]["initial_state_sha256"] for n in train_names}
    counts=[_by_network(histories[n]["training_state"]) for n in train_names]
    if len(digests)!=1 or not all(c==counts[0] for c in counts):raise ValueError("initial state or per-copy budget differs")
    snapshots={}
    for warm in spec["warmup_updates"]:
        a=torch.load(base/"SQN_B_control"/f"snapshot_{warm}.pt",map_location="cpu",weights_only=True)
        b=torch.load(base/f"SAC_B_T{warm}"/"warmup.pt",map_location="cpu",weights_only=True)
        snapshots[str(warm)]={"bitwise_equal":all(torch.equal(v,b[k]) for k,v in a.items()),
                              "max_absolute_difference":max(float((v-b[k]).abs().max()) for k,v in a.items())}
        del a,b;gc.collect()
    # Checkpoint reload on the exact pilot cohort; no new fitting.
    data=copy.copy(load_temporal_dataset("val"));users=frames[train_names[0]].user_idx.to_numpy()
    if data.split_fingerprint!=manifest["split_fingerprint"]:raise ValueError("split changed")
    data.eval_user_idx=users;store=SequenceStore.load(data.cfg,users=users)
    reloads={}
    for name in train_names:
        cls=SACRecommender if name.startswith("SAC") else SQNRecommender
        rec=cls.from_run(base/name,store=store,device=configs[name]["device"]).fit(data)
        saved_users,expected=load_topk(base/name)
        reloads[name]=bool(np.array_equal(rec.recommend_batch(saved_users,10),expected))
        del rec;gc.collect()
        if torch.backends.mps.is_available():torch.mps.empty_cache()
    if not all(reloads.values()):raise ValueError("reload changed recommendations")
    paired=[]
    for name in train_names[1:]:
        for kind,scope,part in scope_frames(frames[name]):
            if kind=="group_history":continue
            reference=frames[train_names[0]]
            reference=reference[reference.user_idx.isin(part.user_idx)]
            b=bootstrap_final(reference,part,**spec["bootstrap"],metrics=list(CORE))
            b.insert(0,"model",name);b.insert(1,"scope_kind",kind);b.insert(2,"scope",scope)
            paired.append(b)
    pairs=pd.concat(paired,ignore_index=True)
    gates=[]
    for name in train_names:
        g=quality_gate(frames["SASRec_existing"],frames[name]);g.insert(0,"model",name);gates.append(g)
    gates=pd.concat(gates,ignore_index=True)
    summary=pd.DataFrame(rows);epochs=pd.DataFrame(epoch_rows);scopes=pd.DataFrame(scope_rows)
    diagnostics=pd.concat([pd.DataFrame(h["monitor"]["records"]).assign(model=n) for n,h in histories.items()],ignore_index=True)
    probes=pd.concat([pd.DataFrame(h["monitor"]["probes"]).assign(model=n) for n,h in histories.items()],ignore_index=True)
    ref_history=json.loads((ROOT/"data/processed/runs/temporal/val/SQN/history.json").read_text())
    ref_config=configs["SQN_B_existing"]
    first_log=[r["step"] for r in ref_history["log"] if r["epoch"]==0]
    low=max(first_log);high=low+ref_config["train"]["log_every"]-1
    full_epochs=ref_config["epochs_run"]
    projections={n:{"lower_hours":histories[n]["seconds"] / manifest["total_updates"] * low * full_epochs / 3600,
                    "upper_hours":histories[n]["seconds"] / manifest["total_updates"] * high * full_epochs / 3600}
                 for n in train_names}
    budget={"historical_sqn_hours":ref_history["seconds"]/3600,"reference_steps_per_epoch_bounds":[low,high],
            "reference_epochs":full_epochs,"rough_full_budget_scaling":projections,
            "caveat":"Trainer includes validation/checkpoints/diagnostics; tests ran concurrently during part of the pilot. Full data/validation costs differ; this is not a runtime guarantee."}
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix,df in [("summary",summary),("epochs",epochs),("scopes",scopes),("paired",pairs),("quality_context",gates),("diagnostics",diagnostics),("probes",probes)]:
        df.to_csv(output.with_name(output.stem+"_"+suffix+".csv"),index=False)
    proof={"run_dir":str(base),"manifest":manifest,"sqn_reference_unchanged":True,"source_matches_current":source_current,
           "initial_state_equal":len(digests)==1,"network_update_counts":counts[0],"warmup_snapshots":snapshots,
           "reload_same_topk":reloads,"budget":budget,"models":json.loads(summary.to_json(orient="records")),
           "checkpoint_sha256":{n:_sha(base/n/"model.pt") for n in train_names},
           "artifact_sha256":{n:{f:_sha(base/n/f) for f in ("config.json","history.json","per_user.parquet","topk.parquet")} for n in train_names}}
    output.with_suffix(".json").write_text(json.dumps(proof,indent=2,allow_nan=False)+"\n")
    figure=output.parent/"figures"/(output.stem+".png");figure.parent.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout="constrained")
    for name,h in histories.items():
        e=h["epochs"];r=h["monitor"]["records"];p=h["monitor"]["probes"]
        label=name.replace("_B_"," ").replace("_"," ")
        axes[0,0].plot([x["completed_updates"] for x in e],[x["ndcg"] for x in e],marker="o",label=label)
        axes[0,1].plot([x["update"] for x in r],[x["L_CE"] for x in r],label=label)
        axes[1,0].plot([x["update"] for x in r],[100*x["q_negative_fraction"] for x in r],label=label)
        axes[1,1].plot([x["update"] for x in p],[x["grad_actor"]/max(x["grad_TD"],1e-12) for x in p],marker="o",label=label)
    for ax,title,y in zip(axes.flat,["Validation quality","Unweighted prediction loss","Negative raw Q on logged actions","Actor / TD encoder-gradient norm"],["nDCG@10","CE","Batch fraction (%)","Gradient norm ratio"]):
        ax.axvline(spec["train"]["selection_start_update"],color="grey",ls="--",lw=.8)
        ax.set(title=title,xlabel="Completed update",ylabel=y);ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[1,1].set_yscale("log");fig.savefig(figure,dpi=150);plt.close(fig)
    core=summary[summary.role=="budget_matched"].copy()
    display=core[["model","nDCG@10","Recall@10",ABS_LABEL,"Median %ΔMedian","mean_raw_q_negative_fraction","trainer_seconds"]].copy()
    display["Q negativos (%)"]=100*display.pop("mean_raw_q_negative_fraction")
    context=summary[summary.role!="budget_matched"][["model","nDCG@10","Recall@10",ABS_LABEL,"original_n_train_users","original_max_epochs"]]
    nd=pairs[(pairs.scope_kind=="global")&(pairs.metric=="ndcg")][["model","estimate","lo","hi","eligible_users"]]
    group=scopes[(scopes.scope_kind=="group")&(scopes.model.isin(train_names))][["model","scope","usuarios","nDCG@10",ABS_LABEL,"Median %ΔMedian"]]
    lines=["# Prepiloto SAC con B (#125, avance parcial)","", "Generado por `src.report.sac_b_pilot_report`. Solo validation; una semilla. Esta calibración no incorpora mitigación ni completa la comparación final.","",
           "## SQN-B ya estaba entrenado", "", "Se reutilizó el checkpoint existente como contexto, sin volver a entrenarlo. Hashes de model/config/history sin cambios. Su presupuesto y el de SASRec son mayores que los de las corridas nuevas; no atribuir esas brechas al mecanismo SAC.","",_table(context),"",
           "## Diseño fijado antes de resultados", "",f"Configuración: `{spec}`. Mismo estado inicial, muestras, moneda/actualizaciones por copia y ventana de selección; {manifest['total_updates']} actualizaciones por corrida. Conteos finales por red: `{counts[0]}`.","",
           f"Coincidencia de snapshots SQN frente a warm-up SAC: `{snapshots}`. Recarga de Top-K: `{reloads}`.","",
           "El estado inicial coincide exactamente. Los snapshots posteriores de MPS presentan diferencias numéricas pequeñas incluso antes del cambio de fase; no se afirma identidad bit a bit de toda la trayectoria. El control transparente fue verificado bit a bit en CPU. Esta variación de entrenamiento no queda cubierta por el bootstrap de usuarios.","",
           "## Corridas de presupuesto comparable", "",_table(display),"",
           "Q negativos es el promedio de la fracción por batch en fase SAC; en el control SQN cubre toda la corrida y sus Q no ponderan CE. Los promedios abarcan ventanas distintas: retrasar SAC evita usar pesos tempranos, sin demostrar que cambie por sí mismo la trayectoria del crítico. El monitor promedia estadísticas por paso; no es una proporción de usuarios. Los tiempos del trainer incluyen validaciones/checkpoints/sondas; hubo verificaciones concurrentes durante parte del piloto. No son un benchmark puro de GPU.","",
           "Diferencia pareada de nDCG: SAC menos control SQN; IC95% por usuarios, sin variación de semillas ni ajuste por comparaciones exploratorias:","",_table(nd),"",
           "## Grupos de usuario", "",_table(group),"",
           "El CSV de scopes conserva además grupo × quintil de historial, elegibilidad y calidad regional de la suite final. Las regiones y perfiles se fijaron solo con train.","",
           f"![Calidad, CE y diagnóstico de Q](figures/{figure.name})", "",
           "La línea vertical marca el inicio común de selección; las curvas anteriores también se registran. El total de pérdida no es comparable entre SQN y SAC porque el segundo pondera CE. Un Q negativo invierte la contribución supervisada de ese ejemplo; aquí se registra sin recortarlo ni desplazar la recompensa.","",
           "## Alcance y siguiente paso", "", "El control permite interpretar diferencias a igual presupuesto. Los modelos existentes sirven como contexto y la regla de caída relativa <=5% frente a SASRec se conserva en quality_context.csv; su mayor presupuesto y la cohorte piloto impiden presentar este análisis como validación final. Los checkpoints seleccionados pueden preceder a la última época: comparar summary/epochs y sus estados guardados.","",
           "No se amplía automáticamente la grilla. Esta evidencia informa warm-up/escala/presupuesto con B; no congela una configuración para una recompensa distinta. #49/#50, #56/#57 y #64 siguen definiendo la mitigación; #127/control ponderado y #123/frontera siguen requeridos para el alcance completo de #125. Test no se usó.","",
           "## Presupuesto para planificar corridas", "",
           f"SQN-B existente registró {budget['historical_sqn_hours']:.2f} horas. Escalar solo por actualizaciones al mismo máximo de {full_epochs} épocas da estas referencias aproximadas:","",
           _table(pd.DataFrame([{"model":n,**v} for n,v in projections.items()])),"",
           "Son extrapolaciones, no tiempos garantizados: cambian tamaño de train/validation, carga del equipo y costo de preparación. Usar el manifiesto para repartir corridas y medir una época en cada equipo. Estos pilotos no equivalen al entrenamiento completo.","",
           "## Reproducción", "", "```bash", ".venv/bin/python -m src.report.sac_b_pilot --device mps", f".venv/bin/python -m src.report.sac_b_pilot_report --run-dir {base}","```", "",
           "El runner reutiliza solo corridas completas con hashes/spec/split idénticos. No reanuda optimizadores ni sobrescribe resultados parciales. Los CSV/JSON contienen detalle, configuración y hashes; los checkpoints y listas permanecen en data/processed según la política del repo.",""]
    output.write_text("\n".join(lines));print(output);print(display.to_string(index=False));print(nd.to_string(index=False))
    return proof


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir",type=Path,default=ROOT/"data/processed/runs/sac_b_pilot/v1")
    ap.add_argument("--output",type=Path)
    args=ap.parse_args();report(args.run_dir,args.output)
