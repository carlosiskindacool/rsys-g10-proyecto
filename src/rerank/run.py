"""Generate/freeze candidate scores and verify median reranking on validation.

    python -m src.rerank.run --model SASRec
    python -m src.rerank.run --model SQN
    python -m src.rerank.run --candidates <previous-output-directory>

F12.2 frontier (config with `lambdas`; full cohort, outputs in runs/rerank_frontier/):

    python -m src.rerank.run --model SASRec --config config/rerank_frontier.yaml
    python -m src.rerank.run --model SQN --config config/rerank_frontier.yaml
"""
import argparse
import hashlib
import importlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.final import FinalScorer, aggregate_final
from ..eval.persist import save_run
from ..models.sequential.data import SequenceStore
from .adapter import candidate_pools, rerank_pools
from .core import normalize_scores, optimize_median


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):h.update(b)
    return h.hexdigest()


def load_snapshot(path, data):
    path = Path(path)
    meta = json.loads((path / "candidate_config.json").read_text())
    if meta["split_fingerprint"] != data.split_fingerprint or meta["cut"] != data.cut:
        raise ValueError("candidate snapshot cut/train fingerprint mismatch")
    if sha256(path / "candidates.parquet") != meta["candidates_sha256"]:
        raise ValueError("candidate snapshot hash mismatch")
    table = pd.read_parquet(path / "candidates.parquet").sort_values(["user_idx","candidate_rank"])
    users, pools = [], []
    for u, rows in table.groupby("user_idx", sort=True):
        ids, raw = rows.item_idx.to_numpy(), rows.raw_score.to_numpy()
        if len(np.unique(ids)) != len(ids) or not np.array_equal(rows.candidate_rank, np.arange(1,len(rows)+1)):
            raise ValueError("malformed candidate ranks/items")
        if not np.allclose(normalize_scores(raw), rows.q, rtol=1e-12, atol=1e-14):
            raise ValueError("candidate q does not match the declared conditional softmax")
        expected_pop = data.items.set_index("item_idx").loc[ids,"popularity"].to_numpy()
        if not np.array_equal(expected_pop, rows.popularity):
            raise ValueError("candidate popularity does not match train")
        if np.asarray(data.history_csr[np.repeat(u,len(ids)),ids]).any():
            raise ValueError("snapshot includes seen items")
        users.append(u);pools.append((ids,raw))
    return np.asarray(users,np.int64),pools,meta


def freeze_snapshot(path, users, pools, data, meta):
    sizes=np.asarray([len(ids) for ids,_ in pools],dtype=np.int64)
    if len(users)!=len(pools) or not len(users) or (sizes<1).any():
        raise ValueError("one nonempty pool per user required")
    ids=np.concatenate([x[0] for x in pools])
    raw=np.concatenate([x[1] for x in pools])
    q=np.concatenate([normalize_scores(x[1]) for x in pools])
    pop=data.items.sort_values("item_idx").popularity.to_numpy(float)
    # Column arrays keep full-cohort Top-100 persistence bounded; avoid a Python
    # dict for each of the roughly 11.6 million candidate rows.
    pd.DataFrame({"user_idx":np.repeat(users,sizes),
                  "candidate_rank":np.concatenate([np.arange(1,size+1) for size in sizes]),
                  "item_idx":ids,"raw_score":raw,"q":q,"popularity":pop[ids]}).to_parquet(
                      path/"candidates.parquet",index=False)
    meta.update(candidates_sha256=sha256(path/"candidates.parquet"),users=int(len(users)))
    (path/"candidate_config.json").write_text(json.dumps(meta,indent=2,default=str)+"\n")


def lambda_grid(settings):
    """(lambdas, mode). A config declaring `lambdas` is an F12.2 frontier run; otherwise smoke.

    The frontier grid is fixed in its config before results; it must include 0 so the
    canonical base is reproduced and checked inside every frontier.
    """
    if "lambdas" in settings:
        grid,mode=[float(x) for x in settings["lambdas"]],"frontier"
        if 0. not in grid:raise ValueError("frontier lambdas must include 0 (canonical base check)")
    else:
        grid,mode=[float(x) for x in settings["smoke_lambdas"]],"smoke"
    if not grid or len(set(grid))!=len(grid) or any(not np.isfinite(x) or x<0 for x in grid):
        raise ValueError("lambdas must be a nonempty list of unique finite nonnegative values")
    return grid,mode


def run(model="SASRec", checkpoint=None, model_class=None, candidates=None, config=None, limit=None,
        output=None, report=None, cut="val", device=None):
    config=Path(config) if config else ROOT/"config/rerank.yaml"
    settings=yaml.safe_load(config.read_text())
    lambdas,mode=lambda_grid(settings)
    if settings["normalization"]!="pool_softmax":raise ValueError("unsupported score normalization")
    if settings["candidate_order"]!="score_desc_item_idx_asc":raise ValueError("unsupported candidate ordering")
    if settings["selection_order"]!="q_desc_raw_desc_item_idx_asc":raise ValueError("unsupported selection ordering")
    if settings["population_order"]!="popularity_asc_item_idx_asc":raise ValueError("unsupported population ordering")
    k,n=int(settings["k"]),int(settings["n_candidates"])
    if n<k:raise ValueError("n_candidates must be >= k")
    cfg=load_config();data=load_temporal_dataset(cut,cfg)
    dest=Path(output) if output else None
    generation_seconds=0.
    if candidates:
        users,pools,meta=load_snapshot(candidates,data)
        if meta["k"]!=k:raise ValueError("snapshot K differs from config")
        if meta["n_candidates"]!=n:raise ValueError("snapshot N differs from config; keep normalization/pool fixed")
        model=meta["model"]
    else:
        # Frontier configs default to the whole cohort (users: 0); smoke keeps its fixed subset.
        count=(settings["smoke_users"] if mode=="smoke" else int(settings.get("users",0))) if limit is None else limit
        if count < 0:raise ValueError("limit must be nonnegative; zero explicitly means the whole cohort")
        if settings["batch_size"] < 1:raise ValueError("batch_size must be positive")
        users=np.sort(np.asarray(data.eval_user_idx,dtype=np.int64))
        if count:users=users[:count]
        if model_class:
            module,name=model_class.split(":");klass=getattr(importlib.import_module(module),name)
        elif model=="SASRec":
            from ..models.sequential import SASRecRecommender as klass
        elif model=="SQN":
            from ..models.sqn import SQNRecommender as klass
        else:raise ValueError("unknown model: supply --model-class module:Class")
        checkpoint=Path(checkpoint) if checkpoint else ROOT/"data/processed/runs/temporal/val"/model
        dev=device or settings["device"]
        store=SequenceStore.load(cfg,users=users)
        base=klass.from_run(checkpoint,store=store,device=dev).fit(data).set_history(data.history_csr)
        start=time.perf_counter();pools=[]
        for i in range(0,len(users),settings["batch_size"]):
            pools.extend(candidate_pools(base,users[i:i+settings["batch_size"]],n))
        generation_seconds=time.perf_counter()-start
        meta={"model":model,"cut":cut,"k":k,"n_candidates":n,"split_fingerprint":data.split_fingerprint,
              "checkpoint":str(checkpoint),"checkpoint_sha256":sha256(checkpoint/"model.pt"),
              "checkpoint_config_sha256":sha256(checkpoint/"config.json"),"normalization":settings["normalization"],
              "candidate_order":settings["candidate_order"],"population_order":settings["population_order"],"selection_order":settings["selection_order"],
              "score_head":"supervised","device":dev,"settings":settings,"generation_seconds":generation_seconds,
              "platform":platform.platform(),"config_sha256":sha256(config)}
    if not len(users):raise ValueError("empty candidate cohort")
    if any(len(ids)<k for ids,_ in pools):raise ValueError("fewer than K eligible candidates; cannot evaluate fixed-K lists")
    dest=dest if dest is not None else ROOT/"data/processed/runs"/f"rerank_{mode}"/cut/model
    dest.mkdir(parents=True,exist_ok=True)
    freeze_snapshot(dest,users,pools,data,meta)
    (dest/"rerank_settings.json").write_text(json.dumps({"settings":settings,"config_sha256":sha256(config)},indent=2)+"\n")
    pop=data.items.sort_values("item_idx").popularity.to_numpy(float)
    med=data.user_profiles.set_index("user_idx").loc[users,"median_pop"].to_numpy(float)
    scorer=FinalScorer(data);summaries=[];timings=[]
    base_recs=np.stack([ids[:k] for ids,_ in pools])
    base_metrics=scorer.score(base_recs,users,k)
    base_conf={"model":f"{model}+median_base","cut":cut,"k":k,"split_fingerprint":data.split_fingerprint,
               "users":len(users),"source_candidates":str(dest),"candidate_config":meta,"lambda":0.,
               "normalization":"pool_softmax","reranking_settings":settings,
               "reranking_config_sha256":sha256(config),"reranking":"base order only"}
    save_run(dest/"base",users,base_recs,base_metrics,base_conf)
    summaries.append({"lambda":"base",**aggregate_final(base_metrics,k)})
    for lam in lambdas:
        start=time.perf_counter();recs,results=rerank_pools(pools,pop,med,k,float(lam));elapsed=time.perf_counter()-start
        if lam==0 and not np.array_equal(recs,base_recs):raise AssertionError("lambda=0 changed the canonical base")
        if any(r.objective+1e-12<r.baseline_objective for r in results):raise AssertionError("optimizer worsened its objective")
        metrics=scorer.score(recs,users,k)
        conf={**base_conf,"model":f"{model}+median_lambda{lam:g}","lambda":float(lam),"reranking":"exact central pair in declared pool"}
        out=dest/f"lambda_{lam:g}";save_run(out,users,recs,metrics,conf)
        details=pd.DataFrame({"user_idx":users,"status":[r.status for r in results],
                              "objective":[r.objective for r in results],"baseline_objective":[r.baseline_objective for r in results],
                              "pairs":[r.pairs_evaluated for r in results],"delta_percent":[r.delta_percent for r in results]})
        details.to_parquet(out/"optimizer_details.parquet",index=False)
        summaries.append({"lambda":float(lam),**aggregate_final(metrics,k)})
        timings.append({"phase":f"{mode}_rerank","N":n,"lambda":float(lam),"users":len(users),"seconds":elapsed,"ms_per_user":1000*elapsed/len(users)})
    bench_n=min(len(users),int(settings["benchmark_users"]))
    if bench_n<1:raise ValueError("benchmark_users must be positive")
    for size in settings["benchmark_sizes"]:
        if size<k or size>n:continue
        start=time.perf_counter()
        for (ids,raw),m in zip(pools[:bench_n],med[:bench_n]):
            optimize_median(ids[:size],normalize_scores(raw[:size]),pop[ids[:size]],m,k,settings["benchmark_lambda"],ranking_scores=raw[:size])
        elapsed=time.perf_counter()-start
        timings.append({"phase":"optimizer_size_benchmark","N":size,"lambda":settings["benchmark_lambda"],"users":bench_n,"seconds":elapsed,"ms_per_user":1000*elapsed/bench_n})
    pd.DataFrame(timings).to_csv(dest/"benchmark.csv",index=False)
    pd.DataFrame(summaries).to_csv(dest/"summary.csv",index=False)
    # Frontier runs keep their per-model technical note next to the artifacts; the versioned
    # smoke reports are never overwritten. F12.2 selection lives in reports/reranking.md.
    default_report=dest/"run_report.md" if mode=="frontier" else ROOT/"reports"/f"rerank_optimizer_smoke_{model.lower()}.md"
    target=Path(report) if report else default_report
    summary=pd.DataFrame(summaries)[["lambda",f"nDCG@{k}",f"Recall@{k}","Median abs %ΔMedian","Median %ΔMedian"]]
    def table(frame):
        return "\n".join(["| "+" | ".join(frame.columns)+" |","|"+"---|"*len(frame.columns)]+["| "+" | ".join(f"{v:.6g}" if isinstance(v,(float,np.floating)) else str(v) for v in row)+" |" for row in frame.itertuples(index=False,name=None)])
    replay_note="Snapshot reutilizado: no se ejecutó inferencia en esta corrida." if candidates else "Scores generados desde el checkpoint en esta corrida."
    config_label=str(config.resolve().relative_to(ROOT)) if config.resolve().is_relative_to(ROOT) else str(config)
    intro=(f"Corrida de frontera F12.2 con `{config_label}`: lambdas {lambdas}, fijadas antes de los resultados.\n"
           "Nota técnica por modelo; la frontera, el criterio de calidad y la selección están en reports/reranking.md."
           if mode=="frontier" else
           "Es una prueba funcional y de costo, no la frontera F12.2\nni evidencia de mejora generalizable.")
    target.write_text(f'''# Verificación del re-ranking por mediana — {model}

Generado por `python -m src.rerank.run --model {model}`. Corte {cut}; {len(users)} usuarios
deterministas del conjunto elegible. {intro} N={n} está predeclarado en {config_label}.

Objetivo exacto en el pool: suma q - lambda * abs(mediana(P(lista))-mediana_historial) / mediana_historial.
q = softmax de logits supervisados **condicional al pool**. Al cambiar N cambia la normalización;
lambda no se interpreta como automáticamente comparable entre N/modelos. El benchmark de tamaños
mide costo, no selecciona N por calidad. La optimalidad no cubre todo el catálogo ni nDCG real.

## Métricas de la prueba

Magnitud (Median abs %ΔMedian) ↓ en porcentaje; signo con referencia 0; nDCG/Recall ↑.
Base y lambda=0 usan idéntico pool: q descendente, logit raw descendente si q empata por
precisión/underflow, y finalmente item_idx ascendente. La completación usa el mismo desempate.
Esto puede diferir de torch.topk histórico en empates exactos, que no se reutiliza como base aquí.

{table(summary)}

## Costo medido del optimizador

{table(pd.DataFrame(timings))}

Generación de candidatos medida aparte: {generation_seconds:.6g} s. {replay_note} Plataforma: {platform.platform()}.
Las mediciones son de este piloto/hardware, no proyecciones garantizadas de la cohorte completa.

## Artefactos y reproducibilidad

`{dest}` contiene candidatos con logits/q/popularidad, hash y configuración del checkpoint,
base y listas por lambda, métricas por usuario, detalles del optimizador y benchmark.csv.
La mediana/perfiles/popularidad vienen solo de train. Se excluye todo lo visto antes del corte.
Perfiles indefinidos vuelven a base; pools con menos de K se rechazan para evaluación fija.
Los valores lambda {"de smoke " if mode=="smoke" else ""}están fijados en config; no se seleccionan con estas cifras.
''')
    print(target,flush=True)
    return dest,target


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="SASRec");p.add_argument("--checkpoint",type=Path)
    p.add_argument("--model-class");p.add_argument("--candidates",type=Path);p.add_argument("--config",type=Path)
    p.add_argument("--limit",type=int);p.add_argument("--output",type=Path);p.add_argument("--report",type=Path)
    p.add_argument("--cut",choices=["val","test"],default="val");p.add_argument("--device")
    run(**vars(p.parse_args()))


if __name__=="__main__":main()
