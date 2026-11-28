"""Inspect a SAC dry run, verify supervised inference/re-ranking and generate evidence.

python -m src.report.sac_dry_run --run-dir data/processed/runs/sac_smoke/val/SAC_B_mps_seed42
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..eval.persist import load_topk
from ..models.sac import SACRecommender
from ..models.sqn.model import DoubleSQN
from ..rerank.adapter import candidate_pools, rerank_pools


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(run_dir, conf, device=None):
    users, expected = load_topk(run_dir)
    data = copy.copy(load_temporal_dataset("val"))
    if conf["cut"] != "val" or data.split_fingerprint != conf["split_fingerprint"]:
        raise ValueError("dry-run verification requires the same validation split")
    data.eval_user_idx = users
    rec = SACRecommender.from_run(run_dir, device=device or conf["device"]).fit(data)
    assert isinstance(rec.model, DoubleSQN)
    got = rec.recommend_batch(users, 10)
    reload_equal = bool(np.array_equal(got, expected))
    rec.model.eval()
    seq = torch.from_numpy(rec.store.eval_windows(users[:4], rec.cut, rec.window)).to(rec.device)
    with torch.no_grad():
        before = rec.model(seq).clone()
        bias = rec.model.a.q_head.bias.clone()
        rec.model.a.q_head.bias.add_(100.)
        unchanged = bool(torch.equal(before, rec.model(seq)))
        rec.model.a.q_head.bias.copy_(bias)
    ref = ROOT/"data/processed/runs/temporal/val/SQN/config.json"
    same_arch = conf["arch"] == json.loads(ref.read_text())["arch"] if ref.exists() else None
    if ref.exists(): assert same_arch, "SAC and SQN reference architectures differ"
    pools = candidate_pools(rec, users[:8], 100)
    pop = data.items.sort_values("item_idx").popularity.to_numpy()
    med = data.user_profiles.set_index("user_idx").loc[users[:8], "median_pop"].to_numpy()
    zero, _ = rerank_pools(pools, pop, med, 10, 0.)
    regular, _ = rerank_pools(pools, pop, med, 10, .1)
    zero_equal = bool(np.array_equal(zero, np.stack([ids[:10] for ids, _ in pools])))
    legal = all(len(set(row)) == 10 and not np.isin(row, data.history_csr[u].indices).any()
                for u, row in zip(users[:8], regular))
    out = {"architecture": "SASRec shared encoder + supervised head + linear Q, two alternating copies",
           "parameters": sum(p.numel() for p in rec.model.parameters()),
           "same_architecture_as_sqn_reference":same_arch,
           "supervised_inference_unchanged_by_q": unchanged,
           "checkpoint_reload_same_topk": reload_equal, "lambda_zero_same_pool_topk": zero_equal,
           "reranking_fixed_k_unique_unseen": bool(legal), "verified_users": len(users),
           "checkpoint_sha256": _sha(run_dir/"model.pt"),
           "warmup_sha256": _sha(run_dir/"warmup.pt") if (run_dir/"warmup.pt").exists() else None}
    assert reload_equal and unchanged and zero_equal and legal, out
    return out


def run(run_dir, output=None, device=None):
    run_dir = Path(run_dir)
    output = Path(output) if output else ROOT/"reports/sac_dry_run.md"
    conf = json.loads((run_dir/"config.json").read_text())
    hist = json.loads((run_dir/"history.json").read_text())
    integrity = json.loads((run_dir/"sqn_reference_integrity.json").read_text())
    assert integrity["unchanged"] and integrity["before"] == integrity["after"]
    verified = verify(run_dir, conf, device)
    records = hist["monitor"]["records"]
    assert {r["phase"] for r in records} == {"sqn", "sac"}
    assert hist["best"]["training_state"]["weighted_updates"] > 0
    source = {name: _sha(run_dir/name) for name in ("config.json", "history.json", "sqn_reference_integrity.json", "provenance.json")}
    summary = {"run_dir":str(run_dir),"source_sha256":source,"verification":verified,
               "provenance":json.loads((run_dir/"provenance.json").read_text()),
               "sqn_reference_unchanged":True,"state":hist["training_state"],"best":hist["best"],
               "phases":{}}
    for phase in ("sqn", "sac"):
        rows = [r for r in records if r["phase"] == phase]
        count = sum(r["steps"] for r in rows)
        summary["phases"][phase] = {"steps":count,"first":rows[0],"last":rows[-1],
            "mean_q_negative_fraction":sum(r["q_negative_fraction"]*r["steps"] for r in rows)/count,
            "finite_losses":all(np.isfinite(r[k]) for r in rows for k in ("L_CE","L_actor","L_TD")),
            "critic_gradient_present":all(r["grad_q_head"] > 0 for r in rows)}
    assert all(x["finite_losses"] and x["critic_gradient_present"] for x in summary["phases"].values())
    output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = output.with_suffix(".json")
    summary_path.write_text(json.dumps(summary,indent=2,allow_nan=False))
    figure = output.parent/"figures"/(output.stem+".png")
    figure.parent.mkdir(parents=True,exist_ok=True)
    fig, axes = plt.subplots(1,3,figsize=(13,3.6),layout="constrained")
    x = [r["update"] for r in records]
    for key,label in (("L_CE","CE"),("L_actor","Actor"),("L_TD","TD")):
        axes[0].plot(x,[r[key] for r in records],label=label)
    axes[0].set(ylabel="Loss",title="Loss components");axes[0].legend()
    axes[1].plot(x,[r["q_sa_mean"] for r in records]);axes[1].axhline(0,color="grey",lw=.6)
    axes[1].set(ylabel="Mean Q(s,a)",title="Critic on logged actions")
    axes[2].plot(x,[100*r["q_negative_fraction"] for r in records],label="Raw Q < 0")
    axes[2].plot(x,[100*r["weight_negative_fraction"] for r in records],label="Applied weight < 0")
    axes[2].set(ylabel="Batch fraction (%)",ylim=(-2,102),title="Sign diagnostics");axes[2].legend()
    for ax in axes:
        ax.axvline(conf["train"]["warmup_updates"]+.5,color="black",ls="--",lw=.8)
        ax.set_xlabel("Completed update")
        ax.grid(alpha=.2)
    fig.savefig(figure,dpi=150);plt.close(fig)
    lines=["# Dry run de SAC-Xin (#124)","", "Generado por `python -m src.report.sac_dry_run`. Prueba funcional en validation; no es una comparación final ni evidencia de mitigación.","",
           f"Corrida: `{run_dir}`. Dispositivo: `{conf['device']}`. Seed: {conf['seed']}.",
           f"Arquitectura: {conf['arch']}. Parámetros entre ambas redes: {verified['parameters']}.",
           f"Train: {conf['train']['n_train_users']} usuarios, límite {conf['train']['limit']} ejemplos por época, batch {conf['train']['batch_size']}; validation: {len(load_topk(run_dir)[0])} usuarios.",
           f"Reward: {conf['train']['reward']}; gamma={conf['train']['gamma']}; warm-up={conf['train']['warmup_updates']}; estado={hist['status']}; tiempo trainer={hist['seconds']:.2f} s.","",
           "## Comportamiento observado", "", "| Fase | Actualizaciones | CE inicial → final | Actor inicial → final | TD inicial → final | Q negativos promedio |", "|---|---:|---:|---:|---:|---:|"]
    for phase,p in summary["phases"].items():
        a,b=p["first"],p["last"]
        lines.append(f"| {phase} | {p['steps']} | {a['L_CE']:.4f} → {b['L_CE']:.4f} | {a['L_actor']:.4f} → {b['L_actor']:.4f} | {a['L_TD']:.4f} → {b['L_TD']:.4f} | {100*p['mean_q_negative_fraction']:.2f}% |")
    lines += ["", f"Estado final de actualizaciones: `{hist['training_state']}`.",
              f"Checkpoint elegido: época {hist['best']['epoch']} (índice desde 0), nDCG@10={hist['best']['ndcg']:.6f}; estado del checkpoint: `{conf['checkpoint_training_state']}`.","",
              "Las pérdidas cambian de escala al activar Q: una caída del total no demuestra mejora de recomendación. Los Q negativos se conservan y registran; no se aplicaron recortes, normalización ni desplazamientos. La recompensa de estas transiciones es fija y no evalúa una política nueva.","",
              f"![Pérdidas y signo de Q](figures/{figure.name})", "", "## Verificaciones sobre el checkpoint", ""]
    for k,v in verified.items(): lines.append(f"- {k}: `{v}`")
    lines += ["- Checkpoint/config/history del SQN de referencia: hashes sin cambios antes y después del entrenamiento.","",
              "## Alcance", "", "La corrida cruzó ambas fases y el crítico recibió gradientes en ellas. Las métricas de esta muestra y presupuesto no son comparables con las corridas finales de SASRec/SQN. No se probó aún una recompensa anti-sesgo ni robustez entre semillas. El warm-up y presupuesto de este dry run no están seleccionados como hiperparámetros finales; tampoco lo está T=1000 de la configuración inicial. La recarga verifica inferencia, no resume exacto del optimizador.","",
              f"Detalle y hashes de entradas: `{summary_path.name}`. Regenerar con:","", "```bash",f".venv/bin/python -m src.report.sac_dry_run --run-dir {run_dir}","```", ""]
    output.write_text("\n".join(lines))
    print(output)
    print(json.dumps({"verification":verified,"state":hist["training_state"],
                      "phases":{k:{x:v[x] for x in ("steps","mean_q_negative_fraction","finite_losses","critic_gradient_present")} for k,v in summary["phases"].items()}},indent=2))
    return summary


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir",required=True,type=Path)
    ap.add_argument("--output",type=Path)
    ap.add_argument("--device",choices=["cpu","mps","cuda"])
    args=ap.parse_args()
    run(args.run_dir,args.output,args.device)
