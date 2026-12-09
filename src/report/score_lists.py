"""F17: rescore the validation Top-10 lists behind every row of the paper's Table 5 and compare them
with the published figures in reports/entrega_3/generado/.

    python -m src.report.score_lists               # score every list present under data/processed/runs
    python -m src.report.score_lists --generate    # first build, on validation only, the lists that come
                                                   #   from code and versioned checkpoints: Random,
                                                   #   MostPopular, ItemKNN, SASRec and SQN-B

Only reads lists (topk.parquet), the temporal split and the versioned reports: never trains, never reads
the test cut and never writes versioned files. A row whose lists are absent is reported as missing; a row
whose figures differ makes the command exit with status 1.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

from ..data.build import processed_dir
from ..data.config import load_config
from ..data.loader import load_temporal_dataset
from ..eval import aggregate, aggregate_by_group, evaluate
from ..eval.final import FinalScorer
from ..eval.persist import load_topk, save_run
from . import paper_results as pr
from .final_metrics import _rel, reranked_runs

GEN = pr.REPORTS / "entrega_3" / "generado"
# Validation lists of each base row of Table 5, relative to data/processed/runs. Paths as recorded by the
# manifests of each experiment (final_metrics, f54_full, f64_full, f120, f121, sac_b_full, sac_comparison).
LISTS = {
    "random": "temporal/val/Random",
    "mostpop": "temporal/val/MostPopular",
    "itemknn": "temporal/val/ItemKNN",
    "gru": "temporal/val/GRU_CE_eval",
    "sasrec": "temporal/val/SASRec_eval",
    "sqnb": "temporal/val/SQN_eval",
    "clip": "f54_full/evaluation",
    "sym": "f64_full/evaluation_symmetric_ratio_15pct",
    "gamma0": "f120/evaluation/gamma0_relative_clipped_15pct",
    "wce": "f121/evaluation_relative_clipped_15pct_seed42",
    "sacb": "sac_b_full/T384_seed42/evaluation/SAC_B",
    "sacbias": "sac_clipped/eval_val_full_T384_seed42",
}
GROUPS = ("niche", "middle", "mainstream")
# The baselines' published figures come from final_metrics_val.md, rounded to 4 decimals.
TOL = 5e-5
GENERATED = ("Random", "MostPopular", "ItemKNN")


def rows(cfg):
    """(key, label, list directory) for every row of Table 5, in the paper's order."""
    runs = processed_dir(cfg) / "runs"
    reranked = {(r["frontier"].removesuffix(".json"), r["model"]): r["path"] for r in reranked_runs(cfg, pr.REPORTS)}
    out = []
    for key, label, _, kind, source, _ in pr.MODELS:
        path = reranked[source] if kind == "rr" else runs / LISTS[key]
        if kind == "rr":
            label = f"{label} + reordenamiento"
        out.append((key, label.replace("\\,\\%", " %").replace("$\\gamma=0$", "γ = 0"), path))
    return out


def score(path, scorer):
    """Global and per-group figures of one saved list, as Tables 5 and 6 report them."""
    users, recs = load_topk(path)
    per_user = scorer.score(recs, users)
    g, by = aggregate(per_user), aggregate_by_group(per_user)
    out = {"ndcg": g["nDCG@10"], "recall": g["Recall@10"], "abs_delta": g["Median abs %ΔMedian"],
           "delta": g["Median %ΔMedian"], "users": int(g["usuarios"])}
    for group in GROUPS:
        out[f"ndcg_{group}"] = by.loc[group, "nDCG@10"]
        out[f"abs_delta_{group}"] = by.loc[group, "Median abs %ΔMedian"]
    return out


def compare(scored, main, groups, tol=TOL):
    """Largest absolute difference between a rescored list and its published row (Tables 5 and 6)."""
    published = {c: main[c] for c in ("ndcg", "recall", "abs_delta", "delta")}
    for group in GROUPS:
        published[f"ndcg_{group}"] = groups[f"ndcg_{group}"]
        published[f"abs_delta_{group}"] = groups[f"abs_delta_{group}"]
    diff = max(abs(float(scored[c]) - float(v)) for c, v in published.items())
    return diff, diff <= tol


def generate(cfg):
    """Validation lists that come from code (baselines) and versioned checkpoints (SASRec, SQN-B)."""
    from .baselines_temporal import K, build_models, run_config, runs_dir
    from .sasrec_eval import evaluate_sasrec
    from .sqn_eval import evaluate_sqn

    d = load_temporal_dataset("val", cfg)
    models = build_models(cfg)
    for name in GENERATED:
        m, rdir = models[name], runs_dir(cfg) / "val" / name
        conf = run_config(name, m, d)
        if (rdir / "config.json").exists() and json.loads((rdir / "config.json").read_text()) == conf:
            print(f"{name}: reutilizada", flush=True)
            continue
        m.fit(d)
        m.set_history(d.history_csr)
        per_user, recs = evaluate(m, d, k=K, batch=1000, verbose=False, suite="legacy")
        save_run(rdir, d.eval_user_idx, recs, per_user, conf)
        print(f"{name}: generada", flush=True)
    evaluate_sasrec(cfg, "val")
    evaluate_sqn(cfg, "val")


def run(cfg=None, gen=GEN):
    cfg = cfg or load_config()
    main = pd.read_csv(gen / "resultados_principales.csv").set_index("key")
    groups = pd.read_csv(gen / "resultados_grupos.csv").set_index("key")
    d = load_temporal_dataset("val", cfg)
    scorer = FinalScorer(d)
    cohort = np.sort(d.eval_user_idx)
    out = []
    for key, label, path in rows(cfg):
        row = {"key": key, "modelo": label, "lista": _rel(path)}
        if not (path / "topk.parquet").exists():
            out.append({**row, "estado": "falta"})
            continue
        conf = json.loads((path / "config.json").read_text()) if (path / "config.json").exists() else {}
        if conf.get("split_fingerprint") not in (None, d.split_fingerprint):
            out.append({**row, "estado": "otra partición"})
            continue
        users, _ = load_topk(path)
        if not np.array_equal(np.sort(users), cohort):
            out.append({**row, "estado": "otra cohorte"})
            continue
        scored = score(path, scorer)
        diff, ok = compare(scored, main.loc[key], groups.loc[key])
        out.append({**row, "estado": "coincide" if ok else "difiere", "nDCG@10": scored["ndcg"],
                    "|Δu|": scored["abs_delta"], "dif. máx.": diff})
        print(f"{label}: {out[-1]['estado']}", flush=True)
    return pd.DataFrame(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--generate", action="store_true",
                    help="build the validation lists of Random, MostPopular, ItemKNN, SASRec and SQN-B first")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.generate:
        generate(cfg)
    res = run(cfg)
    with pd.option_context("display.max_colwidth", 60, "display.width", 200):
        print("\n" + res.drop(columns="key").to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    counts = res.estado.value_counts()
    print("\n" + ", ".join(f"{n} {estado}" for estado, n in counts.items()))
    return int(res.estado.isin(["difiere", "otra partición", "otra cohorte"]).any())


if __name__ == "__main__":
    sys.exit(main())
