"""Train/evaluate the independent GRU-CE baseline under ADR-007/010.

python -m src.models.gru_ce.train
python -m src.models.gru_ce.train --n-users 30 --n-val-users 40 --limit 256 --max-epochs 1 --run-dir /tmp/gru_smoke
python -m src.models.gru_ce.train --evaluate-run /tmp/gru_smoke --cut val --eval-limit 40 --run-dir /tmp/gru_smoke_eval
"""
import argparse
import json
from pathlib import Path
import numpy as np

from ...data.build import processed_dir
from ...data.loader import load_temporal_dataset
from ...eval.persist import save_run
from ...eval.runner import evaluate
from .recommender import GRUCERecommender, gru_train_config, load_gru_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--n-users", type=int)
    ap.add_argument("--n-val-users", type=int)
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--evaluate-run", type=Path, help="checkpoint run to evaluate, without fitting")
    ap.add_argument("--cut", choices=["val", "test"], default="val")
    ap.add_argument("--eval-limit", type=int, help="smoke only: first N evaluation users")
    args = ap.parse_args(argv)
    if args.cut != "val" and args.evaluate_run is None:
        ap.error("test is evaluation-only; pass --evaluate-run")
    if args.eval_limit is not None and (args.eval_limit < 1 or args.evaluate_run is None):
        ap.error("--eval-limit requires --evaluate-run and a positive count")
    cfg = load_gru_config(args.config)
    data = load_temporal_dataset(args.cut)
    base = processed_dir(data.cfg) / "runs/temporal" / args.cut
    if args.evaluate_run is None:
        overrides = {k: v for k,v in {"n_train_users":args.n_users,"n_val_users":args.n_val_users,
                     "max_epochs":args.max_epochs,"limit":args.limit,"batch_size":args.batch_size,
                     "seed":args.seed}.items() if v is not None}
        tcfg = gru_train_config(data.cfg, cfg, **overrides)
        arch = cfg["model"].copy();arch["window"] = arch.pop("window")
        run_dir = args.run_dir or base / "GRU_CE"
        rec = GRUCERecommender(**arch, train=tcfg, device=args.device, run_dir=run_dir, verbose=True).fit(data)
        print(f"GRU-CE: {rec.history['status']}; best={rec.history.get('best')}; artifacts={run_dir}")
    else:
        previous = json.loads((args.evaluate_run / "config.json").read_text())
        if previous["split_fingerprint"] != data.split_fingerprint:
            raise ValueError("checkpoint and evaluation split fingerprints differ")
        if args.eval_limit:
            data.eval_user_idx = np.asarray(data.eval_user_idx)[:args.eval_limit]
        run_dir = args.run_dir or base / "GRU_CE_eval"
        if run_dir.resolve() == args.evaluate_run.resolve():
            raise ValueError("evaluation output must not overwrite the checkpoint run")
        rec = GRUCERecommender.from_run(args.evaluate_run, device=args.device).fit(data)
        rec.set_history(data.history_csr)
        pu,recs = evaluate(rec,data,k=data.cfg["evaluation"]["k"],verbose=True)
        conf = {**previous, "cut":args.cut,"history":"train" if args.cut=="val" else "train+val",
                "users":len(data.eval_user_idx),"checkpoint_source":str(args.evaluate_run),
                "evaluation_suite":"ADR-010","device":rec.device}
        save_run(run_dir,data.eval_user_idx,recs,pu,conf)
        print(f"GRU-CE evaluation: {len(pu)} users; artifacts={run_dir}")
    return rec


if __name__ == "__main__":
    main()
