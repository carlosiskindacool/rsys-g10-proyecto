"""Entrena/evalúa el control supervisado ponderado (F10.10, #127) con el protocolo temporal de SASRec.

python -m src.models.weighted_ce.train --dry-run --device cpu
python -m src.models.weighted_ce.train --reward-config config/reward_relative_clipped.yaml --run-dir <run>
python -m src.models.weighted_ce.train --evaluate-run <run> --cut val --run-dir <evaluation>

Sin --reward-config se usa B (`sequential.sqn.reward`). Selección del checkpoint solo en val (ADR-007).
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from ...data.build import processed_dir
from ...data.config import ROOT
from ...data.loader import load_temporal_dataset
from ...eval.persist import save_run
from ...eval.runner import evaluate
from ..sequential.train import train_config
from ..sqn.profile_reward import read_profile_reward
from .recommender import WeightedCERecommender, load_weighted_ce_config

SOURCES = ["src/models/weighted_ce/loss.py", "src/models/weighted_ce/recommender.py",
           "src/models/weighted_ce/train.py", "src/models/sqn/data.py", "src/models/sqn/profile_reward.py",
           "src/models/sequential/train.py", "src/models/sequential/recommender.py",
           "src/models/sequential/sasrec.py", "config/data.yaml", "config/weighted_ce.yaml"]


def _empty_output(path):
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"output directory is not empty: {path}; choose a separate run directory")


def _provenance(argv, device, config_path, reward_path):
    files = SOURCES + [str(p) for p in (config_path, reward_path) if p is not None]
    sha = {}
    for p in files:
        path = Path(p) if Path(p).is_absolute() else ROOT / p
        sha[str(p)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"base_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": sha, "python": platform.python_version(), "torch": str(torch.__version__),
            "platform": platform.platform(), "requested_device": device,
            "arguments": list(sys.argv[1:] if argv is None else argv)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="weighting config (default config/weighted_ce.yaml)")
    ap.add_argument("--reward-config", type=Path, help="ADR-015 profile reward; default B")
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--dry-run", action="store_true", help="small real training run on a user sample")
    for flag in ("n-users", "n-val-users", "max-epochs", "limit", "batch-size", "seed", "patience", "log-every"):
        ap.add_argument("--" + flag, type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--evaluate-run", type=Path)
    ap.add_argument("--cut", choices=["val", "test"], default="val")
    ap.add_argument("--eval-limit", type=int)
    args = ap.parse_args(argv)
    if args.reward_config and args.evaluate_run:
        ap.error("checkpoint evaluation uses its saved reward and weighting")
    if args.cut != "val" and args.evaluate_run is None:
        ap.error("test is evaluation-only; pass --evaluate-run")
    if args.eval_limit is not None and (args.eval_limit < 1 or args.evaluate_run is None):
        ap.error("--eval-limit requires --evaluate-run and a positive count")
    if args.dry_run and args.evaluate_run:
        ap.error("--dry-run is a training mode")
    data = load_temporal_dataset(args.cut)
    base = processed_dir(data.cfg) / "runs/temporal" / args.cut
    if args.evaluate_run is None:
        spec = load_weighted_ce_config(args.config)
        reward = read_profile_reward(args.reward_config) if args.reward_config else None
        values = {"n_train_users": args.n_users, "n_val_users": args.n_val_users, "max_epochs": args.max_epochs,
                  "limit": args.limit, "batch_size": args.batch_size, "seed": args.seed, "patience": args.patience,
                  "log_every": args.log_every, "lr": args.lr}
        selected = data.cfg["sequential"]["selected"]
        overrides = {"batch_size": selected["batch_size"], "lr": selected["lr"]}
        if args.dry_run:
            overrides.update(n_train_users=80, n_val_users=80, max_epochs=2, limit=2048,
                             batch_size=32, log_every=8)
        overrides.update(spec.get("train") or {})
        overrides.update({k: v for k, v in values.items() if v is not None})
        tcfg = train_config(data.cfg, **overrides)
        run_dir = args.run_dir or (processed_dir(data.cfg) / "runs/weighted_ce_smoke" / args.cut /
                                   f"WeightedCE_seed{tcfg['seed']}_{args.device}" if args.dry_run
                                   else base / "WeightedCE")
        _empty_output(run_dir)
        provenance = _provenance(argv, args.device, args.config, args.reward_config)
        rec = WeightedCERecommender(train=tcfg, run_dir=run_dir, device=args.device, reward=reward,
                                    weighting=spec["weighting"], verbose=True).fit(data)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
        print(f"WeightedCE: {rec.history['status']}; best={rec.history.get('best')}; artifacts={run_dir}")
        if rec.history["status"] not in ("ok", "early_stop") or not rec.history.get("best"):
            raise RuntimeError("WeightedCE run did not produce a valid selected checkpoint; inspect history.json")
    else:
        previous = json.loads((args.evaluate_run / "config.json").read_text())
        if previous["split_fingerprint"] != data.split_fingerprint:
            raise ValueError("checkpoint and evaluation split fingerprints differ")
        if args.eval_limit:
            data.eval_user_idx = np.asarray(data.eval_user_idx)[:args.eval_limit]
        run_dir = args.run_dir or base / "WeightedCE_eval"
        if run_dir.resolve() == args.evaluate_run.resolve():
            raise ValueError("evaluation must not overwrite the training run")
        _empty_output(run_dir)
        rec = WeightedCERecommender.from_run(args.evaluate_run, device=args.device).fit(data)
        rec.set_history(data.history_csr)
        pu, recs = evaluate(rec, data, k=data.cfg["evaluation"]["k"], verbose=True)
        conf = {**previous, "cut": args.cut, "history": "train" if args.cut == "val" else "train+val",
                "users": len(data.eval_user_idx), "checkpoint_source": str(args.evaluate_run),
                "evaluation_suite": "ADR-010", "device": rec.device}
        save_run(run_dir, data.eval_user_idx, recs, pu, conf)
        print(f"WeightedCE evaluation: {len(pu)} users; artifacts={run_dir}")
    return rec


if __name__ == "__main__":
    main()
