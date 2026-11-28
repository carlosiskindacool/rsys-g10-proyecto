"""Train/evaluate SAC-Xin with the existing temporal protocol.

python -m src.models.sac.train --dry-run --device cpu
python -m src.models.sac.train --config config/sac.yaml
python -m src.models.sac.train --evaluate-run <run> --cut val --run-dir <evaluation>
"""
import argparse
from ..sqn.profile_reward import read_profile_reward
import hashlib
import json
import platform
import subprocess
import sys
import torch
from pathlib import Path

import numpy as np

from ...data.build import processed_dir
from ...data.config import ROOT
from ...data.loader import load_temporal_dataset
from ...eval.persist import save_run
from ...eval.runner import evaluate
from .recommender import SACRecommender, load_sac_config, sac_train_config


def _method_params(spec, *, reward):
    """SAC parameters from the config; an explicit --reward-config replaces the config reward."""
    params = dict(spec["sac"])
    if reward is not None:
        params.pop("reward", None)
    return params


def _empty_output(path):
    if path.exists() and any(path.iterdir()):
        raise ValueError(f"output directory is not empty: {path}; choose a separate run directory")


def _reference_hashes(data):
    base = processed_dir(data.cfg) / "runs/temporal/val/SQN"
    return {name: hashlib.sha256((base/name).read_bytes()).hexdigest()
            for name in ("model.pt", "config.json", "history.json") if (base/name).exists()}


def _provenance(argv, device):
    paths = ["src/models/sac/loss.py", "src/models/sac/monitor.py", "src/models/sac/recommender.py",
             "src/models/sac/train.py", "src/models/sqn/model.py", "src/models/sqn/loss.py",
             "src/models/sqn/data.py", "src/models/sqn/profile_reward.py", "src/models/sequential/train.py",
             "src/models/sequential/recommender.py", "src/models/sequential/sasrec.py", "config/data.yaml"]
    return {"base_commit": subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "source_sha256": {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
            "python":platform.python_version(), "torch":str(torch.__version__), "platform":platform.platform(),
            "requested_device":device,"arguments":list(sys.argv[1:] if argv is None else argv)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reward-config", type=Path, help="train with an ADR-015 profile reward in a separate --run-dir")
    ap.add_argument("--config", type=Path)
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--dry-run", action="store_true", help="small real training run crossing SQN and SAC phases")
    for flag in ("n-users", "n-val-users", "max-epochs", "limit", "batch-size", "seed", "patience", "log-every",
                 "warmup-updates", "selection-start-update"):
        ap.add_argument("--" + flag, type=int)
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--td-weight", type=float)
    ap.add_argument("--negative-q", choices=["allow", "error"])
    ap.add_argument("--evaluate-run", type=Path)
    ap.add_argument("--cut", choices=["val", "test"], default="val")
    ap.add_argument("--eval-limit", type=int)
    args = ap.parse_args(argv)
    if args.reward_config and not args.run_dir:
        ap.error("--reward-config requires a separate --run-dir")
    if args.reward_config and args.evaluate_run:
        ap.error("checkpoint evaluation uses its saved reward")
    reward = read_profile_reward(args.reward_config) if args.reward_config else None
    if args.cut != "val" and args.evaluate_run is None:
        ap.error("test is evaluation-only; pass --evaluate-run")
    if args.eval_limit is not None and (args.eval_limit < 1 or args.evaluate_run is None):
        ap.error("--eval-limit requires --evaluate-run and a positive count")
    if args.dry_run and args.evaluate_run:
        ap.error("--dry-run is a training mode")
    spec = load_sac_config(args.config)
    data = load_temporal_dataset(args.cut)
    base = processed_dir(data.cfg) / "runs/temporal" / args.cut
    if args.evaluate_run is None:
        values = {"n_train_users": args.n_users, "n_val_users": args.n_val_users, "max_epochs": args.max_epochs,
                  "limit": args.limit, "batch_size": args.batch_size, "seed": args.seed, "patience": args.patience,
                  "log_every": args.log_every, "lr": args.lr, "selection_start_update": args.selection_start_update}
        overrides = ({"n_train_users": 80, "n_val_users": 80, "max_epochs": 2, "limit": 2048,
                      "batch_size": 32, "log_every": 8} if args.dry_run else {})
        overrides.update({k: v for k, v in values.items() if v is not None})
        tcfg = sac_train_config(data.cfg, spec, **overrides)
        params = _method_params(spec, reward=reward)
        if args.dry_run: params["warmup_updates"] = 16
        params.update({k: v for k, v in {"warmup_updates": args.warmup_updates,
                      "negative_q": args.negative_q, "td_weight": args.td_weight}.items() if v is not None})
        monitor = {"enabled": True, "every": 1, "probe_every": 8} if args.dry_run else spec["monitor"]
        run_dir = args.run_dir or (processed_dir(data.cfg) / "runs/sac_smoke" / args.cut /
                    f"SAC_B_seed{tcfg['seed']}_{args.device}" if args.dry_run else base / "SAC")
        _empty_output(run_dir)
        provenance = _provenance(argv, args.device)
        reference_before = _reference_hashes(data)
        rec = SACRecommender(train=tcfg, run_dir=run_dir, device=args.device, reward=reward, gamma=args.gamma,
                             monitor=monitor, verbose=True, **params).fit(data)
        (run_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
        reference_after = _reference_hashes(data)
        integrity = {"before": reference_before, "after": reference_after,
                     "unchanged": reference_before == reference_after}
        (run_dir / "sqn_reference_integrity.json").write_text(json.dumps(integrity, indent=2))
        if not integrity["unchanged"]:
            raise RuntimeError("SQN reference artifacts changed during the SAC run")
        print(f"SAC: {rec.history['status']}; best={rec.history.get('best')}; artifacts={run_dir}")
        if rec.history["status"] not in ("ok", "early_stop") or not rec.history.get("best"):
            raise RuntimeError("SAC run did not produce a valid selected checkpoint; inspect history.json")
    else:
        previous = json.loads((args.evaluate_run / "config.json").read_text())
        if previous["split_fingerprint"] != data.split_fingerprint:
            raise ValueError("checkpoint and evaluation split fingerprints differ")
        if args.eval_limit:
            data.eval_user_idx = np.asarray(data.eval_user_idx)[:args.eval_limit]
        run_dir = args.run_dir or base / "SAC_eval"
        if run_dir.resolve() == args.evaluate_run.resolve():
            raise ValueError("evaluation must not overwrite the training run")
        _empty_output(run_dir)
        rec = SACRecommender.from_run(args.evaluate_run, device=args.device).fit(data)
        rec.set_history(data.history_csr)
        pu, recs = evaluate(rec, data, k=data.cfg["evaluation"]["k"], verbose=True)
        conf = {**previous, "cut": args.cut, "history": "train" if args.cut == "val" else "train+val",
                "users": len(data.eval_user_idx), "checkpoint_source": str(args.evaluate_run),
                "evaluation_suite": "ADR-010", "device": rec.device}
        save_run(run_dir, data.eval_user_idx, recs, pu, conf)
        print(f"SAC evaluation: {len(pu)} users; artifacts={run_dir}")
    return rec


if __name__ == "__main__":
    main()
