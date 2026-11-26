"""Entrena SQN (L = L_s + L_Q) en el corte val con la configuración de F5.3, el objetivo TD de ADR-008 y los valores
provisorios de F6.3.

    python -m src.models.sqn.train                       # corrida completa -> runs/temporal/val/SQN/
    python -m src.models.sqn.train --limit 2000 --max-epochs 1 --run-dir /tmp/sqn_smoke   # prueba corta
    python -m src.models.sqn.train --gamma 0.5
    python -m src.models.sqn.train --double-q target --every 200      # la copia sincronizada de F6.2

Guarda model.pt, config.json, history.json y topk/per_user igual que SASRec (F5.3), de modo que
`SQNRecommender.from_run(run_dir)` lo recarga y `evaluate` lo mide con el mismo protocolo (ADR-007).
"""
import argparse
from ..sqn.profile_reward import read_profile_reward
from pathlib import Path

from ...data.build import processed_dir
from ...data.loader import load_temporal_dataset
from .recommender import SQNRecommender, sqn_train_config



def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reward-config", type=Path, help="train with an ADR-015 profile reward in a separate --run-dir")
    ap.add_argument("--run-dir", type=Path, help="por defecto data/processed/runs/temporal/val/SQN")
    ap.add_argument("--limit", type=int, help="recorta la época a este número de transiciones")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--n-users", type=int, help="usuarios de entrenamiento (por defecto sequential.n_users)")
    ap.add_argument("--gamma", type=float)
    ap.add_argument("--every", type=int, help="pasos entre copias online -> target (solo con --double-q target)")
    ap.add_argument("--double-q", choices=["swap", "target"], help="por defecto sequential.sqn.double_q (ADR-008)")
    ap.add_argument("--n-val-users", type=int)
    a = ap.parse_args(argv)
    if a.reward_config and not a.run_dir:
        ap.error("--reward-config requires a separate --run-dir")
    reward = read_profile_reward(a.reward_config) if a.reward_config else None
    d = load_temporal_dataset("val")
    run_dir = a.run_dir or processed_dir(d.cfg) / "runs" / "temporal" / "val" / "SQN"
    sel = d.cfg["sequential"]["selected"]                       # F5.3: lr y batch_size elegidos
    over = {"lr": sel["lr"], "batch_size": sel["batch_size"]}
    over.update({k: v for k, v in (("limit", a.limit), ("max_epochs", a.max_epochs), ("n_train_users", a.n_users), ("n_val_users", a.n_val_users))
                 if v is not None})
    tcfg = sqn_train_config(d.cfg, **over)
    rec = SQNRecommender(window=sel["window"], d=sel["d"], heads=sel["heads"], layers=sel["layers"],
                         dropout=sel["dropout"], device=d.cfg["sequential"]["train"]["device"], train=tcfg,
                         run_dir=run_dir, reward=reward, gamma=a.gamma, target_every=a.every, double_q=a.double_q, verbose=True)
    rec.fit(d)
    print(f"mejor época {rec.history['best_epoch']}, estado {rec.history['status']}: {rec.history.get('best')}")
    return rec


if __name__ == "__main__":
    main()
