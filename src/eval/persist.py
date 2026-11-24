"""F3.1 — Guardar las listas Top-K de una evaluación con su configuración exacta, y volver a puntuarlas.

Guardar las listas permite aplicar la suite final (ADR-010) y cortes por grupo sin volver a correr
los modelos. La suite histórica sigue disponible mediante suite="legacy".

    run_dir/topk.parquet      user_idx, rank (1..k), item_idx
    run_dir/per_user.parquet  métricas por usuario (mismas columnas que `evaluate`)
    run_dir/config.json       modelo, k, corte, historial, huella del split, protocolo
"""
import json

import numpy as np
import pandas as pd

from .accuracy import ndcg_recall
from .bias import arp, delta_median, history_median
from .exposure import aplt, long_tail_mask
from .runner import _rows, _test_csr


def save_run(run_dir, users, recs, per_user, config):
    run_dir.mkdir(parents=True, exist_ok=True)
    users = np.asarray(users)
    k = recs.shape[1]
    pd.DataFrame({"user_idx": np.repeat(users, k), "rank": np.tile(np.arange(1, k + 1), len(users)),
                  "item_idx": recs.ravel()}).to_parquet(run_dir / "topk.parquet", index=False)
    per_user.to_parquet(run_dir / "per_user.parquet", index=False)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))


def load_topk(run_dir):
    """(users, recs) con recs de forma (n_users, k), en el orden en que se guardaron."""
    t = pd.read_parquet(run_dir / "topk.parquet").sort_values(["user_idx", "rank"], kind="stable")
    if t.empty or not np.issubdtype(t["rank"].dtype, np.integer) or not np.issubdtype(t["item_idx"].dtype, np.integer):
        raise ValueError("saved lists must be nonempty with integer ranks and items")
    k = int(t["rank"].max())
    counts = t.groupby("user_idx", sort=False).size()
    if k < 1 or not (counts == k).all() or not np.array_equal(t["rank"].to_numpy(), np.tile(np.arange(1,k+1),len(counts))):
        raise ValueError("saved lists require consecutive ranks 1..k for every user")
    users = t.user_idx.to_numpy()[::k]
    return users, t.item_idx.to_numpy().reshape(-1, k)


def load_run(run_dir):
    return (json.loads((run_dir / "config.json").read_text()),
            pd.read_parquet(run_dir / "per_user.parquet"))


def score_lists(recs, users, data, k=None, suite=None):
    """Métricas por usuario de listas ya generadas. Mismo cálculo que `evaluate`, sin el modelo."""
    from .runner import evaluation_suite
    if evaluation_suite(data, suite) == "final":
        from .final import FinalScorer
        return FinalScorer(data).score(recs, users, k)
    users = np.asarray(users)
    k = k or recs.shape[1]
    items = data.items.sort_values("item_idx")
    pop = items.popularity.to_numpy(dtype=np.float64)
    is_lt = long_tail_mask(items.item_group)
    te, tr = _test_csr(data), data.train_csr
    nd, rc = ndcg_recall(recs, [_rows(te, u) for u in users], k)
    df = pd.DataFrame({"user_idx": users, "ndcg": nd, "recall": rc, "arp": arp(recs, pop),
                       "aplt": aplt(recs, is_lt), "hist_med": history_median([_rows(tr, u) for u in users], pop),
                       "rec_med": np.median(pop[recs], axis=1)})
    df["delta_median"] = delta_median(df.hist_med.to_numpy(), df.rec_med.to_numpy())
    return df.merge(data.user_profiles[["user_idx", "user_group"]], on="user_idx", how="left")
