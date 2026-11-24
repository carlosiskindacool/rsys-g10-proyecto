"""Evaluación: genera top-k para todos los usuarios y calcula accuracy + bias en un barrido.

Devuelve un DataFrame por usuario, para poder cortar después por grupo
(niche/middle/mainstream) sin reevaluar.
"""
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .accuracy import ndcg_recall
from .bias import arp, delta_median, history_median
from .exposure import aplt, long_tail_mask


def _test_csr(data):
    te = data.test
    return sp.csr_matrix((np.ones(len(te), dtype=np.int8), (te.user_idx.values, te.item_idx.values)),
                         shape=(len(data.users), len(data.items)))


def _rows(csr, u):
    return csr.indices[csr.indptr[u]:csr.indptr[u + 1]]


def _evaluate_legacy(model, data, k=10, batch=1000, exclude_seen=True, verbose=False):
    users = np.asarray(data.eval_user_idx)
    items = data.items.sort_values("item_idx")
    pop = items.popularity.to_numpy(dtype=np.float64)
    is_lt = long_tail_mask(items.item_group)
    te = _test_csr(data)
    tr = data.train_csr
    cols = {c: np.empty(len(users)) for c in ("ndcg", "recall", "arp", "aplt", "hist_med", "rec_med")}
    recs_all = np.empty((len(users), k), dtype=np.int64)
    t0 = time.time()
    for s in range(0, len(users), batch):
        us = users[s:s + batch]
        recs = model.recommend_batch(us, k, exclude_seen)
        recs_all[s:s + len(us)] = recs
        rel = [_rows(te, u) for u in us]
        hist = [_rows(tr, u) for u in us]
        nd, rc = ndcg_recall(recs, rel, k)
        hm = history_median(hist, pop)
        rm = np.median(pop[recs], axis=1)
        for name, v in (("ndcg", nd), ("recall", rc), ("arp", arp(recs, pop)),
                        ("aplt", aplt(recs, is_lt)), ("hist_med", hm), ("rec_med", rm)):
            cols[name][s:s + len(us)] = v
        if verbose and (s // batch) % 20 == 0:
            print(f"  {model.name}: {s + len(us):,}/{len(users):,} usuarios "
                  f"({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame({"user_idx": users, **cols})
    df["delta_median"] = delta_median(df.hist_med.to_numpy(), df.rec_med.to_numpy())
    df = df.merge(data.user_profiles[["user_idx", "user_group"]], on="user_idx", how="left")
    return df, recs_all


def _aggregate_legacy(per_user, k=10):
    """Fila resumen de un modelo."""
    d = per_user.delta_median.to_numpy()
    ok = ~np.isnan(d)
    return {
        f"nDCG@{k}": per_user.ndcg.mean(),
        f"Recall@{k}": per_user.recall.mean(),
        "Median %ΔMedian": float(np.median(d[ok])),
        "Mean %ΔMedian": float(d[ok].mean()),
        "p25 %ΔMedian": float(np.percentile(d[ok], 25)),
        "p75 %ΔMedian": float(np.percentile(d[ok], 75)),
        f"ARP@{k}": per_user.arp.mean(),
        **_aplt_col(per_user, k),
        "usuarios": int(len(per_user)),
        "ΔMedian indefinido": int((~ok).sum()),
    }


def _aplt_col(per_user, k):
    """APLT@k medio, si la evaluación lo trae. Las corridas persistidas antes de F4.1 no tienen la columna:
    para ellas se recalcula desde topk.parquet con `persist.score_lists` o `src.report.exposure`."""
    return {f"APLT@{k}": float(per_user.aplt.mean())} if "aplt" in per_user.columns else {}


def _aggregate_by_group_legacy(per_user, k=10):
    rows = {}
    for g in ("niche", "middle", "mainstream"):
        sub = per_user[per_user.user_group == g]
        d = sub.delta_median.to_numpy()
        ok = ~np.isnan(d)
        rows[g] = {f"nDCG@{k}": sub.ndcg.mean(), f"Recall@{k}": sub.recall.mean(),
                   "Median %ΔMedian": float(np.median(d[ok])), f"ARP@{k}": sub.arp.mean(),
                   **_aplt_col(sub, k), "usuarios": int(len(sub))}
    return pd.DataFrame(rows).T


def evaluation_suite(data, suite=None):
    """H1 remains reproducible; temporal work defaults to the configured final suite."""
    if suite is None:
        suite = getattr(data, "cfg", {}).get("evaluation", {}).get("suite", "final") if hasattr(data, "cut") else "legacy"
    if suite not in ("final", "legacy"):
        raise ValueError("suite must be final or legacy")
    return suite


def evaluate(model, data, k=10, batch=1000, exclude_seen=True, verbose=False, suite=None):
    if evaluation_suite(data, suite) == "legacy":
        return _evaluate_legacy(model, data, k, batch, exclude_seen, verbose)
    from .final import FinalScorer
    if batch < 1:
        raise ValueError("batch must be positive")
    users = np.asarray(data.eval_user_idx)
    recs = np.empty((len(users), k), dtype=np.int64)
    for start in range(0, len(users), batch):
        part = users[start:start + batch]
        got = np.asarray(model.recommend_batch(part, k, exclude_seen))
        if got.shape != (len(part), k) or not np.issubdtype(got.dtype, np.integer):
            raise ValueError("model must return exactly k integer item indices per user")
        recs[start:start + len(part)] = got
        if verbose:
            print(f"  {model.name}: {start + len(part):,}/{len(users):,}", flush=True)
    return FinalScorer(data).score(recs, users, k, exclude_seen), recs


def aggregate(per_user, k=10, suite=None):
    if suite not in (None, "final", "legacy"):
        raise ValueError("suite must be final or legacy")
    if suite == "final" or (suite is None and "abs_delta_median" in per_user):
        from .final import aggregate_final
        return aggregate_final(per_user, k)
    return _aggregate_legacy(per_user, k)


def aggregate_by_group(per_user, k=10, suite=None):
    if suite not in (None, "final", "legacy"):
        raise ValueError("suite must be final or legacy")
    if suite == "final" or (suite is None and "abs_delta_median" in per_user):
        from .final import GROUPS, aggregate_final
        return pd.DataFrame({g: aggregate_final(per_user[per_user.user_group == g], k) for g in GROUPS}).T
    return _aggregate_by_group_legacy(per_user, k)
