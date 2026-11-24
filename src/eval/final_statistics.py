"""User bootstrap for ADR-010; ratios are recomputed from resampled counts.

The same user draw is used for both models, including conditional eligibility.
These intervals quantify user sampling, not variation between training seeds.
"""
import warnings
import numpy as np
import pandas as pd

from .final import REGIONS

CORE = {"ndcg": "mean", "recall": "mean", "abs_delta_median": "median", "delta_median": "median"}


def _specs(frame):
    out = {k: (v, frame[k].to_numpy(float), None) for k, v in CORE.items()}
    for g in REGIONS:
        if f"ndcg_{g}" in frame:
            out[f"ndcg_{g}"] = ("mean", frame[f"ndcg_{g}"].to_numpy(float), None)
            out[f"recall_micro_{g}"] = ("ratio", frame[f"hits_{g}"].to_numpy(float),
                                       frame[f"relevant_{g}"].to_numpy(float))
    return out


def _stat(x, kind, den=None):
    if x.shape[-1] == 0:
        return np.full(x.shape[:-1], np.nan)
    if kind == "ratio":
        n, d = x.sum(axis=-1), den.sum(axis=-1)
        return np.divide(n, d, out=np.full_like(n, np.nan, dtype=float), where=d > 0)
    if kind == "mean":
        good = np.isfinite(x)
        n, d = np.where(good, x, 0).sum(axis=-1), good.sum(axis=-1)
        return np.divide(n, d, out=np.full_like(n, np.nan, dtype=float), where=d > 0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice encountered", RuntimeWarning)
        return np.nanmedian(x, axis=-1)


def bootstrap_final(a, b=None, n_boot=1000, seed=0, alpha=0.05, chunk=10, metrics=None):
    """One-model intervals, or paired statistic(B)-statistic(A) with identical draws.

    Resamples the fixed user cohort. Each metric excludes its undefined observations
    inside a draw; ratio metrics sum hits/relevants over the sampled users.
    Undefined replicates are counted explicitly and do not become zero.
    """
    if n_boot < 1 or chunk < 1 or not 0 < alpha < 1:
        raise ValueError("invalid bootstrap configuration")
    if a.user_idx.duplicated().any() or (b is not None and b.user_idx.duplicated().any()):
        raise ValueError("duplicate users in bootstrap cohort")
    a = a.set_index("user_idx").sort_index()
    if b is not None:
        b = b.set_index("user_idx")
        if set(a.index) != set(b.index):
            raise ValueError("paired comparisons require identical user cohorts")
        b = b.reindex(a.index)
        for key in ("user_group", "hist_q", "hist_med"):
            if key in a and key in b and not a[key].equals(b[key]):
                raise ValueError(f"paired train reference differs: {key}")
    sa, sb = _specs(a), _specs(b) if b is not None else None
    names = list(sa) if metrics is None else list(metrics)
    arrays, rows, boots = {}, {}, {}
    for key in names:
        kind, xa, da = sa[key]
        xb, db = (sb[key][1:] if sb is not None else (None, None))
        if kind == "ratio":
            if sb is not None and not np.array_equal(da, db):
                raise ValueError(f"relevant counts differ for {key}")
            valid = np.isfinite(xa) & np.isfinite(da) & (da >= 0)
            if xb is not None:
                valid &= np.isfinite(xb)
            if not valid.all():
                raise ValueError("regional hit/relevant counts must be finite and nonnegative")
            if (xa < 0).any() or (xa > da).any() or (xb is not None and ((xb < 0).any() or (xb > db).any())):
                raise ValueError("regional hits must be between zero and the relevant count")
            eligible = int((da > 0).sum())
        else:
            valid = np.isfinite(xa)
            if xb is not None:
                valid &= np.isfinite(xb)
            xa = np.where(valid, xa, np.nan)
            if xb is not None:
                xb = np.where(valid, xb, np.nan)
            eligible = int(valid.sum())
        va = float(_stat(xa, kind, da))
        vb = float(_stat(xb, kind, db)) if xb is not None else float("nan")
        rows[key] = {"stat": kind, "estimate": vb - va if xb is not None else va,
                     "base_a": va, "base_b": vb, "n": len(a), "eligible_users": eligible,
                     "n_boot": n_boot, "seed": seed, "alpha": alpha}
        arrays[key] = kind, xa, da, xb, db
        boots[key] = np.full(n_boot, np.nan)
    rng = np.random.default_rng(seed)
    if len(a):
        for start in range(0, n_boot, chunk):
            idx = rng.integers(0, len(a), size=(min(chunk, n_boot - start), len(a)))
            for key, (kind, xa, da, xb, db) in arrays.items():
                va = _stat(xa[idx], kind, da[idx] if da is not None else None)
                value = (_stat(xb[idx], kind, db[idx] if db is not None else None) - va) if xb is not None else va
                boots[key][start:start + len(idx)] = value
    for key, values in boots.items():
        good = values[np.isfinite(values)]
        lo, hi = np.quantile(good, [alpha / 2, 1 - alpha / 2]) if len(good) else (np.nan, np.nan)
        rows[key].update(lo=float(lo), hi=float(hi), n_boot_valid=len(good),
                         n_boot_undefined=n_boot - len(good), excludes_zero=bool(lo > 0 or hi < 0))
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("metric").reset_index()
