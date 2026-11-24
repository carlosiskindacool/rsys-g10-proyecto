"""Final evaluation (ADR-010): history-relative bias and observed regional quality.

Pure scoring of saved lists; never trains a model or changes the data layer.
"""
import numpy as np
import pandas as pd

from .accuracy import discounts, ndcg_recall
from .bias import delta_median, history_median
from .niche import relevance_csr, hit_matrix

REGIONS = ("head", "middle", "tail")
GROUPS = ("niche", "middle", "mainstream")
ABS_LABEL = "Median abs %ΔMedian"


def history_strata(profiles, n_bins=5):
    """Freeze bins using the complete train profile population, not evaluated rows."""
    if n_bins < 1 or profiles.user_idx.duplicated().any():
        raise ValueError("positive n_bins and unique train profile user_idx required")
    out = profiles[["user_idx", "n_items", "user_group"]].copy()
    if out.n_items.isna().any() or (out.n_items < 0).any():
        raise ValueError("invalid train history length")
    order = np.lexsort((out.user_idx.to_numpy(), out.n_items.to_numpy()))
    pos = np.empty(len(out), dtype=np.int64)
    pos[order] = np.arange(len(out))
    out["hist_q"] = [f"Q{v}" for v in (pos * n_bins // max(1, len(out)) + 1)]
    return out


class FinalScorer:
    """Reuse train statistics and the relevant CSR across models in one cut."""
    def __init__(self, data):
        self.data = data
        self.cfg = getattr(data, "cfg", {}).get("evaluation", {}).get("final", {})
        self.regions = tuple(self.cfg.get("regions", REGIONS))
        if len(set(self.regions)) != len(self.regions) or not set(self.regions) <= set(REGIONS):
            raise ValueError("final regions must be a unique subset of head/middle/tail")
        items = data.items.sort_values("item_idx")
        if not np.array_equal(items.item_idx, np.arange(len(items))):
            raise ValueError("item_idx must cover the stable complete catalog")
        self.pop = items.popularity.to_numpy(np.float64)
        self.item_groups = items.item_group.to_numpy()
        if not np.isfinite(self.pop).all() or (self.pop < 0).any():
            raise ValueError("invalid train popularity")
        self.rel = relevance_csr(data.test.user_idx, data.test.item_idx, len(data.users), len(items))
        self.profiles = data.user_profiles.set_index("user_idx")
        self.strata = history_strata(data.user_profiles, self.cfg.get("history_bins", 5))
        self.history = getattr(data, "history_csr", data.train_csr)

    def score(self, recs, users, k=None, exclude_seen=True):
        recs, users = np.asarray(recs), np.asarray(users)
        if recs.ndim != 2 or users.ndim != 1 or len(recs) != len(users):
            raise ValueError("one recommendation row per user is required")
        k = recs.shape[1] if k is None else k
        if not isinstance(k, (int, np.integer)) or k < 1 or recs.shape[1] < k:
            raise ValueError("lists must contain at least k positive-length recommendations")
        recs = recs[:, :k]
        if not np.issubdtype(recs.dtype, np.integer) or not np.issubdtype(users.dtype, np.integer):
            raise ValueError("item_idx and user_idx must be integers")
        if len(np.unique(users)) != len(users):
            raise ValueError("duplicate users")
        if (recs < 0).any() or (recs >= len(self.pop)).any():
            raise ValueError("unknown/padded item_idx; short lists must be reported, not padded")
        if len(users) and ((users < 0).any() or (users >= len(self.data.users)).any()):
            raise ValueError("unknown user_idx")
        if k > 1 and (np.diff(np.sort(recs, axis=1), axis=1) == 0).any():
            raise ValueError("duplicate items in a recommendation list")
        if exclude_seen and len(users):
            seen = self.history[np.repeat(users, k), recs.ravel()]
            if np.asarray(seen).any():
                raise ValueError("recommendations include items seen before the cut")
        profiles = self.profiles.reindex(users)
        if profiles.user_group.isna().any():
            raise ValueError("missing train profile")
        if "median_pop" in profiles:
            hm = profiles.median_pop.to_numpy(np.float64)
        else:
            tr = self.data.train_csr
            hm = history_median([tr.indices[tr.indptr[u]:tr.indptr[u + 1]] for u in users], self.pop)
        rels = [self.rel.indices[self.rel.indptr[u]:self.rel.indptr[u + 1]] for u in users]
        nd, rc = ndcg_recall(recs, rels, k)
        rm = np.median(self.pop[recs], axis=1)
        delta = delta_median(hm, rm)
        out = pd.DataFrame({"user_idx": users, "ndcg": nd, "recall": rc, "hist_med": hm,
                            "rec_med": rm, "delta_median": delta, "abs_delta_median": np.abs(delta)})
        hits = hit_matrix(recs, users, self.rel)
        sub = self.rel[users]
        rows = np.repeat(np.arange(len(users)), np.diff(sub.indptr))
        rel_groups, rec_groups = self.item_groups[sub.indices], self.item_groups[recs]
        cumulative = np.cumsum(discounts(k))
        for g in (*self.regions, "unseen"):
            n_rel = np.bincount(rows, weights=(rel_groups == g).astype(int), minlength=len(users)).astype(int)
            in_g = hits & (rec_groups == g)
            out[f"hits_{g}"] = in_g.sum(axis=1)
            out[f"relevant_{g}"] = n_rel
            if g != "unseen":
                dcg = (in_g * discounts(k)).sum(axis=1)
                den = cumulative[np.minimum(k, n_rel).clip(1) - 1]
                out[f"ndcg_{g}"] = np.divide(dcg, den, out=np.full(len(users), np.nan), where=n_rel > 0)
        return out.merge(self.strata, on="user_idx", validate="one_to_one", how="left")


def _mean(x):
    x = np.asarray(x, float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else float("nan")


def aggregate_final(per_user, k=10):
    delta = per_user.delta_median.to_numpy(float)
    valid = delta[np.isfinite(delta)]
    out = {f"nDCG@{k}": _mean(per_user.ndcg), f"Recall@{k}": _mean(per_user.recall),
           ABS_LABEL: float(np.median(np.abs(valid))) if len(valid) else float("nan"),
           "Median %ΔMedian": float(np.median(valid)) if len(valid) else float("nan"),
           "p25 %ΔMedian": float(np.percentile(valid, 25)) if len(valid) else float("nan"),
           "p75 %ΔMedian": float(np.percentile(valid, 75)) if len(valid) else float("nan"),
           "usuarios": len(per_user), "quality_eligible": int(np.isfinite(per_user.ndcg).sum()),
           "delta_eligible": len(valid), "ΔMedian indefinido": len(delta) - len(valid)}
    for g in (*REGIONS, "unseen"):
        if f"relevant_{g}" not in per_user:
            continue
        den = int(per_user[f"relevant_{g}"].sum())
        num = int(per_user[f"hits_{g}"].sum())
        out[f"relevant_{g}"] = den
        out[f"hits_{g}"] = num
        out[f"eligible_{g}"] = int((per_user[f"relevant_{g}"] > 0).sum())
        if g != "unseen":
            out[f"nDCG@{k} {g}"] = _mean(per_user[f"ndcg_{g}"])
            out[f"Recall micro@{k} {g}"] = num / den if den else float("nan")
    return out


def scope_frames(frame):
    """Same fixed train groups/strata for point estimates, intervals and comparisons."""
    yield "global", "all", frame
    for g in GROUPS:
        yield "group", g, frame[frame.user_group == g]
    for q in sorted(frame.hist_q.unique()):
        for g in GROUPS:
            yield "group_history", f"{g}/{q}", frame[(frame.user_group == g) & (frame.hist_q == q)]


def quality_gate(reference, candidate, max_relative_drop=0.05):
    """Fixed relevance criterion; reports all four constraints, never selects on test."""
    if not 0 <= max_relative_drop < 1:
        raise ValueError("relative relevance tolerance must be in [0,1)")
    if reference.user_idx.duplicated().any() or candidate.user_idx.duplicated().any():
        raise ValueError("duplicate users in quality comparison")
    a = reference.set_index("user_idx")
    b = candidate.set_index("user_idx")
    if set(a.index) != set(b.index):
        raise ValueError("quality comparison requires the same users")
    b = b.reindex(a.index)
    if not a.user_group.equals(b.user_group):
        raise ValueError("train user groups must match")
    rows = []
    for group in ("all", *GROUPS):
        mask = np.ones(len(a), bool) if group == "all" else (a.user_group == group).to_numpy()
        mask = mask & np.isfinite(a.ndcg.to_numpy()) & np.isfinite(b.ndcg.to_numpy())
        va, vb = _mean(a.ndcg.to_numpy()[mask]), _mean(b.ndcg.to_numpy()[mask])
        drop = (va - vb) / va if np.isfinite(va) and va > 0 else float("nan")
        rows.append({"group": group, "reference_ndcg": va, "candidate_ndcg": vb,
                     "relative_drop": drop, "eligible_users": int(mask.sum()),
                     "passes": bool(np.isfinite(drop) and drop <= max_relative_drop + 1e-12)})
    return pd.DataFrame(rows)
