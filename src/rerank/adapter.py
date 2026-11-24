"""Candidate and Recommender adapters using supervised scores only."""
import numpy as np
import torch

from .core import normalize_scores, optimize_median, top_candidates


def candidate_pools(recommender, users, n_candidates=100):
    """Full eligible catalog -> deterministic Top-N (ids,raw logits) per user.

    Providers may implement score_catalog_batch(users) with seen items set to -inf.
    SASRec-compatible wrappers use store/window/cut/model(seq,exclude). DoubleSQN
    delegates forward to the supervised head of network a, never Q.
    """
    users = np.asarray(users, np.int64)
    if hasattr(recommender, "score_catalog_batch"):
        logits = np.asarray(recommender.score_catalog_batch(users), dtype=float)
    else:
        seq = torch.from_numpy(recommender.store.eval_windows(users, recommender.cut,
                                                              recommender.window)).to(recommender.device)
        exclude = torch.from_numpy(recommender.train_csr[users].toarray() > 0).to(recommender.device)
        model = recommender.model
        was = model.training
        model.eval()
        try:
            with torch.no_grad():
                logits = model(seq, exclude).detach().cpu().numpy().astype(np.float64)
        finally:
            model.train(was)
    if logits.ndim != 2 or len(logits) != len(users):
        raise ValueError("catalog score provider returned an invalid batch")
    if hasattr(recommender, "train_csr"):
        for r, u in enumerate(users):
            if np.isfinite(logits[r, recommender.train_csr[u].indices]).any():
                raise ValueError("score provider must exclude everything seen before the cut")
    return [top_candidates(row, n_candidates) for row in logits]


def rerank_pools(pools, popularity, medians, k=10, penalty=0.1):
    if len(pools) != len(medians):
        raise ValueError("one train median per candidate pool required")
    results = []
    for (ids, raw), m in zip(pools, medians):
        r = optimize_median(ids, normalize_scores(raw), np.asarray(popularity)[ids], m, k, penalty, ranking_scores=raw)
        if len(r.items) < k:
            raise ValueError("fewer than k eligible candidates; cannot produce a fixed-K list")
        results.append(r)
    return np.stack([r.items for r in results]), results


class MedianReranker:
    """Wrap a fitted supervised-score recommender; no new parameter fitting."""
    def __init__(self, base, data, n_candidates=100, penalty=0.1):
        self.base, self.data = base, data
        self.n_candidates, self.penalty = n_candidates, penalty
        items = data.items.sort_values("item_idx")
        self.popularity = items.popularity.to_numpy(float)
        self.medians = data.user_profiles.set_index("user_idx").median_pop
        self.name = f"{base.name}+MedianRerank"

    def set_history(self, csr):
        self.base.set_history(csr)
        return self

    def recommend_batch(self, users, k=10, exclude_seen=True):
        if not exclude_seen:
            raise ValueError("median reranking uses the discovery-only protocol")
        pools = candidate_pools(self.base, users, self.n_candidates)
        return rerank_pools(pools, self.popularity, self.medians.loc[users].to_numpy(), k, self.penalty)[0]

    def recommend(self, user_idx, k=10, exclude_seen=True):
        return self.recommend_batch(np.array([user_idx]), k, exclude_seen)[0]
