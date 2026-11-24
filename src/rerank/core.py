"""Exact median-penalized set selection in a declared candidate pool (ADR-010)."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Result:
    items: np.ndarray
    baseline: np.ndarray
    status: str
    objective: float
    baseline_objective: float
    median_popularity: float
    delta_percent: float
    pairs_evaluated: int


def ranked_indices(ids, scores, ranking_scores=None):
    """Descending objective score, optional raw-score tie break, then item_idx."""
    if ranking_scores is None:
        return np.lexsort((ids, -scores))
    return np.lexsort((ids, -ranking_scores, -scores))


def normalize_scores(scores):
    """Conditional softmax over this pool, evaluated in float64; not calibrated relevance."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("pool scores must be a finite vector")
    if not len(scores):
        return scores.copy()
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


def top_candidates(scores, n_candidates):
    """Deterministic Top-N from full-catalog scores; -inf excludes seen items."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("invalid catalog scores")
    if n_candidates < 1:
        raise ValueError("n_candidates must be positive")
    eligible = np.flatnonzero(np.isfinite(values))
    n = min(n_candidates, len(eligible))
    if not n:
        return eligible, values[eligible]
    if n < len(eligible):
        threshold = np.partition(values[eligible], len(eligible) - n)[len(eligible) - n]
        above = eligible[values[eligible] > threshold]
        tied = eligible[values[eligible] == threshold][:n - len(above)]
        eligible = np.r_[above, tied]
    order = ranked_indices(eligible, values[eligible])[:n]
    ids = eligible[order]
    return ids, values[ids]


def optimize_median(ids, q, popularity, history_median, k=10, penalty=0.1, ranking_scores=None):
    """Max sum(q) - penalty*abs(median(P(selected))-m)/m, exact in this pool.

    K must be positive/even. Enumerate the two central items after ordering by
    (popularity,item_idx); complete them with the best K/2-1 scores on either side.
    Ties prefer the base set, then the first central pair in that total order.
    Output/base rank uses q descending, optional raw score descending for q ties,
    then item_idx ascending. Raw ties preserve ordering under softmax underflow.

    Invalid reference medians return the base list with an explicit status. An
    undersized pool returns all available candidates, never padding; batch adapters
    reject it before fixed-K evaluation. Zero penalty is an exact base fast path.
    """
    ids, q, pop = np.asarray(ids), np.asarray(q, float), np.asarray(popularity, float)
    if ids.ndim != 1 or q.shape != ids.shape or pop.shape != ids.shape:
        raise ValueError("ids, scores and pool popularity must have the same vector shape")
    if not np.issubdtype(ids.dtype, np.integer) or len(np.unique(ids)) != len(ids) or (ids < 0).any():
        raise ValueError("candidate item_idx must be unique nonnegative integers")
    if not np.isfinite(q).all() or not np.isfinite(pop).all() or (pop < 0).any():
        raise ValueError("scores/popularity must be finite, popularity nonnegative")
    if not isinstance(k, (int, np.integer)) or k < 2 or k % 2:
        raise ValueError("median optimizer requires positive even k >= 2")
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("penalty must be finite and nonnegative")
    tie_scores = q if ranking_scores is None else np.asarray(ranking_scores, dtype=float)
    if tie_scores.shape != q.shape or not np.isfinite(tie_scores).all():
        raise ValueError("ranking_scores must be finite and aligned with q")
    base_pos = ranked_indices(ids, q, tie_scores)[:k]
    base = ids[base_pos].copy()
    valid_m = np.isfinite(history_median) and history_median > 0
    def pack(pos, status, pairs):
        selected = ids[pos]
        med = float(np.median(pop[pos])) if len(pos) else float("nan")
        delta = (med - history_median) / history_median if valid_m else float("nan")
        base_med = float(np.median(pop[base_pos])) if len(base_pos) else float("nan")
        deviation = abs(delta) if valid_m else 0.
        base_deviation = abs(base_med - history_median) / history_median if valid_m else 0.
        return Result(selected.copy(), base, status, float(q[pos].sum() - penalty * deviation),
                      float(q[base_pos].sum() - penalty * base_deviation), med, 100 * delta, pairs)
    if len(ids) < k:
        return pack(base_pos, "insufficient_candidates", 0)
    if not valid_m:
        return pack(base_pos, "invalid_history_median", 0)
    if penalty == 0:
        return pack(base_pos, "zero_penalty", 0)
    order = np.lexsort((ids, pop))
    item, weights, p, ties = ids[order], q[order], pop[order], tie_scores[order]
    n, h = len(ids), k // 2 - 1
    left, right = [], [None] * n
    best = []
    for i in range(n):
        left.append(np.asarray(best, dtype=np.int64))
        best = sorted([*best, i], key=lambda z: (-weights[z], -ties[z], item[z]))[:h]
    best = []
    for j in range(n - 1, -1, -1):
        right[j] = np.asarray(best, dtype=np.int64)
        best = sorted([*best, j], key=lambda z: (-weights[z], -ties[z], item[z]))[:h]
    left_sum = np.array([weights[x].sum() for x in left])
    right_sum = np.array([weights[x].sum() for x in right])
    quality = left_sum[:, None] + weights[:, None] + weights[None, :] + right_sum[None, :]
    central_median = (p[:, None] + p[None, :]) / 2
    value = quality - penalty * np.abs(central_median - history_median) / history_median
    row, col = np.arange(n)[:, None], np.arange(n)[None, :]
    feasible = (row >= h) & (col < n - h) & (row < col)
    value = np.where(feasible, value, -np.inf)
    i, j = np.unravel_index(value.argmax(), value.shape)
    chosen = np.r_[left[i], i, j, right[j]]
    pos = order[chosen]
    pos = pos[ranked_indices(ids[pos], q[pos], tie_scores[pos])]
    result = pack(pos, "optimized", int(feasible.sum()))
    baseline = pack(base_pos, "base_optimal", int(feasible.sum()))
    # Evaluate the actual selected sets (including ordinary float summation) and
    # preserve base on equality. Any numerical residual is bounded by float64.
    return result if result.objective > baseline.objective else baseline
