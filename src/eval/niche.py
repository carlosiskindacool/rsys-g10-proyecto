"""Acierto en ítems de nicho: dos formas candidatas de evaluar si la cola larga recomendada es relevante.

Es una **propuesta** (ADR-009), no parte del protocolo oficial (ADR-007). Las dos opciones responden a que el
nDCG se mide contra escuchas sesgadas hacia lo popular (feedback missing-not-at-random): un modelo que
recomienda buenos ítems de nicho puede sacar menos nDCG sin ser peor.

**Opción 1: acierto por grupo de popularidad.** Para un grupo g (head / middle / tail, calculado solo con
train) y un modelo:

    hit rate_g = Σ_u |L_u ∩ R_u ∩ g| / Σ_u |R_u ∩ g|

con L_u el Top-K y R_u los descubrimientos del corte. Es la fracción de los descubrimientos del grupo que el
modelo acertó, sumando todos los usuarios (micro). Los descubrimientos de nicho que el usuario de verdad
hizo son la única evidencia observada de que le gustan.

**Opción 2: nDCG con pesos por propensión (IPS).** Cada ítem relevante pesa w_i = max(P(i), piso)^(−β), con
P(i) la popularidad de train (Yang et al. 2018 estiman la propensión a partir de la popularidad):

    DCG_w(u)  = Σ_{r=1..K} 1[L_u(r) ∈ R_u] · w_{L_u(r)} / log2(r + 1)
    IDCG_w(u) = lo mismo con los K relevantes de mayor peso en las primeras posiciones
    nDCG_w(u) = DCG_w(u) / IDCG_w(u)

β = 0 es el nDCG@K del protocolo. Es una versión autonormalizada por usuario, no el estimador exacto de
Yang et al.; sirve para ver cuánto cambia la comparación entre modelos al corregir por popularidad.
"""
import numpy as np
import scipy.sparse as sp

from .accuracy import discounts


def relevance_csr(user_idx, item_idx, n_users, n_items):
    """Matriz binaria usuario × ítem con los relevantes del corte."""
    m = sp.csr_matrix((np.ones(len(user_idx), dtype=np.int8), (user_idx, item_idx)), shape=(n_users, n_items))
    m.sum_duplicates()
    m.data[:] = 1
    return m


def hit_matrix(recs, users, rel):
    """(n, k) booleana: si el ítem recomendado en cada posición es relevante para su usuario."""
    k = recs.shape[1]
    got = rel[np.repeat(users, k), recs.ravel()]
    return np.asarray(got).reshape(recs.shape).astype(bool)


def ips_weights(pop, beta, floor=1.0):
    """w_i = max(P(i), piso)^(−β). El piso evita dividir por 0 en ítems sin escuchas en train."""
    return np.maximum(np.asarray(pop, dtype=np.float64), floor) ** (-beta)


def weighted_ndcg(recs, users, rel, w, hits=None):
    """nDCG@k por usuario con ganancia w_i por relevante. Con w = 1 coincide con `accuracy.ndcg_recall`."""
    k = recs.shape[1]
    disc = discounts(k)
    hits = hit_matrix(recs, users, rel) if hits is None else hits
    dcg = (hits * w[recs] * disc).sum(axis=1)
    sub = rel[users]
    rows = np.repeat(np.arange(len(users)), np.diff(sub.indptr))
    ww = w[sub.indices]
    order = np.lexsort((-ww, rows))                       # por usuario, de mayor a menor peso
    rows, ww = rows[order], ww[order]
    rank = np.arange(len(rows)) - sub.indptr[rows]
    keep = rank < k
    idcg = np.bincount(rows[keep], weights=ww[keep] * disc[rank[keep]], minlength=len(users))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(idcg > 0, dcg / idcg, np.nan)


def group_hits(recs, users, rel, group_of_item, groups, hits=None):
    """Por grupo: % del Top-K, aciertos y descubrimientos del grupo (para el hit rate micro de la opción 1)."""
    hits = hit_matrix(recs, users, rel) if hits is None else hits
    g_rec = group_of_item[recs]
    rel_items = rel[users].indices
    out = {}
    for g in groups:
        in_g = g_rec == g
        n_rel = int((group_of_item[rel_items] == g).sum())
        n_hit = int((hits & in_g).sum())
        out[g] = {"share_topk": float(in_g.mean()), "hits": n_hit, "relevant": n_rel,
                  "hit_rate": n_hit / n_rel if n_rel else float("nan")}
    return out
