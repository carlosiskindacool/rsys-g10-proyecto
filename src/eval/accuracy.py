"""Métricas de calidad de ranking. Relevancia binaria: el ítem está o no en test del usuario.

Protocolo: ranking sobre TODO el catálogo menos lo visto en train (all-unrated-items),
sin muestreo de negativos. Los valores absolutos son bajos por construcción —
lo que importa es la comparación entre modelos bajo el mismo protocolo.
"""
import numpy as np


def discounts(k):
    return 1.0 / np.log2(np.arange(2, k + 2))


def ndcg_recall(recs, relevant, k=None):
    """nDCG@k y Recall@k por usuario.

    recs      : (b, >=k) item_idx recomendados, en orden
    relevant  : lista de b arrays de item_idx relevantes (test del usuario)
    """
    k = recs.shape[1] if k is None else k
    if k < 1 or recs.ndim != 2 or recs.shape[1] < k or len(recs) != len(relevant):
        raise ValueError("one list of at least k items per relevant set is required")
    disc = discounts(k)
    idcg = np.cumsum(disc)                       # idcg[j] = IDCG con j+1 relevantes
    nd = np.empty(len(recs), dtype=np.float64)
    rc = np.empty(len(recs), dtype=np.float64)
    for r, rel in enumerate(relevant):
        hit = np.isin(recs[r, :k], rel, assume_unique=True)
        n_rel = len(rel)
        nd[r] = (hit * disc).sum() / idcg[min(k, n_rel) - 1] if n_rel else np.nan
        rc[r] = hit.sum() / n_rel if n_rel else np.nan
    return nd, rc
