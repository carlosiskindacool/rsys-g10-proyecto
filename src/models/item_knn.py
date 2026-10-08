"""ItemKNN: filtrado colaborativo ítem-ítem con similitud coseno y shrinkage.

    sim(i,j) = |U_i ∩ U_j| / ( sqrt(|U_i| · |U_j|) + shrink ),   sim(i,i) = 0

El término `shrink` (Bell & Koren, 2007) penaliza las similitudes sostenidas por muy
pocos co-oyentes. Sin él, un ítem escuchado por una sola persona alcanza similitud ~1
con todo lo demás de su historial, y el modelo degenera en recomendar rarezas.

Se conservan los `topk` vecinos por ítem candidato. La matriz ítem-ítem completa
(56.512² = 3,2e9 celdas) no cabe en memoria, así que se calcula por bloques de filas
y se trunca a `topk` antes de acumular.

**El catálogo NO se filtra por popularidad.** Reducirlo a los ítems más escuchados
sesgaría el modelo hacia la cabeza por construcción y haría circular la RQ1.
"""
import numpy as np
import scipy.sparse as sp

from .base import Recommender


def item_similarity(X, topk=100, shrink=100.0, block=1000, verbose=False):
    """Matriz de similitud ítem-ítem truncada. `X`: CSR binaria (usuarios × ítems).

    Devuelve W en CSC tal que `scores = X[u] @ W`, es decir W[i, j] = sim(i, j)
    con la columna j conteniendo los `topk` vecinos del ítem candidato j.
    """
    n_items = X.shape[1]
    Xc = X.tocsc()
    n = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)   # |U_i|
    root = np.sqrt(n, dtype=np.float32)
    rows, cols, vals = [], [], []
    for s in range(0, n_items, block):
        e = min(s + block, n_items)
        C = np.asarray((Xc[:, s:e].T @ Xc).todense(), dtype=np.float32)   # (b, n_items)
        C /= (root[s:e, None] * root[None, :] + np.float32(shrink))
        C[np.arange(e - s), np.arange(s, e)] = 0.0                        # sim(i,i) = 0
        kk = min(topk, n_items - 1)
        part = np.argpartition(-C, kk, axis=1)[:, :kk]
        v = np.take_along_axis(C, part, axis=1)
        keep = v > 0
        r = np.repeat(np.arange(s, e), keep.sum(axis=1))
        rows.append(part[keep])          # vecino i
        cols.append(r)                   # candidato j
        vals.append(v[keep])
        del C, part, v
        if verbose:
            print(f"  ItemKNN: ítems {e:,}/{n_items:,}", flush=True)
    W = sp.csc_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n_items, n_items), dtype=np.float32)
    return W


class ItemKNN(Recommender):
    name = "ItemKNN"

    def __init__(self, topk=100, shrink=100.0, block=1000, cache=None, verbose=False):
        self.topk, self.shrink, self.block = topk, shrink, block
        self.cache, self.verbose = cache, verbose

    @property
    def label(self):
        return f"ItemKNN(k={self.topk}, shrink={self.shrink:g})"

    def fit(self, data):
        super().fit(data)
        if self.cache is not None and self.cache.exists():
            self.W = sp.load_npz(self.cache).tocsr()
        else:
            W = item_similarity(data.train_csr, self.topk, self.shrink, self.block, self.verbose)
            if self.cache is not None:
                self.cache.parent.mkdir(parents=True, exist_ok=True)
                sp.save_npz(self.cache, W.tocsc())
            self.W = W.tocsr()
        return self

    def recommend_batch(self, users, k=10, exclude_seen=True):
        scores = np.asarray((self.train_csr[users] @ self.W).todense(), dtype=np.float32)
        return self._topk(scores, users, k, exclude_seen)
