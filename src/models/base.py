"""Interfaz común de los recomendadores.

    m = Modelo(...); m.fit(data)
    m.recommend(user_idx, k=10, exclude_seen=True)        -> array (k,) de item_idx
    m.recommend_batch(users, k=10, exclude_seen=True)     -> array (len(users), k)

Convención: `recommend_batch` es el camino real; `recommend` es azúcar para un usuario.
Nunca se recomienda un ítem visto en train salvo `exclude_seen=False`.
"""
import numpy as np


class Recommender:
    name = "base"

    def fit(self, data):
        self.data = data
        self.n_items = len(data.items)
        self.train_csr = data.train_csr
        return self

    # --- API pública -----------------------------------------------------
    def recommend(self, user_idx, k=10, exclude_seen=True):
        return self.recommend_batch(np.asarray([user_idx]), k, exclude_seen)[0]

    def recommend_batch(self, users, k=10, exclude_seen=True):
        raise NotImplementedError

    def set_history(self, csr):
        """Historial con el que se puntúa y se excluye lo visto, sin re-entrenar.

        En el corte `test` del split temporal el historial es train + val, pero los parámetros
        se ajustaron solo con train (ADR-007). Llamar después de `fit`.
        """
        self.train_csr = csr
        return self

    # --- utilidades compartidas -----------------------------------------
    def _seen(self, u):
        s, e = self.train_csr.indptr[u], self.train_csr.indptr[u + 1]
        return self.train_csr.indices[s:e]

    def _topk(self, scores, users, k, exclude_seen):
        """Top-k por fila de una matriz densa de puntajes, enmascarando lo ya visto."""
        if exclude_seen:
            for row, u in enumerate(users):
                scores[row, self._seen(u)] = -np.inf
        idx = np.argpartition(-scores, k, axis=1)[:, :k]
        part = np.take_along_axis(scores, idx, axis=1)
        order = np.argsort(-part, axis=1, kind="stable")
        return np.take_along_axis(idx, order, axis=1)
