"""MostPopular: ranking global por la popularidad definida en config, calculada SOLO con train.

Sirve además de sanity check del pipeline de sesgo: es el modelo que, por construcción,
debería desplazar al máximo la popularidad recomendada respecto del historial del usuario.
"""
import numpy as np

from .base import Recommender


class MostPopular(Recommender):
    name = "MostPopular"

    def fit(self, data):
        super().fit(data)
        it = data.items
        # orden determinista: más popular primero, empate -> item_idx menor (es pop_rank)
        self.order = it.sort_values("pop_rank").item_idx.to_numpy()
        return self

    def recommend_batch(self, users, k=10, exclude_seen=True):
        out = np.empty((len(users), k), dtype=np.int64)
        for row, u in enumerate(users):
            if not exclude_seen:
                out[row] = self.order[:k]
                continue
            seen = self._seen(u)
            # basta mirar los primeros k+|seen| del ranking
            head = self.order[: k + len(seen)]
            out[row] = head[~np.isin(head, seen)][:k]
        return out
