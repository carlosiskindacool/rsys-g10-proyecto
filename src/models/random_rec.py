"""Random: k ítems no vistos, uniformemente al azar. Reproducible dado `seed`."""
import numpy as np

from .base import Recommender


class RandomRecommender(Recommender):
    name = "Random"

    def __init__(self, seed=42):
        self.seed = seed

    def recommend_batch(self, users, k=10, exclude_seen=True):
        out = np.empty((len(users), k), dtype=np.int64)
        for row, u in enumerate(users):
            # RNG sembrado por usuario: el resultado no depende del tamaño del lote
            rng = np.random.default_rng([self.seed, int(u)])
            seen = set(self._seen(u).tolist()) if exclude_seen else set()
            picked, got = [], set()
            # muestreo con reemplazo + deduplicado: O(k) por usuario en vez de O(n_items)
            while len(picked) < k:
                for c in rng.integers(0, self.n_items, size=4 * k).tolist():
                    if c not in got and c not in seen:
                        got.add(c)
                        picked.append(c)
                        if len(picked) == k:
                            break
            out[row] = picked
        return out
