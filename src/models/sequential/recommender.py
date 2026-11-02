"""SASRecRecommender: adaptador que presenta a SASRec como un `Recommender` más.

SASRec (`sasrec.py`) trabaja con ventanas de ítems; un `Recommender` recibe `user_idx` y devuelve un
Top-k. El adaptador traduce entre ambos, de modo que `evaluate()`, `save_run` y los reportes funcionan
sin cambios:

    d = load_temporal_dataset("val")
    m = SASRecRecommender(window=50).fit(d)
    m.set_history(d.history_csr)
    per_user, recs = evaluate(m, d, k=10)

No hace particiones propias: el corte (`d.cut`) y las fronteras de usuario vienen de F1.5, y la entrada
de cada usuario termina en `train_end` (val) o `val_end` (test), ADR-007.
"""
import warnings

import numpy as np
import torch

from ..base import Recommender
from .data import SequenceStore
from .sasrec import SASRec


class SASRecRecommender(Recommender):
    name = "SASRec"

    def __init__(self, window=50, d=64, heads=2, layers=2, dropout=0.2, seed=0, device="cpu",
                 checkpoint=None, store=None):
        self.window, self.seed, self.device = window, seed, device
        self.arch = dict(d=d, heads=heads, layers=layers, dropout=dropout)
        self.checkpoint, self.store = checkpoint, store
        self.model = None

    @property
    def label(self):
        return self.model.label if self.model is not None else f"SASRec(W={self.window})"

    def fit(self, data):
        """Prepara el modelo y las trayectorias del corte `data.cut`.

        El entrenamiento (F5.3) aún no vive aquí: con `checkpoint` se cargan pesos ajustados solo con
        train (en el corte `test` no se reentrena, ADR-007); sin él el modelo queda con pesos aleatorios.
        """
        super().fit(data)
        self.cut = getattr(data, "cut", None)
        if self.cut is None:
            raise ValueError("SASRecRecommender necesita un Dataset temporal: usa load_temporal_dataset(cut)")
        if self.store is None:
            self.store = SequenceStore.load(data.cfg, users=data.eval_user_idx)
        torch.manual_seed(self.seed)
        self.model = SASRec(self.n_items, max_len=self.window, **self.arch).to(self.device)
        if self.checkpoint is not None:
            self.model.load_state_dict(torch.load(self.checkpoint, map_location=self.device, weights_only=True))
        else:
            warnings.warn("SASRec sin entrenar: pesos aleatorios (entrenamiento pendiente, F5.3)")
        return self

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def recommend_batch(self, users, k=10, exclude_seen=True):
        users = np.asarray(users, dtype=np.int64)
        seq = torch.from_numpy(self.store.eval_windows(users, self.cut, self.window)).to(self.device)
        exclude = None
        if exclude_seen:   # historial completo del corte (set_history), no solo la ventana
            seen = self.train_csr[users].toarray() > 0
            exclude = torch.from_numpy(seen).to(self.device)
        return self.model.recommend(seq, k, exclude).cpu().numpy().astype(np.int64)
