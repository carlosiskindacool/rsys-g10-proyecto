"""SASRecRecommender: adaptador que presenta a SASRec como un `Recommender` más.

SASRec (`sasrec.py`) trabaja con ventanas de ítems; un `Recommender` recibe `user_idx` y devuelve un
Top-k. El adaptador traduce entre ambos, de modo que `evaluate()`, `save_run` y los reportes funcionan
sin cambios:

    d = load_temporal_dataset("val")
    m = SASRecRecommender(train=train_config(d.cfg)).fit(d)    # entrena (F5.3); sin `train`, pesos aleatorios
    m.set_history(d.history_csr)
    per_user, recs = evaluate(m, d, k=10)

    m = SASRecRecommender.from_run(run_dir).fit(d)             # reconstruye un modelo entrenado

No hace particiones propias: el corte (`d.cut`) y las fronteras de usuario vienen de F1.5, y la entrada
de cada usuario termina en `train_end` (val) o `val_end` (test), ADR-007. Los pesos se ajustan solo con
train y siempre en el corte `val`; en `test` se carga un checkpoint, no se entrena.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import torch

from ...data.config import load_config
from ..base import Recommender
from .data import SequenceStore, TrainLoader
from .sasrec import SASRec
from .train import CKPT, resolve_device, samples, train_loop


class SASRecRecommender(Recommender):
    name = "SASRec"
    model_cls = SASRec                         # SQN lo reemplaza (mismos argumentos de construcción)
    loss_name = "next_item_cross_entropy"
    train_extra = {}                           # parámetros propios de la pérdida, para config.json

    def training_setup(self):
        """(step_loss, loader_cls) de `train_loop`; se llama con `self.model` ya construido."""
        return self.step_loss, TrainLoader

    def make_monitor(self):
        """Instrumentación de estabilidad para `train_loop` (F6.4); SASRec no la usa por defecto."""
        return None

    def __init__(self, window=None, d=None, heads=None, layers=None, dropout=None, seed=None,
                 device="cpu", checkpoint=None, store=None, train=None, run_dir=None, step_loss=None,
                 verbose=False):
        m = load_config()["sequential"]["model"]
        self.window = window or load_config()["sequential"]["window"]
        self.arch = dict(d=d or m["d"], heads=heads or m["heads"], layers=layers or m["layers"],
                         dropout=m["dropout"] if dropout is None else dropout)
        if self.arch["d"] % self.arch["heads"]:
            raise ValueError(f"heads ({self.arch['heads']}) debe dividir a d ({self.arch['d']})")
        self.seed = train["seed"] if (seed is None and train) else (seed or 0)
        self.device, self.checkpoint, self.store = device, checkpoint, store
        self.train, self.run_dir, self.step_loss, self.verbose = train, run_dir, step_loss, verbose
        self.model, self.history = None, None

    @property
    def label(self):
        return (f"SASRec(W={self.window}, d={self.arch['d']}, L={self.arch['layers']}, "
                f"H={self.arch['heads']})")

    @classmethod
    def from_run(cls, run_dir, **kw):
        """Modelo reconstruido desde `config.json` + `model.pt` de una corrida guardada."""
        run_dir = Path(run_dir)
        a = json.loads((run_dir / "config.json").read_text())["arch"]
        return cls(window=a["window"], d=a["d"], heads=a["heads"], layers=a["layers"],
                   dropout=a["dropout"], checkpoint=run_dir / CKPT, **kw)

    def fit(self, data):
        """Construye el modelo para el corte `data.cut` y lo deja listo para recomendar.

        - `checkpoint`: carga pesos ya ajustados solo con train (obligatorio en el corte `test`).
        - `train` (ver `train_config`): entrena con el bucle de `train.py`, valida cada época sobre una
          muestra fija de usuarios y se queda con el mejor nDCG@10. Solo en el corte `val`.
        - ninguno: pesos aleatorios, con un warning.
        """
        super().fit(data)
        self.cut = getattr(data, "cut", None)
        if self.cut is None:
            raise ValueError("SASRecRecommender necesita un Dataset temporal: usa load_temporal_dataset(cut)")
        if self.train is not None and self.checkpoint is None and self.cut != "val":
            raise ValueError("los pesos se ajustan en el corte 'val'; en 'test' pasa `checkpoint=` (ADR-007)")
        self.device = resolve_device(self.device)
        if self.store is None:
            training = self.train is not None and self.checkpoint is None
            users = samples(data.cfg, self.train)[1] if training else data.eval_user_idx
            self.store = SequenceStore.load(data.cfg, users=users)
        torch.manual_seed(self.seed)
        self.model = self.model_cls(self.n_items, max_len=self.window, **self.arch).to(self.device)
        if self.checkpoint is not None:
            self.model.load_state_dict(torch.load(self.checkpoint, map_location=self.device, weights_only=True))
        elif self.train is not None:
            step_loss, loader_cls = self.training_setup()
            self.history = train_loop(self, data, self.train, step_loss, self.run_dir, self.verbose, loader_cls,
                                      monitor=self.make_monitor())
        else:
            warnings.warn("SASRec sin entrenar: pesos aleatorios (pasa `train=` o `checkpoint=`)")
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
