import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .build import build_fingerprint, build_global, processed_dir
from .config import load_config
from .split import build_split, config_fingerprint, split_dir, to_csr
from .temporal_split import build_temporal_split, temporal_split_dir


class Dataset:
    """Contenedor de la capa de datos. Todo es de solo lectura por convención."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def n_users(self):
        return len(self.users)

    @property
    def n_items(self):
        return len(self.items)

    def train_items(self, user_idx):
        """Ítems vistos en train por un usuario (para `exclude_seen`)."""
        s, e = self.train_csr.indptr[user_idx], self.train_csr.indptr[user_idx + 1]
        return self.train_csr.indices[s:e]


def load_dataset(seed=42, cfg=None, rebuild=False):
    cfg = cfg or load_config()
    pdir = processed_dir(cfg)
    bi = pdir / "build_info.json"
    built = bi.exists() and json.loads(bi.read_text()).get("fingerprint") == build_fingerprint(cfg)
    if rebuild or not built:
        build_global(cfg)
    sdir = split_dir(cfg, seed)
    meta_f = sdir / "meta.json"
    fresh = meta_f.exists() and json.loads(meta_f.read_text())["fingerprint"] == config_fingerprint(cfg, seed)
    if rebuild or not fresh:
        build_split(cfg, seed)
    users = pd.read_parquet(pdir / "users.parquet")
    items = pd.read_parquet(pdir / "items.parquet")
    items = items.merge(pd.read_parquet(sdir / "item_popularity.parquet"), on="item_idx", how="left")
    val_f = sdir / "val.parquet"
    return Dataset(
        train=pd.read_parquet(sdir / "train.parquet"),
        test=pd.read_parquet(sdir / "test.parquet"),
        val=pd.read_parquet(val_f) if val_f.exists() else None,
        users=users,
        items=items,
        user_profiles=pd.read_parquet(sdir / "user_profiles.parquet"),
        train_csr=sp.load_npz(sdir / "train_csr.npz").tocsr(),
        eval_user_idx=np.load(sdir / "eligible_user_idx.npy"),
        user_to_idx=dict(zip(users.user_id, users.user_idx)),
        item_to_idx=dict(zip(items.track_id, items.item_idx)),
        idx_to_user=dict(zip(users.user_idx, users.user_id)),
        idx_to_item=dict(zip(items.item_idx, items.track_id)),
        seed=seed,
        cfg=cfg,
    )


def load_temporal_dataset(cut="test", cfg=None):
    """Dataset del split temporal en un corte de evaluación (ADR-007), con la API de `load_dataset`.

    cut="val":  relevantes = descubrimientos de val;  historial = train
    cut="test": relevantes = descubrimientos de test; historial = train + val

    `train`, `train_csr`, `items` (popularidad) y `user_profiles` vienen solo de train (F1.6): con
    eso se ajustan los modelos y se calculan las métricas de sesgo. `test` son los relevantes del
    corte y `history_csr` lo que el usuario escuchó antes del corte: se pasa al modelo con
    `model.set_history(d.history_csr)` después de `fit`.
    """
    if cut not in ("val", "test"):
        raise ValueError("cut debe ser 'val' o 'test'")
    cfg = cfg or load_config()
    meta = build_temporal_split(cfg, verbose=False)
    pdir, sdir = processed_dir(cfg), temporal_split_dir(cfg)
    users = pd.read_parquet(pdir / "users.parquet")
    items = pd.read_parquet(pdir / "items.parquet").merge(
        pd.read_parquet(sdir / "item_popularity.parquet"), on="item_idx", how="left")
    train = pd.read_parquet(sdir / "train.parquet")
    val = pd.read_parquet(sdir / "val.parquet")
    test = pd.read_parquet(sdir / "test.parquet")
    n_u, n_i = len(users), len(items)
    train_csr = to_csr(train, n_u, n_i)
    history_csr = train_csr if cut == "val" else to_csr(pd.concat([train[["user_idx", "item_idx"]],
                                                                   val[["user_idx", "item_idx"]]]), n_u, n_i)
    history_csr.data[:] = 1.0
    return Dataset(
        cut=cut, split_fingerprint=meta["fingerprint"],
        train=train, val=val, test=val if cut == "val" else test,
        users=users, items=items,
        user_profiles=pd.read_parquet(sdir / "user_profiles.parquet"),
        train_csr=train_csr, history_csr=history_csr,
        eval_user_idx=pd.read_parquet(sdir / "boundaries.parquet").user_idx.to_numpy(),
        cfg=cfg,
    )
