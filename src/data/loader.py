import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .build import build_fingerprint, build_global, processed_dir
from .config import load_config
from .split import build_split, config_fingerprint, split_dir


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
