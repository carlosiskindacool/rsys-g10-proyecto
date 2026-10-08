import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .build import build_global, processed_dir
from .config import load_config
from .split import build_split, config_fingerprint, split_dir


class Dataset:
    """Contenedor de la capa de datos. Todo es de solo lectura por convención."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def get_artist_country(self, source="origin"):
        """País (ISO-2, UNKNOWN o UNMAPPED) de cada ítem según la fuente.

        Los metadatos están indexados por item_id (ver reports/data_quality.md). Devuelve una
        pd.Series indexada por item_idx (alineada con las columnas de train_csr).
        """
        if source not in ("origin", "active", "musicbrainz"):
            raise ValueError("source debe ser 'origin', 'active' o 'musicbrainz'")
        return self.item_country.set_index("item_idx")[source]


def load_dataset(seed=42, cfg=None, rebuild=False):
    cfg = cfg or load_config()
    pdir = processed_dir(cfg)
    if rebuild or not (pdir / "interactions.parquet").exists():
        build_global(cfg)
    sdir = split_dir(cfg, seed)
    meta_f = sdir / "meta.json"
    fresh = meta_f.exists() and json.loads(meta_f.read_text())["fingerprint"] == config_fingerprint(cfg, seed)
    if rebuild or not fresh:
        build_split(cfg, seed)
    users = pd.read_parquet(pdir / "users.parquet")
    items = pd.read_parquet(pdir / "items.parquet")
    pop = pd.read_parquet(sdir / "item_popularity.parquet").drop(columns="item_id")
    items = items.merge(pop, on="item_idx", how="left")
    val_f = sdir / "val.parquet"
    return Dataset(
        train=pd.read_parquet(sdir / "train.parquet"),
        test=pd.read_parquet(sdir / "test.parquet"),
        val=pd.read_parquet(val_f) if val_f.exists() else None,
        users=users,
        items=items,
        user_profiles=pd.read_parquet(sdir / "user_profiles.parquet"),
        item_country=pd.read_parquet(pdir / "item_country.parquet"),
        train_csr=sp.load_npz(sdir / "train_csr.npz").tocsr(),
        eval_user_idx=np.load(sdir / "eligible_user_idx.npy"),
        user_to_idx=dict(zip(users.user_id, users.user_idx)),
        item_to_idx=dict(zip(items.item_id, items.item_idx)),
        idx_to_user=dict(zip(users.user_idx, users.user_id)),
        idx_to_item=dict(zip(items.item_idx, items.item_id)),
        seed=seed,
        cfg=cfg,
    )
