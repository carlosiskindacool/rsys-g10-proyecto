"""Paso 1: construir tablas globales (independientes del split) en data/processed.

Entrada: `userid_trackid_count.tsv.bz2` (50.016.042 filas, una por par user-track).
Salida : users.parquet, items.parquet, interactions.parquet, build_info.json

Los índices densos (`user_idx`, `item_idx`) se asignan por orden del id original
(user_id ascendente, track_id lexicográfico), así que son estables entre seeds de split.
Las interacciones NO guardan el `track_id` original (16 caracteres x 50M filas = >3 GB);
la correspondencia vive en items.parquet.
"""
import hashlib
import json

import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .raw import iter_counts


def processed_dir(cfg):
    return ROOT / cfg["paths"]["processed"]


def build_fingerprint(cfg):
    """Identifica la construcción: si cambia el submuestreo, hay que reconstruir."""
    sub = {"dataset": cfg["dataset"]["name"], "sample": cfg["sample"]}
    return hashlib.md5(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()


def _scan_counts(cfg):
    """Un solo barrido del archivo de counts.

    Devuelve (user_ids, track_codes, counts, track_vocab) con los códigos ya referidos
    al vocabulario global ordenado de tracks.
    """
    parts, vocabs = [], []
    for ch in iter_counts(cfg):
        codes, uniques = pd.factorize(ch.track_id, sort=False)
        parts.append((ch.user_id.to_numpy(np.int32), codes.astype(np.int32),
                      ch["count"].to_numpy(np.int32), len(vocabs)))
        vocabs.append(pd.Index(uniques))
    vocab = vocabs[0]
    for v in vocabs[1:]:
        vocab = vocab.union(v)
    vocab = pd.Index(sorted(vocab), name="track_id")           # orden lexicográfico estable
    remap = [vocab.get_indexer(v).astype(np.int32) for v in vocabs]
    u = np.concatenate([p[0] for p in parts])
    i = np.concatenate([remap[p[3]][p[1]] for p in parts])
    c = np.concatenate([p[2] for p in parts])
    return u, i, c, vocab


def build_global(cfg=None):
    cfg = cfg or load_config()
    out = processed_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)

    user_ids, item_idx, play_count, track_vocab = _scan_counts(cfg)
    all_users = np.unique(user_ids)

    # submuestreo de usuarios (determinista). El catálogo de ítems nunca se filtra.
    sc = cfg["sample"]
    n = sc.get("n_users")
    if n is not None and int(n) < len(all_users):
        rng = np.random.default_rng(int(sc["seed"]))
        kept = np.sort(rng.choice(all_users, size=int(n), replace=False))
        mask = np.isin(user_ids, kept)
        user_ids, item_idx, play_count = user_ids[mask], item_idx[mask], play_count[mask]
    else:
        kept = all_users

    users = pd.DataFrame({"user_id": kept.astype("int64"),
                          "user_idx": np.arange(len(kept), dtype="int64")})
    items = pd.DataFrame({"track_id": track_vocab.to_numpy(),
                          "item_idx": np.arange(len(track_vocab), dtype="int64")})

    user_idx = np.searchsorted(kept, user_ids).astype("int64")
    inter = pd.DataFrame({"user_idx": user_idx, "item_idx": item_idx.astype("int64"),
                          "play_count": play_count.astype("int64")})
    inter = inter.sort_values(["user_idx", "item_idx"], kind="stable").reset_index(drop=True)

    assert not inter.duplicated(["user_idx", "item_idx"]).any(), \
        "el archivo de counts debería tener (user, track) como clave primaria"

    users.to_parquet(out / "users.parquet", index=False)
    items.to_parquet(out / "items.parquet", index=False)
    inter.to_parquet(out / "interactions.parquet", index=False)
    (out / "build_info.json").write_text(json.dumps({
        "fingerprint": build_fingerprint(cfg),
        "dataset": cfg["dataset"]["name"],
        "users_in_source": int(len(all_users)), "users": len(users),
        "items": len(items), "pairs": len(inter),
        "plays": int(inter.play_count.sum()),
        "sample": cfg["sample"]}, indent=2))
    return users, items, inter
