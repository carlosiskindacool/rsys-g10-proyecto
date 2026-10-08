"""Paso 2: construir tablas globales (independientes del split) en data/processed."""
import json

import numpy as np
import pandas as pd

from .config import ROOT, load_config
from .countries import normalize_country
from .raw import SOURCES, read_interactions, read_metadata, read_user_country


def processed_dir(cfg):
    return ROOT / cfg["paths"]["processed"]


def _to_int(s):
    out = s.astype("int64")
    assert (out.astype(str) == s).all(), "IDs no son enteros canónicos; se perdería el ID original"
    return out


def build_global(cfg=None):
    cfg = cfg or load_config()
    out = processed_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    c = cfg["countries"]

    raw = read_interactions(cfg)
    uc = read_user_country(cfg)
    uc["user_id"] = _to_int(uc.user_id)
    uc["country"], _ = normalize_country(uc.country, c)

    # usuarios con país ambiguo
    conflict = uc.user_id[uc.user_id.duplicated(keep=False)].unique()
    policy = cfg["users"]["country_conflict"]
    if policy == "drop":
        uc = uc[~uc.user_id.isin(conflict)]
    elif policy == "keep_first":
        uc = uc.drop_duplicates("user_id", keep="first")
    else:
        raise ValueError(f"users.country_conflict desconocido: {policy}")

    for col in ("user_id", "item_id", "artist_id"):
        raw[col] = _to_int(raw[col])
    raw = raw[raw.user_id.isin(uc.user_id)]

    # artista por ítem (no funcional en los datos): modo, empate -> menor id; solo informativo
    art = raw.groupby(["item_id", "artist_id"]).size().rename("n").reset_index()
    art = art.sort_values(["item_id", "n", "artist_id"], ascending=[True, False, True])
    n_art = art.groupby("item_id").size().rename("n_artist_ids")
    art = art.drop_duplicates("item_id")[["item_id", "artist_id"]].merge(n_art, on="item_id")

    # interacciones: pares únicos + n_streams
    inter = raw.groupby(["user_id", "item_id"]).size().rename("n_streams").reset_index()
    if not cfg["interactions"]["dedupe_pairs"]:
        raise NotImplementedError("Solo dedupe_pairs=true está soportado")

    users = uc.sort_values("user_id", key=lambda s: s).reset_index(drop=True)[["user_id", "country"]]
    users.insert(1, "user_idx", np.arange(len(users), dtype="int64"))
    items = art.sort_values("item_id").reset_index(drop=True)
    items.insert(1, "item_idx", np.arange(len(items), dtype="int64"))

    inter = inter.merge(users[["user_id", "user_idx"]], on="user_id").merge(items[["item_id", "item_idx"]], on="item_id")
    inter = inter.sort_values(["user_idx", "item_idx"]).reset_index(drop=True)
    inter = inter[["user_id", "item_id", "user_idx", "item_idx", "n_streams"]]

    # país por fuente, con la clave resuelta en config
    key = cfg["metadata_join_key"]
    if key != "item_id":
        raise NotImplementedError(f"metadata_join_key={key!r}: solo 'item_id' está implementado (ver reports/data_quality.md)")
    ic = items[["item_id", "item_idx"]].copy()
    for s in SOURCES:
        m = read_metadata(s, cfg)
        m["item_id"] = _to_int(m.item_id)
        m = m.rename(columns={"country": f"{s}_raw"})
        m[s], _ = normalize_country(m[f"{s}_raw"], c)
        ic = ic.merge(m[["item_id", f"{s}_raw", s]], on="item_id", how="left")
        ic[s] = ic[s].fillna(c["unknown_label"])      # ítem sin fila en metadatos = sin etiqueta
        ic[f"{s}_raw"] = ic[f"{s}_raw"].fillna("")

    users.to_parquet(out / "users.parquet", index=False)
    items.to_parquet(out / "items.parquet", index=False)
    inter.to_parquet(out / "interactions.parquet", index=False)
    ic.to_parquet(out / "item_country.parquet", index=False)
    (out / "build_info.json").write_text(json.dumps({
        "users": len(users), "items": len(items), "pairs": len(inter),
        "streams": int(inter.n_streams.sum()), "conflict_users": [int(x) for x in conflict],
        "conflict_policy": policy}, indent=2))
    return users, items, inter, ic
