"""Split por usuario, popularidad (solo train), grupos de ítems y perfiles de usuario.

Todo lo que caracteriza popularidad se calcula EXCLUSIVAMENTE desde train:
    dataset -> split -> popularity(train)
nunca al revés.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .build import build_fingerprint, processed_dir
from .config import load_config

MIN_VIABLE = 2  # ≥1 en train y ≥1 en test


def effective_min_interactions(cfg):
    m = cfg["split"]["min_interactions"]
    return MIN_VIABLE if m is None else max(int(m), MIN_VIABLE)


def config_fingerprint(cfg, seed):
    sub = {k: cfg[k] for k in ("split", "popularity", "item_groups", "user_profiles", "sample")}
    sub["seed"] = seed
    sub["build"] = build_fingerprint(cfg)
    return hashlib.md5(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()


def split_dir(cfg, seed):
    return processed_dir(cfg) / "splits" / f"seed_{seed}"


TRAIN, VAL, TEST = 0, 1, 2   # códigos de split (uint8; 50M strings no caben cómodos)


def make_split(inter, cfg, seed):
    """Asigna train/val/test a cada par, por usuario. Vectorizado y determinista dado `seed`.

    Cada usuario elegible recibe al menos 1 ítem en train y al menos 1 en test.
    """
    sc = cfg["split"]
    tr, va = float(sc["train_ratio"]), float(sc["val_ratio"])
    if not (0 < tr < 1) or va < 0 or tr + va >= 1:
        raise ValueError("Se requiere 0 < train_ratio, val_ratio >= 0 y train_ratio + val_ratio < 1")
    min_n = effective_min_interactions(cfg)
    inter = inter.sort_values(["user_idx", "item_idx"], kind="stable").reset_index(drop=True)
    counts = inter.groupby("user_idx").size()
    eligible = counts.index[counts >= min_n].to_numpy()
    inter = inter[inter.user_idx.isin(eligible)].reset_index(drop=True)

    n = counts.loc[eligible].to_numpy()
    starts = np.r_[0, np.cumsum(n)[:-1]]
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(inter)), inter.user_idx.to_numpy()))
    pos = np.arange(len(inter)) - np.repeat(starts, n)      # posición dentro del usuario

    n_val = np.round(va * n).astype(np.int64) if va > 0 else np.zeros(len(n), dtype=np.int64)
    n_train = np.clip(np.round(tr * n).astype(np.int64), 1, n - 1 - n_val)
    nt, nv = np.repeat(n_train, n), np.repeat(n_val, n)
    code = np.where(pos < nt, TRAIN, np.where(pos < nt + nv, VAL, TEST)).astype(np.uint8)
    label = np.empty(len(inter), dtype=np.uint8)
    label[order] = code
    inter["split"] = label
    return inter, eligible


def popularity_from_train(train, items, cfg):
    """Popularidad solo con train. Devuelve un DataFrame por ítem, alineado con item_idx.

    play_count        = suma de las escuchas (columna `count` del dataset) del ítem en train.
                        Es la definición P(i) de Lesota et al.; el dataset la provee, no se infiere.
    unique_user_count = usuarios distintos del ítem en train. Como (user, track) es clave
                        primaria del archivo de counts, coincide con "nº de interacciones".
    """
    pc = cfg["popularity"]
    n = len(items)
    plays = np.zeros(n, dtype=np.int64)
    uniq = np.zeros(n, dtype=np.int64)
    g = train.groupby("item_idx").agg(p=("play_count", "sum"), u=("user_idx", "size"))
    plays[g.index.values] = g.p.values
    uniq[g.index.values] = g.u.values
    pop = pd.DataFrame({"item_idx": items.item_idx.values,
                        "play_count": plays, "unique_user_count": uniq})
    base = pc["base_metric"]
    if base not in ("play_count", "unique_user_count"):
        raise ValueError(f"popularity.base_metric inválido: {base}")
    pop["popularity"] = pop[base]
    pop["log_popularity"] = np.log1p(pop.popularity)
    # ranking 1..N: más popular primero, empate -> item_idx menor (determinista)
    order = np.lexsort((pop.item_idx.values, -pop.popularity.values))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(1, n + 1)
    pop["pop_rank"] = rank
    # percentil = fracción de ítems con popularidad estrictamente menor (empates comparten valor)
    sorted_p = np.sort(pop.popularity.values)
    pop["pop_percentile"] = np.searchsorted(sorted_p, pop.popularity.values, side="left") / n
    pop["item_group"] = assign_item_groups(pop.popularity.values, cfg)
    return pop


def assign_item_groups(p, cfg):
    """head/middle/tail/unseen. Por bloques de igual popularidad (empates nunca se separan)."""
    gc = cfg["item_groups"]
    groups = np.full(len(p), "middle", dtype=object)
    seen = p > 0
    groups[~seen] = "unseen"
    vals, inv, cnts = np.unique(p[seen], return_inverse=True, return_counts=True)  # ascendente
    mass = vals * cnts
    total = mass.sum()
    if gc["method"] == "cumulative_mass":
        # head: bloques desde el más popular cuya masa acumulada *previa* < head_mass
        desc_mass = mass[::-1]
        before_desc = (np.cumsum(desc_mass) - desc_mass) / total
        is_head = (before_desc < gc["head_mass"])[::-1]
        before_asc = (np.cumsum(mass) - mass) / total
        is_tail = before_asc < gc["tail_mass"]
    elif gc["method"] == "quantile":
        n_seen = cnts.sum()
        # simétrico a cumulative_mass: un bloque es head/tail si *empieza* dentro del cuantil
        # (fracción de ítems vistos más populares / menos populares que el bloque)
        below = (np.cumsum(cnts) - cnts) / n_seen
        above = 1 - (below + cnts / n_seen)
        is_head = above < gc["head_quantile"]
        is_tail = below < gc["tail_quantile"]
    else:
        raise ValueError(f"item_groups.method inválido: {gc['method']}")
    is_tail &= ~is_head
    blk = np.where(is_head, "head", np.where(is_tail, "tail", "middle"))
    groups[seen] = blk[inv]
    return groups


def build_user_profiles(train, pop, users, eligible, cfg):
    pc = cfg["user_profiles"]
    t = train.merge(pop[["item_idx", "popularity"]], on="item_idx")
    agg = t.groupby("user_idx").popularity.agg(n_items="size", mean_pop="mean", median_pop="median")
    prof = agg.reindex(eligible).reset_index().rename(columns={"index": "user_idx"})
    prof["mainstreaminess"] = prof["median_pop"] if pc["mainstreaminess"] == "median" else prof["mean_pop"]
    if pc["mainstreaminess"] not in ("median", "mean"):
        raise ValueError("user_profiles.mainstreaminess debe ser median|mean")
    # terciles por rank con desempate determinista (user_idx)
    order = np.lexsort((prof.user_idx.values, prof.mainstreaminess.values))
    pos = np.empty(len(prof), dtype=np.int64)
    pos[order] = np.arange(len(prof))
    tercile = (pos * 3) // len(prof)
    prof["user_group"] = np.array(["niche", "middle", "mainstream"], dtype=object)[tercile]
    prof = prof.merge(users[["user_idx", "user_id"]], on="user_idx")
    cols = ["user_id", "user_idx", "n_items", "mean_pop", "median_pop", "mainstreaminess", "user_group"]
    return prof[cols]


def to_csr(df, n_users, n_items):
    m = sp.csr_matrix((np.ones(len(df), dtype=np.float32), (df.user_idx.values, df.item_idx.values)),
                      shape=(n_users, n_items))
    m.sum_duplicates()
    return m


def build_split(cfg=None, seed=None):
    cfg = cfg or load_config()
    seed = cfg["split"]["seed"] if seed is None else seed
    pdir = processed_dir(cfg)
    users = pd.read_parquet(pdir / "users.parquet")
    items = pd.read_parquet(pdir / "items.parquet")
    inter = pd.read_parquet(pdir / "interactions.parquet")
    labeled, eligible = make_split(inter, cfg, seed)
    train = labeled[labeled.split == TRAIN].drop(columns="split").reset_index(drop=True)
    val = labeled[labeled.split == VAL].drop(columns="split").reset_index(drop=True)
    test = labeled[labeled.split == TEST].drop(columns="split").reset_index(drop=True)
    pop = popularity_from_train(train, items, cfg)
    prof = build_user_profiles(train, pop, users, eligible, cfg)
    out = split_dir(cfg, seed)
    out.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out / "train.parquet", index=False)
    test.to_parquet(out / "test.parquet", index=False)
    if len(val):
        val.to_parquet(out / "val.parquet", index=False)
    elif (out / "val.parquet").exists():
        (out / "val.parquet").unlink()
    pop.to_parquet(out / "item_popularity.parquet", index=False)
    prof.to_parquet(out / "user_profiles.parquet", index=False)
    sp.save_npz(out / "train_csr.npz", to_csr(train, len(users), len(items)))
    np.save(out / "eligible_user_idx.npy", eligible)
    (out / "meta.json").write_text(json.dumps({
        "fingerprint": config_fingerprint(cfg, seed), "seed": seed,
        "min_interactions_effective": effective_min_interactions(cfg),
        "eligible_users": int(len(eligible)), "train": len(train), "val": len(val), "test": len(test)}, indent=2))
    return out
