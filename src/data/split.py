"""Split por usuario, popularidad (solo train), grupos de ítems y perfiles de usuario."""
import hashlib
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .build import processed_dir
from .config import load_config

MIN_VIABLE = 2  # ≥1 en train y ≥1 en test


def effective_min_interactions(cfg):
    m = cfg["split"]["min_interactions"]
    return MIN_VIABLE if m is None else max(int(m), MIN_VIABLE)


def config_fingerprint(cfg, seed):
    sub = {k: cfg[k] for k in ("split", "popularity", "item_groups", "user_profiles", "interactions", "users", "metadata_join_key")}
    sub["seed"] = seed
    return hashlib.md5(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()


def split_dir(cfg, seed):
    return processed_dir(cfg) / "splits" / f"seed_{seed}"


def make_split(inter, cfg, seed):
    """Asigna 'train'/'val'/'test' a cada par. Determinista: usuarios en orden de user_idx, un RNG por seed."""
    sc = cfg["split"]
    tr, va = float(sc["train_ratio"]), float(sc["val_ratio"])
    if not (0 < tr < 1) or va < 0 or tr + va >= 1:
        raise ValueError("Se requiere 0 < train_ratio, val_ratio >= 0 y train_ratio + val_ratio < 1")
    min_n = effective_min_interactions(cfg)
    inter = inter.sort_values(["user_idx", "item_idx"]).reset_index(drop=True)
    counts = inter.groupby("user_idx").size()
    eligible = counts.index[counts >= min_n]
    inter = inter[inter.user_idx.isin(eligible)].reset_index(drop=True)
    bounds = np.r_[0, np.cumsum(counts.loc[eligible].values)]
    rng = np.random.default_rng(seed)
    label = np.empty(len(inter), dtype=object)
    for i in range(len(eligible)):
        n = bounds[i + 1] - bounds[i]
        perm = rng.permutation(n)
        n_val = int(round(va * n)) if va > 0 else 0
        n_train = int(np.clip(round(tr * n), 1, n - 1 - n_val))
        lab = np.empty(n, dtype=object)
        lab[perm[:n_train]] = "train"
        lab[perm[n_train:n_train + n_val]] = "val"
        lab[perm[n_train + n_val:]] = "test"
        label[bounds[i]:bounds[i + 1]] = lab
    inter["split"] = label
    return inter, np.asarray(eligible)


def popularity_from_train(train, items, cfg):
    """Popularidad solo con train. Devuelve DataFrame por ítem (todos, alineado con item_idx)."""
    pc = cfg["popularity"]
    n = len(items)
    cnt = np.zeros(n, dtype=np.int64)
    uniq = np.zeros(n, dtype=np.int64)
    g = train.groupby("item_idx").agg(s=("n_streams", "sum"), u=("user_idx", "nunique"))
    cnt[g.index.values] = g.s.values
    uniq[g.index.values] = g.u.values
    pop = pd.DataFrame({"item_id": items.item_id.values, "item_idx": items.item_idx.values,
                        "interaction_count": cnt, "unique_user_count": uniq})
    base = pc["base_metric"]
    if base not in ("interaction_count", "unique_user_count"):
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
    prof = prof.merge(users[["user_idx", "user_id", "country"]], on="user_idx")
    cols = ["user_id", "user_idx", "country", "n_items", "mean_pop", "median_pop", "mainstreaminess", "user_group"]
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
    train = labeled[labeled.split == "train"].drop(columns="split").reset_index(drop=True)
    val = labeled[labeled.split == "val"].drop(columns="split").reset_index(drop=True)
    test = labeled[labeled.split == "test"].drop(columns="split").reset_index(drop=True)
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
