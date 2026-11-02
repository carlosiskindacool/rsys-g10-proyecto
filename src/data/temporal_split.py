"""F1.5 — Split temporal train/val/test por usuario, sobre las secuencias de F1.1 (ADR-006),
y F1.6 — popularidad, grupos de ítems y perfiles de usuario calculados solo con su train.

La unidad del split son los **descubrimientos** (primeras escuchas, ADR-002), porque son lo que el
modelo predice y lo que se evalúa. Para cada usuario elegible, en orden cronológico:

    primeros ~80% de sus descubrimientos -> train
    siguientes ~10%                       -> val
    últimos ~10%                          -> test

Cada evento pertenece al tramo del último descubrimiento ocurrido hasta él: una re-escucha queda en el
tramo donde sucede (es contexto, nunca objetivo). Así ningún evento de val o test es anterior a un
evento de train del mismo usuario. Cada trayectoria es continua (ADR-003).

Salida en data/processed/splits/temporal/:
    boundaries.parquet  user_idx, n_events, n_first, n_train, n_val, n_test,
                        train_end, val_end (posición del primer evento de val / test dentro del usuario),
                        t_val, t_test (timestamp de esos eventos)
    train.parquet       pares (user_idx, item_idx, play_count) con las escuchas dentro de train;
                        mismo esquema que el train de H1, para baselines y popularidad (F1.6, F3.2)
    val.parquet         descubrimientos de val  (user_idx, item_idx, ts)
    test.parquet        descubrimientos de test (user_idx, item_idx, ts)
    item_popularity.parquet  F1.6: P(i) y grupos head/middle/tail con el train temporal (mismas columnas que H1)
    user_profiles.parquet    F1.6: mainstreaminess y terciles niche/middle/mainstream con el train temporal
    meta.json           huella, configuración y totales
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .build import processed_dir
from .config import load_config
from .split import build_user_profiles, popularity_from_train
from .temporal import build_sequences, sequences_dir, sequences_fingerprint

VERSION = 2   # 2: agrega popularidad y perfiles (F1.6)
TRAIN, VAL, TEST = 0, 1, 2


def temporal_split_dir(cfg):
    return processed_dir(cfg) / "splits" / "temporal"


def temporal_split_fingerprint(cfg):
    sub = {"version": VERSION, "sequences": sequences_fingerprint(cfg),
           "temporal_split": cfg["temporal_split"], "episodes": cfg["episodes"],
           **{k: cfg[k] for k in ("popularity", "item_groups", "user_profiles")}}
    return hashlib.md5(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()


def segment_sizes(n_first, cfg):
    """Descubrimientos por tramo (redondeo hacia arriba en .5). Val y test reciben al menos 1."""
    sc = cfg["temporal_split"]
    va, te = float(sc["val_ratio"]), float(sc["test_ratio"])
    if not (0 < va < 1 and 0 < te < 1 and va + te < 1):
        raise ValueError("temporal_split: se requiere 0 < val_ratio, test_ratio y val_ratio + test_ratio < 1")
    n_first = np.asarray(n_first, dtype=np.int64)
    n_test = np.maximum(1, np.floor(te * n_first + 0.5).astype(np.int64))
    n_val = np.maximum(1, np.floor(va * n_first + 0.5).astype(np.int64))
    return n_first - n_val - n_test, n_val, n_test


def assign_segments(ev, cfg):
    """Etiqueta cada evento con su tramo. `ev` ordenado por (user_idx, ts), con usuarios completos.

    Devuelve (eventos de usuarios elegibles con columna `seg`, una fila por usuario elegible).
    """
    min_first = int(cfg["temporal_split"]["min_first_listens"])
    if min_first < 3:
        raise ValueError("temporal_split.min_first_listens debe ser >= 3 (1 train, 1 val, 1 test)")
    u = ev.user_idx.to_numpy()
    first = ev.is_first_listen.to_numpy()
    t = ev.ts.to_numpy()
    starts = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    n_events = np.diff(np.r_[starts, len(u)])
    users = u[starts]
    k = np.cumsum(first)
    k_local = k - np.repeat(np.r_[0, k[starts[1:] - 1]], n_events)   # descubrimientos hasta el evento
    n_first = k_local[np.r_[starts[1:] - 1, len(u) - 1]]

    n_train, n_val, n_test = segment_sizes(n_first, cfg)
    nt, nv = np.repeat(n_train, n_events), np.repeat(n_val, n_events)
    seg = np.where(k_local <= nt, TRAIN, np.where(k_local <= nt + nv, VAL, TEST)).astype(np.int8)
    pos = np.arange(len(u)) - np.repeat(starts, n_events)

    def segment_start(mask):
        """Posición y timestamp del evento que abre un tramo, por usuario (-1 si no existe)."""
        idx = np.flatnonzero(mask)
        grp = np.searchsorted(starts, idx, side="right") - 1
        p = np.full(len(users), -1, dtype=np.int64)
        ts_ = np.full(len(users), -1, dtype=np.int64)
        p[grp], ts_[grp] = pos[idx], t[idx]
        return p, ts_

    val_pos, val_ts = segment_start(first & (k_local == nt + 1))
    test_pos, test_ts = segment_start(first & (k_local == nt + nv + 1))
    elig = n_first >= min_first
    bnd = pd.DataFrame({"user_idx": users, "n_events": n_events, "n_first": n_first,
                        "n_train": n_train, "n_val": n_val, "n_test": n_test,
                        "train_end": val_pos, "val_end": test_pos, "t_val": val_ts, "t_test": test_ts})
    ev = ev.assign(seg=seg)[np.repeat(elig, n_events)]
    return ev.reset_index(drop=True), bnd[elig].reset_index(drop=True)


def build_temporal_split(cfg=None, rebuild=False, verbose=True):
    """Construye (o reutiliza, si la huella coincide) el split temporal."""
    cfg = cfg or load_config()
    out = temporal_split_dir(cfg)
    meta_f = out / "meta.json"
    fp = temporal_split_fingerprint(cfg)
    if not rebuild and meta_f.exists() and json.loads(meta_f.read_text()).get("fingerprint") == fp:
        return json.loads(meta_f.read_text())
    if cfg["episodes"]["session_gap_minutes"] is not None:
        raise NotImplementedError("ADR-003: el split asume trayectorias continuas por usuario")

    info = build_sequences(cfg, verbose=verbose)
    sdir = sequences_dir(cfg)
    trains, vals, tests, bnds = [], [], [], []
    users_total = 0
    for n, part in enumerate(info["parts"]):
        ev = pq.read_table(sdir / part["file"]).to_pandas()
        users_total += ev.user_idx.nunique()
        ev, bnd = assign_segments(ev, cfg)
        trains.append(ev[ev.seg == TRAIN].groupby(["user_idx", "item_idx"]).size()
                      .rename("play_count").reset_index())
        f = ev[ev.is_first_listen]
        vals.append(f.loc[f.seg == VAL, ["user_idx", "item_idx", "ts"]])
        tests.append(f.loc[f.seg == TEST, ["user_idx", "item_idx", "ts"]])
        bnds.append(bnd)
        if verbose:
            print(f"  split temporal: parte {n + 1}/{len(info['parts'])}", flush=True)

    i64 = {"user_idx": "int64", "item_idx": "int64"}
    train = pd.concat(trains, ignore_index=True).astype({**i64, "play_count": "int64"})
    val = pd.concat(vals, ignore_index=True).astype({**i64, "ts": "int64"})
    test = pd.concat(tests, ignore_index=True).astype({**i64, "ts": "int64"})
    bnd = pd.concat(bnds, ignore_index=True)
    firsts = int(bnd.n_first.sum())
    if len(train) + len(val) + len(test) != firsts:
        raise AssertionError("cada descubrimiento debe caer en exactamente un tramo")

    # F1.6: todo lo que caracteriza popularidad sale SOLO de train
    pdir = processed_dir(cfg)
    items = pd.read_parquet(pdir / "items.parquet")
    users = pd.read_parquet(pdir / "users.parquet")
    pop = popularity_from_train(train, items, cfg)
    prof = build_user_profiles(train, pop, users, bnd.user_idx.to_numpy(), cfg)

    out.mkdir(parents=True, exist_ok=True)
    pop.to_parquet(out / "item_popularity.parquet", index=False)
    prof.to_parquet(out / "user_profiles.parquet", index=False)
    train.to_parquet(out / "train.parquet", index=False)
    val.to_parquet(out / "val.parquet", index=False)
    test.to_parquet(out / "test.parquet", index=False)
    bnd.to_parquet(out / "boundaries.parquet", index=False)
    meta = {
        "fingerprint": fp, "version": VERSION, "temporal_split": cfg["temporal_split"],
        "users_in_sequences": int(users_total), "eligible_users": int(len(bnd)),
        "users_below_min_first": int(users_total - len(bnd)),
        "first_listens": firsts, "train_pairs": int(len(train)), "train_plays": int(train.play_count.sum()),
        "val": int(len(val)), "test": int(len(test)),
        "popularity": _concentration(pop, cfg),
        "user_groups": {k: int(v) for k, v in prof.user_group.value_counts().sort_index().items()},
    }
    meta_f.write_text(json.dumps(meta, indent=2))
    return meta


def _gini(x):
    """Misma definición que `audit.gini` (H1); copiada para no importar matplotlib en la capa de datos."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def _concentration(pop, cfg):
    p = np.sort(pop.popularity.to_numpy())[::-1].astype(float)
    share = lambda q: float(p[: max(1, int(round(q * len(p))))].sum() / p.sum())
    return {"base_metric": cfg["popularity"]["base_metric"], "total": int(p.sum()), "gini": round(_gini(p), 4),
            "top1_share": round(share(0.01), 4), "top10_share": round(share(0.10), 4),
            "items_by_group": {k: int(v) for k, v in pop.item_group.value_counts().sort_index().items()}}


def load_temporal_split(cfg=None):
    """(train, val, test, boundaries) del split temporal, construyéndolo si falta o está viejo."""
    cfg = cfg or load_config()
    build_temporal_split(cfg, verbose=False)
    d = temporal_split_dir(cfg)
    return tuple(pd.read_parquet(d / f"{n}.parquet") for n in ("train", "val", "test", "boundaries"))


def load_temporal_popularity(cfg=None):
    """(item_popularity, user_profiles) calculados solo con el train temporal (F1.6)."""
    cfg = cfg or load_config()
    build_temporal_split(cfg, verbose=False)
    d = temporal_split_dir(cfg)
    return pd.read_parquet(d / "item_popularity.parquet"), pd.read_parquet(d / "user_profiles.parquet")


if __name__ == "__main__":
    print(json.dumps(build_temporal_split(), indent=2))
