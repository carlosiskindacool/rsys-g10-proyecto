"""F1.1 — Secuencias temporales por usuario a partir de los 253M eventos.

El archivo de eventos NO viene agrupado por usuario: los usuarios aparecen intercalados en
tramos cortos (en las primeras 2M filas, ~2.000 usuarios repartidos en ~63.000 tramos). No se
puede ordenar usuario por usuario mientras se lee, así que se construye en dos pasadas:

1. Streaming del bz2: cada evento se traduce a (user_idx, item_idx, ts, file_pos) y se reparte
   en `n_buckets` archivos temporales por rango de user_idx.
2. Cada bucket cabe en memoria: se ordena por (user_idx, ts, file_pos), se aplica la política de
   timestamps (ADR-005) y se marca `is_first_listen` (ADR-002).

`file_pos` es la posición de la fila en el archivo descargado: desempatar por ella es exactamente
"orden de aparición en el archivo" (ADR-005), sin depender de la estabilidad del sort.

Salida en data/processed/sequences/:
    part-NNN.parquet  user_idx, item_idx, ts (segundos epoch), is_first_listen;
                      ordenado por user_idx y, dentro de cada usuario, cronológicamente
    users.parquet     user_idx, n_events, n_first, first_ts, last_ts
    info.json         huella, totales, usuarios excluidos, rango de user_idx por parte, md5
"""
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .build import build_fingerprint, processed_dir
from .config import load_config
from .raw import iter_events

VERSION = 1
REC = np.dtype([("u", "<i4"), ("i", "<i4"), ("t", "<i8"), ("p", "<i8")])


def sequences_dir(cfg):
    return processed_dir(cfg) / "sequences"


def sequences_fingerprint(cfg):
    """Cambia si cambia el build global, la política de `sequences` o el formato de salida."""
    sub = {"version": VERSION, "build": build_fingerprint(cfg), "sequences": cfg["sequences"]}
    return hashlib.md5(json.dumps(sub, sort_keys=True, default=str).encode()).hexdigest()


def _epoch(s):
    return int(np.datetime64(pd.Timestamp(s), "s").astype("int64"))


def _to_seconds(ts):
    t = pd.to_datetime(ts, format="%Y-%m-%d %H:%M:%S").to_numpy()
    if np.isnat(t).any():
        raise ValueError("hay timestamps faltantes o con otro formato en el archivo de eventos")
    return t.astype("datetime64[s]").astype("int64")


def _scatter(cfg, tmp, n_buckets, chunksize, verbose):
    """Pasada 1: reparte los eventos en buckets por rango de user_idx."""
    pdir = processed_dir(cfg)
    kept = pd.read_parquet(pdir / "users.parquet").user_id.to_numpy()      # ordenado ascendente
    vocab = pd.Index(pd.read_parquet(pdir / "items.parquet").track_id)
    n_users = len(kept)
    files = [open(tmp / f"bucket-{b:03d}.bin", "wb") for b in range(n_buckets)]
    pos = rows = sampled_out = 0
    try:
        for n, ch in enumerate(iter_events(cfg, chunksize=chunksize)):
            m = len(ch)
            uid = ch.user_id.to_numpy()
            u = np.searchsorted(kept, uid)
            ok = u < n_users
            ok[ok] = kept[u[ok]] == uid[ok]                 # usuarios fuera del submuestreo
            i = vocab.get_indexer(ch.track_id)
            if (i < 0).any():
                raise ValueError(f"{int((i < 0).sum())} eventos con track_id fuera del catálogo")
            rec = np.empty(int(ok.sum()), dtype=REC)
            rec["u"], rec["i"] = u[ok], i[ok]
            rec["t"] = _to_seconds(ch.timestamp)[ok]
            rec["p"] = np.arange(pos, pos + m, dtype=np.int64)[ok]
            b = rec["u"].astype(np.int64) * n_buckets // n_users
            for k in np.unique(b):
                rec[b == k].tofile(files[k])
            pos += m; rows += int(ok.sum()); sampled_out += int((~ok).sum())
            if verbose:
                print(f"  secuencias, pasada 1: {pos:,} eventos leídos ({n + 1} bloques)", flush=True)
    finally:
        for f in files:
            f.close()
    return pos, sampled_out


def _sort_bucket(rec, min_ts, policy):
    """Pasada 2 sobre un bucket: orden cronológico, política de timestamps e is_first_listen."""
    rec = rec[np.lexsort((rec["p"], rec["t"], rec["u"]))]
    bad = rec["t"] < min_ts
    bad_users = np.unique(rec["u"][bad])
    if policy == "drop_user":
        drop = np.isin(rec["u"], bad_users)
    elif policy == "drop_events":
        drop = bad
    else:
        raise ValueError(f"invalid_timestamp_policy desconocida: {policy}")
    excluded = {int(x): int((drop & (rec["u"] == x)).sum()) for x in bad_users}
    rec = rec[~drop]
    first = ~pd.DataFrame({"u": rec["u"], "i": rec["i"]}).duplicated().to_numpy()
    same = np.r_[False, (rec["u"][1:] == rec["u"][:-1]) & (rec["t"][1:] == rec["t"][:-1])]
    return rec, first, excluded, int(same.sum())


def build_sequences(cfg=None, rebuild=False, n_buckets=32, chunksize=5_000_000, verbose=True):
    """Construye (o reutiliza, si la huella coincide) las secuencias en data/processed/sequences/."""
    cfg = cfg or load_config()
    out = sequences_dir(cfg)
    info_f = out / "info.json"
    fp = sequences_fingerprint(cfg)
    if not rebuild and info_f.exists() and json.loads(info_f.read_text()).get("fingerprint") == fp:
        return json.loads(info_f.read_text())

    sc = cfg["sequences"]
    if sc["tie_break"] != "file_order":
        raise ValueError(f"tie_break no soportado: {sc['tie_break']}")
    min_ts = _epoch(sc["min_valid_timestamp"])

    if out.exists():
        shutil.rmtree(out)
    tmp = out / "_tmp"
    tmp.mkdir(parents=True)
    read, sampled_out = _scatter(cfg, tmp, n_buckets, chunksize, verbose)

    md5 = hashlib.md5()
    parts, summaries, excluded = [], [], {}
    events = firsts = ties = 0
    for b in range(n_buckets):
        rec = np.fromfile(tmp / f"bucket-{b:03d}.bin", dtype=REC)
        rec, first, exc, tb = _sort_bucket(rec, min_ts, sc["invalid_timestamp_policy"])
        excluded.update(exc)
        ties += tb
        if len(rec) == 0:
            continue
        table = pa.table({"user_idx": rec["u"], "item_idx": rec["i"], "ts": rec["t"],
                          "is_first_listen": first})
        name = f"part-{len(parts):03d}.parquet"
        pq.write_table(table, out / name, row_group_size=1_000_000)
        for col in (rec["u"], rec["i"], rec["t"], first):
            md5.update(np.ascontiguousarray(col).tobytes())
        parts.append({"file": name, "user_min": int(rec["u"][0]), "user_max": int(rec["u"][-1]),
                      "rows": int(len(rec))})
        df = pd.DataFrame({"user_idx": rec["u"], "ts": rec["t"], "first": first})
        summaries.append(df.groupby("user_idx").agg(n_events=("ts", "size"), n_first=("first", "sum"),
                                                    first_ts=("ts", "min"), last_ts=("ts", "max")))
        events += len(rec); firsts += int(first.sum())
        if verbose:
            print(f"  secuencias, pasada 2: bucket {b + 1}/{n_buckets}", flush=True)
    shutil.rmtree(tmp)

    users = pd.concat(summaries).reset_index()
    users.to_parquet(out / "users.parquet", index=False)
    info = {
        "fingerprint": fp, "version": VERSION, "sequences": sc,
        "events_read": read, "events_sampled_out": sampled_out,
        "excluded_users": {str(k): v for k, v in sorted(excluded.items())},
        "events_excluded": int(sum(excluded.values())),
        "events": int(events), "first_listens": int(firsts), "users": int(len(users)),
        "ties_within_user": int(ties), "parts": parts, "content_md5": md5.hexdigest(),
    }
    info_f.write_text(json.dumps(info, indent=2))
    return info


def load_sequences(cfg=None, users=None, columns=None):
    """Eventos ordenados por (user_idx, ts). `users`: iterable de user_idx para leer solo esos."""
    cfg = cfg or load_config()
    out = sequences_dir(cfg)
    info = json.loads((out / "info.json").read_text())
    want = None if users is None else np.unique(np.asarray(list(users), dtype=np.int64))
    tables = []
    for part in info["parts"]:
        if want is not None:
            lo, hi = np.searchsorted(want, [part["user_min"], part["user_max"] + 1])
            if lo == hi:
                continue
            flt = [("user_idx", "in", want[lo:hi].tolist())]
        else:
            flt = None
        tables.append(pq.read_table(out / part["file"], columns=columns, filters=flt))
    if not tables:
        return pd.DataFrame(columns=columns or ["user_idx", "item_idx", "ts", "is_first_listen"])
    return pa.concat_tables(tables).to_pandas()


if __name__ == "__main__":
    # `make sequences` en una máquina nueva: descarga y tablas globales si faltan.
    from .build import build_global
    from .download import download_raw

    cfg = load_config()
    download_raw(cfg)                                    # no descarga lo que ya está con md5 correcto
    bi = processed_dir(cfg) / "build_info.json"
    if not bi.exists() or json.loads(bi.read_text()).get("fingerprint") != build_fingerprint(cfg):
        build_global(cfg)
    print(json.dumps({k: v for k, v in build_sequences(cfg).items() if k != "parts"}, indent=2))
