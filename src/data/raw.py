"""Lectura de los archivos raw de Music4All-Onion. Todo en streaming: son 50M/253M filas."""
import pandas as pd

from .config import ROOT, load_config

COUNT_DTYPES = {"user_id": "int32", "track_id": "string", "count": "int32"}
EVENT_DTYPES = {"user_id": "int32", "track_id": "string", "timestamp": "string"}


def raw_path(name, cfg=None):
    cfg = cfg or load_config()
    return ROOT / cfg["paths"]["raw"] / cfg["raw_files"][name]


def iter_counts(cfg=None, chunksize=2_000_000, usecols=None):
    """Bloques de `userid_trackid_count.tsv.bz2` (user_id, track_id, count).

    Una fila por par (user, track): `count` es el número de escuchas de ese usuario
    sobre ese track, provisto por el dataset (no inferido).
    """
    return pd.read_csv(raw_path("counts", cfg), sep="\t", chunksize=chunksize,
                       usecols=usecols, dtype=COUNT_DTYPES)


def iter_events(cfg=None, chunksize=5_000_000, usecols=None):
    """Bloques de `userid_trackid_timestamp.tsv.bz2` (user_id, track_id, timestamp).

    Una fila por escucha individual. ~253M filas: no cargar nunca entero.
    """
    return pd.read_csv(raw_path("events", cfg), sep="\t", chunksize=chunksize,
                       usecols=usecols, dtype=EVENT_DTYPES)


def read_header(name, cfg=None, n=5):
    """Primeras `n` filas de un archivo raw, para inspección/validación de formato."""
    return pd.read_csv(raw_path(name, cfg), sep="\t", nrows=n, dtype="string")
