"""Lectura de los archivos raw (sin transformar más que nombres de columna)."""
import pandas as pd

from .config import ROOT, load_config

SOURCES = ("origin", "active", "musicbrainz")


def _raw_dir(cfg):
    return ROOT / cfg["paths"]["raw"]


def read_interactions(cfg=None):
    cfg = cfg or load_config()
    df = pd.read_csv(_raw_dir(cfg) / cfg["raw_files"]["interactions"], sep=",", dtype=str, keep_default_na=False)
    df.columns = [c.split(":")[0] for c in df.columns]  # 'user_id:token' -> 'user_id'
    return df


def read_user_country(cfg=None):
    cfg = cfg or load_config()
    return pd.read_csv(_raw_dir(cfg) / cfg["raw_files"]["user_country"], dtype=str, keep_default_na=False)


def read_metadata(source, cfg=None):
    cfg = cfg or load_config()
    return pd.read_csv(_raw_dir(cfg) / cfg["raw_files"][source], dtype=str, keep_default_na=False)
