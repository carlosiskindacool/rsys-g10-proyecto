"""Secuencias temporales (F1.1): reglas de ADR-005 y ADR-002 sobre un archivo sintético, y
consistencia de la construcción real con el archivo de counts (se salta si no está construida)."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from src.data.build import processed_dir
from src.data.config import load_config
from src.data.temporal import build_sequences, load_sequences, sequences_dir

# Orden de archivo intercalado entre usuarios, como el archivo real.
EVENTS = [
    (10, "a", "2015-01-01 10:00:05"),
    (20, "x", "2016-01-01 00:00:00"),
    (10, "b", "2015-01-01 10:00:01"),   # fuera de orden: va antes que el anterior de 10
    (10, "a", "2015-01-01 10:00:09"),   # re-escucha de a
    (20, "y", "2016-01-01 00:00:00"),   # empate con x: queda después por orden de archivo
    (30, "z", "1970-01-01 01:00:36"),   # timestamp inválido
    (30, "a", "2014-05-05 05:05:05"),
    (99, "a", "2015-01-01 00:00:00"),   # usuario fuera de users.parquet (submuestreo)
    (10, "c", "2015-01-01 10:00:07"),
    (20, "x", "2016-01-02 00:00:00"),   # re-escucha de x
]


@pytest.fixture
def synthetic(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["raw"] = str(tmp_path / "raw")
    cfg["paths"]["processed"] = str(tmp_path / "processed")
    (tmp_path / "raw").mkdir()
    pdir = processed_dir(cfg)
    pdir.mkdir()
    pd.DataFrame(EVENTS, columns=["user_id", "track_id", "timestamp"]).to_csv(
        tmp_path / "raw" / cfg["raw_files"]["events"], sep="\t", index=False, compression="bz2")
    pd.DataFrame({"user_id": [10, 20, 30], "user_idx": [0, 1, 2]}).to_parquet(pdir / "users.parquet")
    pd.DataFrame({"track_id": list("abcxyz"), "item_idx": range(6)}).to_parquet(pdir / "items.parquet")
    return cfg


def _rows(cfg):
    df = load_sequences(cfg)
    return [tuple(r) for r in df[["user_idx", "item_idx", "is_first_listen"]].itertuples(index=False)]


def test_orden_desempate_y_primera_escucha(synthetic):
    info = build_sequences(synthetic, chunksize=3, n_buckets=2, verbose=False)
    assert _rows(synthetic) == [
        (0, 1, True), (0, 0, True), (0, 2, True), (0, 0, False),   # b, a, c, a
        (1, 3, True), (1, 4, True), (1, 3, False),                 # x, y (empate), x
    ]
    assert info["excluded_users"] == {"2": 2}       # drop_user: el usuario completo
    assert info["events_read"] == 10 and info["events_sampled_out"] == 1
    assert info["events"] == 7 and info["first_listens"] == 5 and info["ties_within_user"] == 1


def test_ts_en_orden_cronologico(synthetic):
    build_sequences(synthetic, verbose=False)
    df = load_sequences(synthetic)
    assert (df.groupby("user_idx").ts.diff().dropna() >= 0).all()


def test_determinista_e_independiente_de_bloques_y_buckets(synthetic):
    a = build_sequences(synthetic, rebuild=True, chunksize=3, n_buckets=2, verbose=False)
    b = build_sequences(synthetic, rebuild=True, chunksize=100, n_buckets=1, verbose=False)
    c = build_sequences(synthetic, rebuild=True, chunksize=3, n_buckets=2, verbose=False)
    assert a["content_md5"] == b["content_md5"] == c["content_md5"]


def test_drop_events_conserva_al_usuario(synthetic):
    synthetic["sequences"]["invalid_timestamp_policy"] = "drop_events"
    info = build_sequences(synthetic, verbose=False)
    assert info["excluded_users"] == {"2": 1}
    assert (2, 0, True) in _rows(synthetic)


def test_reutiliza_la_construccion_si_la_huella_coincide(synthetic):
    a = build_sequences(synthetic, verbose=False)
    (sequences_dir(synthetic) / "part-000.parquet").unlink()
    assert build_sequences(synthetic, verbose=False) == a          # no reconstruye
    synthetic["sequences"]["min_valid_timestamp"] = "2015-01-01"
    assert build_sequences(synthetic, verbose=False)["fingerprint"] != a["fingerprint"]


def test_lectura_por_usuario(synthetic):
    build_sequences(synthetic, verbose=False)
    df = load_sequences(synthetic, users=[1])
    assert df.user_idx.unique().tolist() == [1] and len(df) == 3


# ---------------------------------------------------------------- datos reales
REAL = load_config()
REAL_INFO = sequences_dir(REAL) / "info.json"
real = pytest.mark.skipif(not REAL_INFO.exists(), reason="secuencias reales no construidas")


@pytest.fixture(scope="module")
def real_info():
    return json.loads(REAL_INFO.read_text())


@pytest.fixture(scope="module")
def interactions():
    return pd.read_parquet(processed_dir(REAL) / "interactions.parquet")


@real
def test_real_totales(real_info):
    assert real_info["events_read"] == 252_984_396
    assert real_info["events"] + real_info["events_excluded"] + real_info["events_sampled_out"] \
        == real_info["events_read"]


@real
def test_real_excluye_solo_al_usuario_de_1970(real_info):
    users = pd.read_parquet(processed_dir(REAL) / "users.parquet")
    idx = int(users.loc[users.user_id == 20744, "user_idx"].iloc[0])
    assert real_info["excluded_users"] == {str(idx): 4473}


@real
def test_real_una_primera_escucha_por_par(real_info, interactions):
    excluded = [int(k) for k in real_info["excluded_users"]]
    pairs = int((~interactions.user_idx.isin(excluded)).sum())
    assert real_info["first_listens"] == pairs


@real
def test_real_escuchas_por_par_coinciden_con_counts(real_info, interactions):
    seq_users = pd.read_parquet(sequences_dir(REAL) / "users.parquet").user_idx.to_numpy()
    sample = np.random.default_rng(0).choice(seq_users, size=300, replace=False)
    ev = load_sequences(REAL, users=sample)
    assert (ev.groupby("user_idx").ts.diff().dropna() >= 0).all()
    got = ev.groupby(["user_idx", "item_idx"]).size().rename("n").reset_index()
    exp = interactions[interactions.user_idx.isin(sample)]
    m = exp.merge(got, on=["user_idx", "item_idx"], how="outer")
    assert m.n.notna().all() and m.play_count.notna().all()
    assert (m.n == m.play_count).all()
    firsts = ev[ev.is_first_listen]
    assert not firsts.duplicated(["user_idx", "item_idx"]).any()
    assert len(firsts) == len(exp)


def test_sesiones_por_corte_de_inactividad():
    from src.report.sessions import session_stats
    ev = pd.DataFrame({"user_idx": [0, 0, 0, 0, 1, 1],
                       "ts": [0, 600, 4000, 4100, 0, 5000],          # 0: corte entre 600 y 4000; 1: corte
                       "is_first_listen": [True, False, True, True, True, False]})
    _, s = session_stats(ev, gap_s=1800)
    assert s.groupby("user_idx").size().tolist() == [2, 2]
    assert s.n.tolist() == [2, 2, 1, 1] and s["first"].tolist() == [1, 2, 1, 0]
