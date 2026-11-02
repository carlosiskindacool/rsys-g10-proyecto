"""Split temporal (F1.5, ADR-006): tamaños por tramo, asignación de eventos y ausencia de fuga sobre los
datos reales (se salta si el split no está construido)."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data.config import load_config
from src.data.temporal import load_sequences
from src.data.temporal_split import (TEST, TRAIN, VAL, assign_segments, segment_sizes,
                                     temporal_split_dir)

CFG = load_config()


def test_tamanos_por_tramo():
    n_train, n_val, n_test = segment_sizes([5, 6, 10, 15, 100], CFG)
    assert n_val.tolist() == [1, 1, 1, 2, 10] and n_test.tolist() == [1, 1, 1, 2, 10]
    assert (n_train + n_val + n_test).tolist() == [5, 6, 10, 15, 100]


def test_reescuchas_quedan_en_su_tramo_y_se_excluyen_usuarios_cortos():
    ev = pd.DataFrame({
        "user_idx": [0] * 9 + [1] * 3,
        "item_idx": [1, 2, 1, 3, 4, 2, 5, 6, 6, 7, 8, 9],
        "ts": [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3],
        "is_first_listen": [1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1]}).astype({"is_first_listen": bool})
    out, bnd = assign_segments(ev, CFG)
    assert out.user_idx.unique().tolist() == [0]                      # el usuario 1 tiene 3 < 5
    assert out.seg.tolist() == [TRAIN] * 6 + [VAL] + [TEST] * 2       # 4 / 1 / 1 descubrimientos
    row = bnd.iloc[0]
    assert (row.n_train, row.n_val, row.n_test) == (4, 1, 1)
    assert (row.train_end, row.val_end, row.t_val, row.t_test) == (6, 7, 7, 8)


# ---------------------------------------------------------------- datos reales
META = temporal_split_dir(CFG) / "meta.json"
real = pytest.mark.skipif(not META.exists(), reason="split temporal no construido")


@pytest.fixture(scope="module")
def split():
    d = temporal_split_dir(CFG)
    return {n: pd.read_parquet(d / f"{n}.parquet") for n in ("train", "val", "test", "boundaries")}


@real
def test_real_cada_descubrimiento_en_un_solo_tramo(split):
    meta = json.loads(META.read_text())
    b = split["boundaries"]
    assert len(split["train"]) == b.n_train.sum()
    assert len(split["val"]) == b.n_val.sum() and len(split["test"]) == b.n_test.sum()
    assert meta["first_listens"] == len(split["train"]) + len(split["val"]) + len(split["test"])
    assert (b.n_val >= 1).all() and (b.n_test >= 1).all() and (b.n_first >= 5).all()


@real
def test_real_sin_fuga_temporal(split):
    b = split["boundaries"].set_index("user_idx")
    sample = np.random.default_rng(1).choice(b.index.to_numpy(), size=300, replace=False)
    ev = load_sequences(CFG, users=sample)
    ev["pos"] = ev.groupby("user_idx").cumcount()
    ev = ev.join(b[["train_end", "val_end", "t_val", "t_test"]], on="user_idx")
    tr = ev[ev.pos < ev.train_end]
    va = ev[(ev.pos >= ev.train_end) & (ev.pos < ev.val_end)]
    te = ev[ev.pos >= ev.val_end]
    # ningún evento de val/test es anterior a uno de train del mismo usuario
    last_train = tr.groupby("user_idx").ts.max()
    assert (va.groupby("user_idx").ts.min() >= last_train.reindex(va.user_idx.unique())).all()
    assert (te.groupby("user_idx").ts.min() >= va.groupby("user_idx").ts.max().reindex(te.user_idx.unique())).all()
    # train guarda exactamente las escuchas de su ventana
    got = tr.groupby(["user_idx", "item_idx"]).size().rename("n").reset_index()
    exp = split["train"][split["train"].user_idx.isin(sample)]
    m = exp.merge(got, on=["user_idx", "item_idx"], how="outer")
    assert (m.n == m.play_count).all()
    # val/test son descubrimientos de su ventana y nunca aparecen en train del mismo usuario
    for part, seg in (("val", va), ("test", te)):
        exp = split[part][split[part].user_idx.isin(sample)].sort_values(["user_idx", "ts", "item_idx"])
        got = seg[seg.is_first_listen].sort_values(["user_idx", "ts", "item_idx"])
        assert exp[["user_idx", "item_idx"]].values.tolist() == got[["user_idx", "item_idx"]].values.tolist()
        assert exp.merge(split["train"], on=["user_idx", "item_idx"]).empty


# ------------------------------------------------- F1.6: popularidad y perfiles
@pytest.fixture(scope="module")
def pop_prof():
    d = temporal_split_dir(CFG)
    return pd.read_parquet(d / "item_popularity.parquet"), pd.read_parquet(d / "user_profiles.parquet")


@real
def test_real_popularidad_sale_solo_de_train(split, pop_prof):
    pop = pop_prof[0].set_index("item_idx")
    s = split["train"].groupby("item_idx").play_count.sum()
    assert (pop.play_count.loc[s.index] == s).all()
    assert int(pop.play_count.sum()) == json.loads(META.read_text())["train_plays"]
    sin_train = pop.index.difference(s.index)                 # ítems sin escuchas en train
    assert (pop.loc[sin_train, "popularity"] == 0).all()
    assert (pop.loc[sin_train, "item_group"] == "unseen").all()


@real
def test_real_perfiles_salen_de_train(split, pop_prof):
    pop, prof = pop_prof[0].set_index("item_idx").popularity, pop_prof[1].set_index("user_idx")
    b = split["boundaries"].set_index("user_idx")
    assert prof.index.sort_values().equals(b.index.sort_values())
    assert (prof.n_items == b.n_train.loc[prof.index]).all()
    for u in np.random.default_rng(2).choice(prof.index.to_numpy(), size=50, replace=False):
        hist = split["train"].loc[split["train"].user_idx == u, "item_idx"]
        assert prof.loc[u, "median_pop"] == pytest.approx(pop.loc[hist].median())
    s = prof.user_group.value_counts()
    assert s.max() - s.min() <= 1
