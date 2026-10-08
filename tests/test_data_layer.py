import numpy as np
import pandas as pd
import pytest

from src.data import load_dataset
from src.data.build import processed_dir
from src.data.config import load_config
from src.data.countries import UNMAPPED, normalize_country
from src.data.split import assign_item_groups, make_split, popularity_from_train


def test_schema(data):
    assert {"user_id", "item_id", "user_idx", "item_idx", "n_streams"} <= set(data.train.columns)
    assert {"user_id", "item_id", "user_idx", "item_idx", "n_streams"} <= set(data.test.columns)
    assert {"user_id", "user_idx", "country"} <= set(data.users.columns)
    assert {"item_id", "item_idx", "interaction_count", "unique_user_count", "popularity", "log_popularity",
            "pop_rank", "pop_percentile", "item_group"} <= set(data.items.columns)
    assert {"n_items", "mean_pop", "median_pop", "mainstreaminess", "user_group"} <= set(data.user_profiles.columns)
    for df in (data.train, data.test):
        assert df.user_idx.dtype == np.int64 and df.item_idx.dtype == np.int64


def test_referential_integrity(data):
    for df in (data.train, data.test):
        assert df.user_idx.isin(data.users.user_idx).all()
        assert df.item_idx.isin(data.items.item_idx).all()
        # idx e id originales consistentes
        assert (df.user_id.values == data.users.set_index("user_idx").user_id.loc[df.user_idx].values).all()
        assert (df.item_id.values == data.items.set_index("item_idx").item_id.loc[df.item_idx].values).all()
    assert data.user_profiles.user_idx.isin(data.users.user_idx).all()
    assert len(data.item_country) == len(data.items)
    assert set(data.users.country) <= {"FR", "DE", "BR"}


def test_no_train_test_overlap(data):
    a = set(zip(data.train.user_idx, data.train.item_idx))
    b = set(zip(data.test.user_idx, data.test.item_idx))
    assert not (a & b)
    assert not data.train.duplicated(["user_idx", "item_idx"]).any()


def test_each_eval_user_has_train_and_test(data):
    tr = set(data.train.user_idx)
    te = set(data.test.user_idx)
    ev = set(data.eval_user_idx.tolist())
    assert ev == tr == te
    assert set(data.user_profiles.user_idx) == ev


def test_split_deterministic():
    cfg = load_config()
    inter = pd.read_parquet(processed_dir(cfg) / "interactions.parquet")
    a, _ = make_split(inter, cfg, 42)
    b, _ = make_split(inter, cfg, 42)
    c, _ = make_split(inter, cfg, 7)
    assert a.equals(b)
    assert not a.split.equals(c.split)
    # el parquet guardado coincide con recomputar
    d = load_dataset(42)
    assert len(d.train) == (a.split == "train").sum() and len(d.test) == (a.split == "test").sum()


def test_split_ratio_close_to_config(data):
    r = len(data.train) / (len(data.train) + len(data.test))
    assert abs(r - data.cfg["split"]["train_ratio"]) < 0.02


def test_popularity_only_from_train(data):
    it = data.items.set_index("item_idx")
    cnt = data.train.groupby("item_idx").n_streams.sum()
    uu = data.train.groupby("item_idx").user_idx.nunique()
    assert (it.interaction_count.loc[cnt.index] == cnt).all()
    assert (it.unique_user_count.loc[uu.index] == uu).all()
    unseen = it.index.difference(cnt.index)
    assert (it.loc[unseen, "popularity"] == 0).all()
    assert (it.loc[unseen, "item_group"] == "unseen").all()
    assert (it.loc[cnt.index, "item_group"] != "unseen").all()
    assert int(it.interaction_count.sum()) == int(data.train.n_streams.sum())
    # ítems que solo aparecen en test deben tener popularidad 0
    only_test = set(data.test.item_idx) - set(data.train.item_idx)
    assert only_test and (it.loc[list(only_test), "popularity"] == 0).all()


def test_popularity_recompute_matches(data):
    pop = popularity_from_train(data.train, data.items[["item_id", "item_idx"]], data.cfg)
    cols = ["interaction_count", "unique_user_count", "pop_rank", "item_group"]
    assert (pop[cols].values == data.items[cols].values).all()


def test_ranking_and_percentile(data):
    it = data.items
    assert sorted(it.pop_rank) == list(range(1, len(it) + 1))
    top = it.loc[it.pop_rank == 1].iloc[0]
    assert top.popularity == it.popularity.max()
    assert it.pop_percentile.between(0, 1).all()
    assert (it.loc[it.item_group == "unseen", "pop_percentile"] == 0).all()


def test_item_groups_tie_consistent_and_configurable(data):
    it = data.items
    # misma popularidad => mismo grupo
    assert (it.groupby("popularity").item_group.nunique() == 1).all()
    p = it.popularity.values
    for method in ("cumulative_mass", "quantile"):
        cfg = load_config()
        cfg["item_groups"]["method"] = method
        g = assign_item_groups(p, cfg)
        assert set(g) == {"head", "middle", "tail", "unseen"}
    # head tiene popularidad >= middle >= tail
    m = it[it.item_group != "unseen"].groupby("item_group").popularity.agg(["min", "max"])
    assert m.loc["head", "min"] >= m.loc["middle", "max"] >= m.loc["middle", "min"] >= m.loc["tail", "max"]


def test_user_profiles_from_train(data):
    p = data.user_profiles.set_index("user_idx")
    pop = data.items.set_index("item_idx").popularity
    u = int(data.user_profiles.user_idx.iloc[0])
    hist = data.train[data.train.user_idx == u].item_idx
    assert p.loc[u, "n_items"] == len(hist)
    assert p.loc[u, "median_pop"] == pytest.approx(pop.loc[hist].median())
    assert p.loc[u, "mean_pop"] == pytest.approx(pop.loc[hist].mean())
    sizes = p.user_group.value_counts()
    assert sizes.max() - sizes.min() <= 1
    m = p.groupby("user_group").mainstreaminess.agg(["min", "max"])
    assert m.loc["niche", "max"] <= m.loc["middle", "min"] <= m.loc["middle", "max"] <= m.loc["mainstream", "min"]


def test_mappings_invertible(data):
    assert len(data.user_to_idx) == len(data.users) and len(data.item_to_idx) == len(data.items)
    assert all(data.idx_to_user[v] == k for k, v in data.user_to_idx.items())
    assert all(data.idx_to_item[v] == k for k, v in data.item_to_idx.items())
    assert sorted(data.item_to_idx.values()) == list(range(len(data.items)))
    assert sorted(data.user_to_idx.values()) == list(range(len(data.users)))


def test_mappings_stable_across_seeds(data):
    d2 = load_dataset(seed=7)
    assert d2.user_to_idx == data.user_to_idx and d2.item_to_idx == data.item_to_idx


def test_csr(data):
    import scipy.sparse as sp
    m = data.train_csr
    assert sp.isspmatrix_csr(m)
    assert m.shape == (len(data.users), len(data.items))
    assert m.nnz == len(data.train)
    assert set(np.unique(m.data)) == {1.0}
    rows = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    assert set(zip(rows, m.indices)) == set(zip(data.train.user_idx, data.train.item_idx))


def test_country_normalization_rules(data):
    cfg = data.cfg["countries"]
    s, bad = normalize_country(pd.Series(["0", "", "BR", "Brazil", "United States of America", "ca", "De", "UK", "Turkey", "West Germany", "ge"]), cfg)
    assert list(s) == ["UNKNOWN", "UNKNOWN", "BR", "BR", "US", "CA", "DE", "GB", "TR", UNMAPPED, UNMAPPED]
    assert set(bad.raw_value) == {"West Germany", "ge"}


@pytest.mark.parametrize("source", ["origin", "active", "musicbrainz"])
def test_get_artist_country(data, source):
    s = data.get_artist_country(source)
    assert len(s) == len(data.items) and list(s.index) == list(range(len(data.items)))
    assert "0" not in set(s) and "" not in set(s)          # 0/vacío -> UNKNOWN
    assert (s == "UNKNOWN").any() and (s == "FR").any()
    with pytest.raises(ValueError):
        data.get_artist_country("otro")


def test_unknown_never_foreign(data):
    # un ítem UNKNOWN no puede contarse como extranjero: ni local ni foráneo
    s = data.get_artist_country("origin")
    known = ~s.isin(["UNKNOWN", UNMAPPED])
    assert not ((s == "UNKNOWN") & known).any()
    assert known.mean() < 1


def test_original_ids_preserved(data):
    import src.data.raw as raw
    r = raw.read_interactions(data.cfg)
    assert set(map(int, r.item_id.unique())) >= set(data.items.item_id)
    assert set(data.users.user_id) <= set(map(int, r.user_id.unique()))
