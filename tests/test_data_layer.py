import numpy as np
import pandas as pd
import pytest

from src.data.config import load_config
from src.data.split import (TEST, TRAIN, assign_item_groups, build_user_profiles,
                            effective_min_interactions, make_split, popularity_from_train)


def _toy(n_users=40, n_items=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        k = rng.integers(5, n_items)
        for i in rng.choice(n_items, k, replace=False):
            rows.append((u, int(i), int(rng.integers(1, 20))))
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "play_count"])


# ---------------------------------------------------------------- lógica (sintético)
def test_split_es_determinista_y_depende_de_la_seed():
    cfg, inter = load_config(), _toy()
    a, _ = make_split(inter, cfg, 42)
    b, _ = make_split(inter, cfg, 42)
    c, _ = make_split(inter, cfg, 7)
    assert a.equals(b)
    assert not a.split.equals(c.split)


def test_cada_usuario_elegible_tiene_train_y_test():
    cfg, inter = load_config(), _toy()
    lab, elig = make_split(inter, cfg, 42)
    for u in elig:
        s = lab[lab.user_idx == u].split
        assert (s == TRAIN).sum() >= 1 and (s == TEST).sum() >= 1


def test_umbral_min_interactions_se_respeta():
    cfg = load_config()
    cfg["split"]["min_interactions"] = 8
    inter = _toy()
    lab, elig = make_split(inter, cfg, 42)
    n = inter.groupby("user_idx").size()
    assert set(elig) == set(n.index[n >= 8])
    assert effective_min_interactions(cfg) == 8



def test_popularidad_se_calcula_solo_con_train():
    cfg, inter = load_config(), _toy()
    lab, _ = make_split(inter, cfg, 42)
    train = lab[lab.split == TRAIN]
    items = pd.DataFrame({"item_idx": np.arange(12)})
    pop = popularity_from_train(train, items, cfg)
    esperado = train.groupby("item_idx").play_count.sum()
    assert (pop.set_index("item_idx").play_count.loc[esperado.index] == esperado).all()
    # un ítem que solo aparece en test tiene popularidad 0
    solo_test = set(lab[lab.split == TEST].item_idx) - set(train.item_idx)
    for i in solo_test:
        assert pop.loc[pop.item_idx == i, "popularity"].iloc[0] == 0


def test_unique_user_count_es_el_numero_de_interacciones():
    # (user, item) es clave primaria: usuarios únicos == nº de filas del ítem
    cfg, inter = load_config(), _toy()
    lab, _ = make_split(inter, cfg, 42)
    train = lab[lab.split == TRAIN]
    pop = popularity_from_train(train, pd.DataFrame({"item_idx": np.arange(12)}), cfg)
    n = train.groupby("item_idx").user_idx.nunique()
    assert (pop.set_index("item_idx").unique_user_count.loc[n.index] == n).all()



def test_grupos_de_item_respetan_empates_y_orden():
    cfg = load_config()
    p = np.array([0, 1, 1, 5, 5, 50, 100, 300])
    g = assign_item_groups(p, cfg)
    assert g[0] == "unseen"
    assert g[1] == g[2] and g[3] == g[4]            # misma popularidad -> mismo grupo
    orden = {"tail": 0, "middle": 1, "head": 2}
    vals = [orden[x] for x in g[1:]]
    assert vals == sorted(vals)                      # monótono con la popularidad


def test_terciles_de_usuario_estan_balanceados_y_ordenados():
    cfg, inter = load_config(), _toy(n_users=60)
    lab, elig = make_split(inter, cfg, 42)
    train = lab[lab.split == TRAIN]
    items = pd.DataFrame({"item_idx": np.arange(12)})
    pop = popularity_from_train(train, items, cfg)
    users = pd.DataFrame({"user_idx": np.arange(60), "user_id": np.arange(100, 160)})
    prof = build_user_profiles(train, pop, users, elig, cfg)
    s = prof.user_group.value_counts()
    assert s.max() - s.min() <= 1
    m = prof.groupby("user_group").mainstreaminess.agg(["min", "max"])
    assert m.loc["niche", "max"] <= m.loc["middle", "min"]
    assert m.loc["middle", "max"] <= m.loc["mainstream", "min"]


# ---------------------------------------------------------------- integridad (datos reales)
def test_esquema(data):
    assert {"user_idx", "item_idx", "play_count"} <= set(data.train.columns)
    assert {"user_idx", "item_idx", "play_count"} <= set(data.test.columns)
    assert {"user_id", "user_idx"} <= set(data.users.columns)
    assert {"track_id", "item_idx", "play_count", "unique_user_count", "popularity",
            "log_popularity", "pop_rank", "pop_percentile", "item_group"} <= set(data.items.columns)
    assert {"n_items", "mean_pop", "median_pop", "mainstreaminess", "user_group"} <= set(
        data.user_profiles.columns)


def test_integridad_referencial(data):
    for df in (data.train, data.test):
        assert df.user_idx.isin(data.users.user_idx).all()
        assert df.item_idx.isin(data.items.item_idx).all()
    assert data.user_profiles.user_idx.isin(data.users.user_idx).all()


def _claves(df, n_items):
    """Codifica (user_idx, item_idx) en un int64 para comparar 50M pares sin sets de Python."""
    return df.user_idx.to_numpy() * n_items + df.item_idx.to_numpy()


def test_sin_solape_train_test(data):
    n = len(data.items)
    a, b = _claves(data.train, n), _claves(data.test, n)
    assert len(np.intersect1d(a, b, assume_unique=True)) == 0
    assert len(np.unique(a)) == len(a)      # sin pares repetidos dentro de train


def test_usuarios_evaluables_coinciden(data):
    tr, te = set(data.train.user_idx), set(data.test.user_idx)
    ev = set(data.eval_user_idx.tolist())
    assert ev == tr == te == set(data.user_profiles.user_idx)


def test_ratio_del_split(data):
    r = len(data.train) / (len(data.train) + len(data.test))
    assert abs(r - data.cfg["split"]["train_ratio"]) < 0.01


def test_popularidad_del_dataset_real_viene_de_train(data):
    it = data.items.set_index("item_idx")
    s = data.train.groupby("item_idx").play_count.sum()
    assert (it.play_count.loc[s.index] == s).all()
    assert int(it.play_count.sum()) == int(data.train.play_count.sum())
    solo_test = set(data.test.item_idx) - set(data.train.item_idx)
    assert all(it.loc[i, "popularity"] == 0 for i in solo_test)


def test_ranking_y_percentil(data):
    it = data.items
    assert sorted(it.pop_rank) == list(range(1, len(it) + 1))
    assert it.loc[it.pop_rank == 1, "popularity"].iloc[0] == it.popularity.max()
    assert it.pop_percentile.between(0, 1).all()
    assert (it.groupby("popularity").item_group.nunique() == 1).all()


def test_perfiles_vienen_de_train(data):
    p = data.user_profiles.set_index("user_idx")
    pop = data.items.set_index("item_idx").popularity
    u = int(data.user_profiles.user_idx.iloc[0])
    hist = data.train[data.train.user_idx == u].item_idx
    assert p.loc[u, "n_items"] == len(hist)
    assert p.loc[u, "median_pop"] == pytest.approx(pop.loc[hist].median())



def test_csr(data):
    import scipy.sparse as sp
    m = data.train_csr
    assert sp.isspmatrix_csr(m) and m.shape == (len(data.users), len(data.items))
    assert m.nnz == len(data.train)
    assert set(np.unique(m.data)) == {1.0}          # binaria
