import numpy as np
import pytest

from src.models import ItemKNN, MostPopular, RandomRecommender


@pytest.fixture(scope="module")
def users(data):
    return data.eval_user_idx[:200]


@pytest.mark.parametrize("make", [lambda d: RandomRecommender(seed=42), lambda d: MostPopular()])
def test_no_recomienda_items_vistos(data, users, make):
    m = make(data).fit(data)
    recs = m.recommend_batch(users, k=10)
    assert recs.shape == (len(users), 10)
    for row, u in zip(recs, users):
        assert len(set(row.tolist())) == 10                 # sin repetidos
        assert not set(row.tolist()) & set(m._seen(u).tolist())


def test_random_es_reproducible(data, users):
    a = RandomRecommender(seed=42).fit(data).recommend_batch(users, k=10)
    b = RandomRecommender(seed=42).fit(data).recommend_batch(users, k=10)
    c = RandomRecommender(seed=7).fit(data).recommend_batch(users, k=10)
    assert (a == b).all() and not (a == c).all()


def test_mostpopular_devuelve_el_ranking_global(data, users):
    m = MostPopular().fit(data)
    pop = data.items.set_index("item_idx").popularity
    recs = m.recommend_batch(users, k=10)
    for row in recs:
        v = pop.loc[row].to_numpy()
        assert (np.diff(v) <= 0).all()                      # orden decreciente
    sin_filtro = m.recommend_batch(users[:1], k=5, exclude_seen=False)[0]
    assert list(sin_filtro) == list(data.items.sort_values("pop_rank").item_idx[:5])


def test_recommend_coincide_con_recommend_batch(data, users):
    m = MostPopular().fit(data)
    assert (m.recommend(int(users[0]), k=10) == m.recommend_batch(users[:1], k=10)[0]).all()


def test_mostpopular_es_mas_popular_que_random(data, users):
    """Sanity check del pipeline de sesgo, sin forzar el resultado."""
    pop = data.items.sort_values("item_idx").popularity.to_numpy()
    r = pop[RandomRecommender(seed=42).fit(data).recommend_batch(users, k=10)].mean()
    p = pop[MostPopular().fit(data).recommend_batch(users, k=10)].mean()
    assert p > r


def _dataset_sintetico(n_users=300, n_items=60, seed=0):
    """Dataset mínimo con lo que ItemKNN necesita; construir la matriz real toma minutos."""
    import pandas as pd
    import scipy.sparse as sp

    from src.data.loader import Dataset
    rng = np.random.default_rng(seed)
    X = sp.csr_matrix((rng.random((n_users, n_items)) < 0.25).astype(np.float32))
    return Dataset(items=pd.DataFrame({"item_idx": np.arange(n_items)}), train_csr=X)


def test_itemknn_usa_cache_y_no_recomienda_vistos(tmp_path):
    d = _dataset_sintetico()
    u = np.arange(50)
    m = ItemKNN(topk=20, shrink=100.0, block=16, cache=tmp_path / "w.npz").fit(d)
    assert (tmp_path / "w.npz").exists()
    recs = m.recommend_batch(u, k=10)
    for row, uu in zip(recs, u):
        assert not set(row.tolist()) & set(m._seen(uu).tolist())
    # la segunda instancia debe leer la caché y dar exactamente lo mismo
    m2 = ItemKNN(topk=20, shrink=100.0, cache=tmp_path / "w.npz").fit(d)
    assert (m2.recommend_batch(u, k=10) == recs).all()


def test_itemknn_puntua_mas_alto_lo_similar():
    """Dos bloques de ítems que nadie mezcla: a un usuario del bloque A no le llega el bloque B."""
    import pandas as pd
    import scipy.sparse as sp

    from src.data.loader import Dataset
    A = np.zeros((20, 10))
    A[:10, :5] = 1          # 10 usuarios escuchan solo los ítems 0-4
    A[10:, 5:] = 1          # 10 usuarios escuchan solo los ítems 5-9
    A[0, 4] = 0             # al usuario 0 le falta el ítem 4 de su propio bloque
    X = sp.csr_matrix(A.astype(np.float32))
    d = Dataset(items=pd.DataFrame({"item_idx": np.arange(10)}), train_csr=X)
    m = ItemKNN(topk=5, shrink=0.0, block=4).fit(d)
    # debe recibir el 4 (co-escuchado con su historial), no un ítem del bloque ajeno
    assert m.recommend(0, k=1)[0] == 4
    scores = np.asarray((X[[0]] @ m.W).todense())[0]
    assert scores[4] > 0 and scores[5:].max() == 0


def test_random_no_depende_del_tamano_del_lote(data, users):
    """Regresión: el RNG se siembra por usuario, no por lote."""
    m = RandomRecommender(seed=42).fit(data)
    u = users[:100]
    entero = m.recommend_batch(u, k=10)
    por_partes = np.vstack([m.recommend_batch(u[i:i + 7], k=10) for i in range(0, len(u), 7)])
    assert (entero == por_partes).all()


def test_random_da_listas_distintas_a_usuarios_distintos(data, users):
    recs = RandomRecommender(seed=42).fit(data).recommend_batch(users[:50], k=10)
    assert len({tuple(r) for r in recs}) == 50
