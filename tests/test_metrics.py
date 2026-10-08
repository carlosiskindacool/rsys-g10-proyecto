"""Validación de las métricas contra ejemplos pequeños calculados a mano."""
import numpy as np
import pytest
import scipy.sparse as sp

from src.eval.accuracy import discounts, ndcg_recall
from src.eval.bias import arp, delta_median, history_median, summarize
from src.models.item_knn import item_similarity


def test_discounts_son_los_del_libro():
    assert discounts(3) == pytest.approx([1.0, 1 / np.log2(3), 0.5])


def test_ndcg_un_solo_relevante_en_posicion_2():
    # recs = [7, 8, 9]; relevante = {8}  -> DCG = 1/log2(3) = 0.63093, IDCG = 1
    nd, rc = ndcg_recall(np.array([[7, 8, 9]]), [np.array([8])], k=3)
    assert nd[0] == pytest.approx(1 / np.log2(3))
    assert rc[0] == pytest.approx(1.0)


def test_ndcg_dos_relevantes_en_posiciones_1_y_3():
    # hit = [1,0,1] -> DCG = 1 + 0.5 = 1.5 ; IDCG (2 relevantes) = 1 + 1/log2(3)
    nd, rc = ndcg_recall(np.array([[7, 8, 9]]), [np.array([7, 9])], k=3)
    assert nd[0] == pytest.approx(1.5 / (1 + 1 / np.log2(3)))
    assert rc[0] == pytest.approx(1.0)


def test_ndcg_perfecto_y_nulo():
    nd, _ = ndcg_recall(np.array([[1, 2, 3]]), [np.array([1, 2, 3])], k=3)
    assert nd[0] == pytest.approx(1.0)
    nd, rc = ndcg_recall(np.array([[1, 2, 3]]), [np.array([9])], k=3)
    assert nd[0] == 0.0 and rc[0] == 0.0


def test_recall_parcial():
    # 1 acierto de 4 relevantes
    _, rc = ndcg_recall(np.array([[1, 2, 3]]), [np.array([3, 40, 41, 42])], k=3)
    assert rc[0] == pytest.approx(0.25)


def test_idcg_se_trunca_en_k():
    # 5 relevantes pero k=3: el IDCG ideal solo puede llenar 3 posiciones -> nDCG = 1
    nd, rc = ndcg_recall(np.array([[1, 2, 3]]), [np.arange(1, 6)], k=3)
    assert nd[0] == pytest.approx(1.0)
    assert rc[0] == pytest.approx(3 / 5)


def test_delta_median_a_mano():
    pop = np.array([0, 10, 20, 30, 40, 50], dtype=float)
    hist = [np.array([1, 2, 3])]            # popularidades 10,20,30 -> mediana 20
    recs = np.array([[4, 5]])               # popularidades 40,50    -> mediana 45
    hm = history_median(hist, pop)
    rm = np.median(pop[recs], axis=1)
    assert hm[0] == 20 and rm[0] == 45
    assert delta_median(hm, rm)[0] == pytest.approx(125.0)   # (45-20)/20*100


def test_delta_median_signos():
    pop = np.array([100.0, 100.0, 10.0])
    hm, rm = np.array([100.0]), np.array([100.0])
    assert delta_median(hm, rm)[0] == pytest.approx(0.0)      # igual perfil
    assert delta_median(np.array([100.0]), np.array([10.0]))[0] == pytest.approx(-90.0)


def test_delta_median_indefinido_no_se_oculta():
    d = delta_median(np.array([0.0, 20.0]), np.array([5.0, 30.0]))
    assert np.isnan(d[0])                                     # history_median = 0
    assert d[1] == pytest.approx(50.0)
    s = summarize(d)
    assert s["n"] == 1 and s["n_undefined"] == 1


def test_arp_es_el_promedio():
    pop = np.array([0.0, 10.0, 20.0, 60.0])
    assert arp(np.array([[1, 2, 3]]), pop)[0] == pytest.approx(30.0)


def test_item_similarity_coseno_a_mano():
    # u0:{i0,i1}  u1:{i0,i2}  u2:{i1,i2}  -> |U_i|=2 para los tres, co-ocurrencia 1
    X = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float32))
    W = np.asarray(item_similarity(X, topk=2, shrink=0.0, block=2).todense())
    assert W[0, 0] == 0.0                                     # sim(i,i) = 0
    assert W[0, 1] == pytest.approx(1 / np.sqrt(2 * 2))        # = 0.5
    assert np.allclose(W, W.T)                                 # simétrica sin truncar


def test_item_similarity_shrinkage_penaliza_poca_evidencia():
    X = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float32))
    W0 = np.asarray(item_similarity(X, topk=2, shrink=0.0, block=3).todense())
    W9 = np.asarray(item_similarity(X, topk=2, shrink=8.0, block=3).todense())
    assert W9[0, 1] < W0[0, 1]
    assert W9[0, 1] == pytest.approx(1 / (2 + 8))


def test_item_similarity_trunca_a_topk():
    rng = np.random.default_rng(0)
    X = sp.csr_matrix((rng.random((40, 12)) < 0.4).astype(np.float32))
    W = item_similarity(X, topk=3, shrink=1.0, block=5).tocsc()
    assert np.diff(W.indptr).max() <= 3                        # ≤3 vecinos por candidato
