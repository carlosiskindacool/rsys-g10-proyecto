import numpy as np

from src.eval.accuracy import ndcg_recall
from src.eval.niche import group_hits, hit_matrix, ips_weights, relevance_csr, weighted_ndcg


def _toy():
    # 3 usuarios, 8 ítems; relevantes por usuario
    rel_pairs = {0: [1, 5], 1: [2], 2: [0, 3, 7]}
    u = np.array([x for x, its in rel_pairs.items() for _ in its])
    i = np.array([y for its in rel_pairs.values() for y in its])
    rel = relevance_csr(u, i, 3, 8)
    users = np.array([0, 1, 2])
    recs = np.array([[5, 0, 1], [3, 4, 6], [7, 2, 0]])
    return rel_pairs, rel, users, recs


def test_weighted_ndcg_con_beta_cero_es_el_ndcg_del_protocolo():
    rel_pairs, rel, users, recs = _toy()
    nd, _ = ndcg_recall(recs, [np.array(rel_pairs[x]) for x in users], 3)
    w = ips_weights(np.array([10, 1, 5, 100, 3, 2, 7, 50]), beta=0.0)
    assert np.allclose(weighted_ndcg(recs, users, rel, w), nd)


def test_weighted_ndcg_premia_acertar_el_relevante_raro():
    rel = relevance_csr(np.array([0, 0]), np.array([0, 1]), 1, 3)      # relevantes: 0 (popular) y 1 (raro)
    w = ips_weights(np.array([100.0, 1.0, 10.0]), beta=1.0)
    raro = weighted_ndcg(np.array([[1, 2]]), np.array([0]), rel, w)[0]
    popular = weighted_ndcg(np.array([[0, 2]]), np.array([0]), rel, w)[0]
    # IDCG pone primero el raro (peso 1) y luego el popular (peso 0.01)
    idcg = 1.0 + 0.01 / np.log2(3)
    assert raro > popular
    assert np.isclose(raro, 1.0 / idcg) and np.isclose(popular, 0.01 / idcg)


def test_ips_weights_aplica_el_piso():
    assert np.allclose(ips_weights(np.array([0.0, 4.0]), beta=0.5, floor=1.0), [1.0, 0.5])


def test_group_hits_cuenta_aciertos_y_relevantes_por_grupo():
    _, rel, users, recs = _toy()
    grp = np.array(["head", "tail", "tail", "head", "tail", "head", "tail", "tail"])
    out = group_hits(recs, users, rel, grp, ["head", "tail"])
    hits = hit_matrix(recs, users, rel)
    # aciertos: u0 -> 5 (head), 1 (tail); u1 -> ninguno; u2 -> 7 (tail), 0 (head)
    assert hits.sum() == 4
    assert out["head"]["hits"] == 2 and out["tail"]["hits"] == 2
    # relevantes: head = {0, 3, 5} -> 3; tail = {1, 2, 7} -> 3
    assert out["head"]["relevant"] == 3 and out["tail"]["relevant"] == 3
    assert np.isclose(out["head"]["share_topk"] + out["tail"]["share_topk"], 1.0)
