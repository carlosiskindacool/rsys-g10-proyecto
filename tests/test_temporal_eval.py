"""Protocolo de evaluación temporal (ADR-007), listas persistidas (F3.1) y análisis estratificado (F13.1)."""
import numpy as np
import pandas as pd
import pytest

from src.data.config import load_config
from src.data.temporal_split import temporal_split_dir
from src.eval.persist import load_run, load_topk, save_run, score_lists
from src.eval.runner import evaluate
from src.models import MostPopular, RandomRecommender
from src.report.stratified import stratify


def _subset(d, n=300):
    d.eval_user_idx = np.asarray(d.eval_user_idx)[:n]
    return d


def test_listas_guardadas_reproducen_las_metricas_de_h1(data, tmp_path):
    import copy
    d = _subset(copy.copy(data))
    m = MostPopular().fit(d)
    pu, recs = evaluate(m, d, k=10)
    save_run(tmp_path, d.eval_user_idx, recs, pu, {"model": "MostPopular", "k": 10})
    users, recs2 = load_topk(tmp_path)
    assert (users == d.eval_user_idx).all() and (recs2 == recs).all()
    again = score_lists(recs2, users, d)
    cols = ["ndcg", "recall", "arp", "aplt", "hist_med", "rec_med", "delta_median"]
    assert np.allclose(again[cols].to_numpy(), pu[cols].to_numpy(), equal_nan=True)
    conf, pu2 = load_run(tmp_path)
    assert conf["model"] == "MostPopular" and len(pu2) == len(pu)


def test_estratificacion_en_quintiles_balanceados():
    pu = pd.DataFrame({"user_idx": range(100), "ndcg": 0.0, "delta_median": 0.0})
    prof = pd.DataFrame({"user_idx": range(100), "n_items": np.arange(100) % 7,
                         "user_group": ["niche", "middle", "mainstream", "niche"] * 25})
    df = stratify(pu, prof)
    assert df.hist_q.value_counts().tolist() == [20] * 5
    assert df.groupby("hist_q").n_items.max().is_monotonic_increasing


# ---------------------------------------------------------------- datos reales
real = pytest.mark.skipif(not (temporal_split_dir(load_config()) / "meta.json").exists(),
                          reason="split temporal no construido")


@pytest.fixture(scope="module")
def temporal():
    from src.data.loader import load_temporal_dataset
    return {cut: load_temporal_dataset(cut) for cut in ("val", "test")}


@real
def test_cortes_usan_los_relevantes_y_el_historial_correctos(temporal):
    v, t = temporal["val"], temporal["test"]
    assert len(v.test) == len(v.val) and v.history_csr is v.train_csr
    assert t.history_csr.nnz == t.train_csr.nnz + len(t.val)          # train + val, sin solaparse
    assert (t.items.popularity == v.items.popularity).all()           # la popularidad es solo de train


@real
@pytest.mark.parametrize("cut", ["val", "test"])
def test_no_se_recomienda_nada_escuchado_antes_del_corte(temporal, cut):
    import copy
    d = _subset(copy.copy(temporal[cut]))
    h = d.history_csr
    for m in (MostPopular(), RandomRecommender(seed=42)):
        m.fit(d).set_history(h)
        _, recs = evaluate(m, d, k=10)
        for r, u in enumerate(d.eval_user_idx):
            assert not np.isin(recs[r], h.indices[h.indptr[u]:h.indptr[u + 1]]).any()
