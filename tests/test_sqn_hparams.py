"""F6.3 — búsqueda de SQN: grilla, regla de estabilidad y de decisión (sin entrenar)."""
import math

import pytest

from src.data.config import load_config
from src.models.sqn import SQN, RewardLoader
from src.report import sqn_hparams as H


def test_grilla_un_valor_a_la_vez():
    cfg = load_config()
    sp = H.specs(cfg)
    base, grid = H.base_params(cfg), cfg["sequential"]["sqn"]["search"]
    assert sp[0][0] == "base" and sp[0][2] == base
    assert len(sp) == 1 + sum(len(grid[k]) for k, _ in H.KEYS)
    for key, value, p in sp[1:]:
        assert p[key] == value
        assert {k: v for k, v in p.items() if k != key} == {k: v for k, v in base.items() if k != key}
    assert len({H.tag(p, 1000) for *_, p in sp}) == len(sp)          # carpetas distintas


def test_cota_de_q():
    assert H.q_bound({"discover": 1.0, "relisten": 5.0, "gamma": 0.5}) == 10.0
    assert H.q_bound({"discover": 1.0, "relisten": 5.0, "gamma": 0.9}) == pytest.approx(50.0)


def test_estabilidad():
    p = {"discover": 1.0, "relisten": 5.0, "gamma": 0.5}                # cota 10
    ok = {"q_sa_p99": 8.0, "q_next_p99": 12.0, "q_sa_max": 9.0, "q_next_max": 25.0, "L_s": 8.0, "L_Q": 1.0}
    assert H.is_stable("ok", ok, p, 1.5)                                # p99: 12 <= 15
    assert not H.is_stable("ok", ok, p, 1.5, stat="max")                # máx: 25 > 15
    assert not H.is_stable("ok", {**ok, "q_next_p99": 16.0}, p, 1.5)    # 16 > 1,5 * 10
    assert not H.is_stable("diverged", ok, p, 1.5)
    assert not H.is_stable("ok", {**ok, "L_Q": math.nan}, p, 1.5)


def rows(values):
    """values: [(factor, valor, ndcg, estable)] con la base primero."""
    return [{"factor": f, "params": {"relisten": 5, "gamma": 0.5, "target_every": 1000, f: v} if f != "base"
             else {"relisten": 5, "gamma": 0.5, "target_every": 1000}, "ndcg": n, "stable": s}
            for f, v, n, s in values]


def test_no_se_elige_por_ruido():
    """Una mejora de 2 % (ruido de F5.3) no cambia el valor de partida; una de 10 % sí."""
    r = rows([("base", None, 0.100, True), ("relisten", 2, 0.102, True), ("relisten", 10, 0.110, True),
              ("gamma", 0.9, 0.102, True), ("target_every", 200, 0.099, True)])
    c = H.decide(r, 0.05)
    assert c["relisten"][0] == 10                                       # +10 % -> mejora clara
    assert c["gamma"][0] == 0.5 and "sin diferencia clara" in c["gamma"][1]
    assert c["target_every"][0] == 1000


def test_los_inestables_no_se_eligen_aunque_ganen():
    r = rows([("base", None, 0.100, True), ("gamma", 0.9, 0.200, False)])
    assert H.decide(r, 0.05)["gamma"][0] == 0.5


def test_base_inestable_no_adopta_una_alternativa_mucho_peor():
    r = rows([("base", None, 0.100, False), ("gamma", 0.9, 0.080, True)])
    v, why = H.decide(r, 0.05)["gamma"]
    assert v == 0.5 and "REQUIERE DECISIÓN" in why


def test_si_la_base_es_inestable_se_pasa_a_la_mejor_estable():
    r = rows([("base", None, 0.100, False), ("relisten", 2, 0.101, True), ("relisten", 10, 0.099, True)])
    v, why = H.decide(r, 0.05)["relisten"]
    assert v == 2 and "inestable" in why


def test_diagnostico_de_q_sobre_transiciones():
    from src.data.temporal_split import load_temporal_split
    from src.models.sequential import SequenceStore
    *_, bnd = load_temporal_split()
    store = SequenceStore.load(users=bnd.user_idx.to_numpy()[:20])
    m = SQN(store.n_items, max_len=6, d=16, heads=2, layers=1, dropout=0.0).eval()
    p = {"discover": 1.0, "relisten": 5.0, "gamma": 0.5}
    loader = RewardLoader(store, 6, 32, seed=0, limit=64)
    d = H.q_diagnostics(m, loader, p, n_batches=2)
    assert set(d) == {"q_sa_mean", "q_sa_p99", "q_sa_max", "q_next_mean", "q_next_p99", "q_next_max", "L_s", "L_Q"}
    assert d["q_sa_p99"] <= d["q_sa_max"] and d["q_next_p99"] <= d["q_next_max"]
    assert all(math.isfinite(v) for v in d.values())
    assert d["L_s"] > 5                                                 # ~ln(56.512) con pesos casi aleatorios
