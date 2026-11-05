"""F6.3 — reporte del SQN final: diferencia pareada y criterio de estabilidad (sin entrenar)."""
import numpy as np
import pandas as pd
import pytest

from src.data.config import load_config
from src.report.sqn_eval import paired, stability


def test_paired_alinea_por_usuario_y_detecta_una_diferencia_constante():
    rng = np.random.default_rng(0)
    a = pd.DataFrame({"user_idx": np.arange(500), "ndcg": rng.random(500)})
    b = a.sample(frac=1.0, random_state=1).assign(ndcg=lambda x: x.ndcg + 0.02)   # otro orden de filas
    r = paired(a, b, "ndcg", n_boot=200)
    assert r["mean"] == pytest.approx(0.02) and r["excludes_zero"] and r["n"] == 500
    same = paired(a, a.assign(ndcg=a.ndcg + rng.normal(0, 0.1, 500) - 0.0), "ndcg", n_boot=200)
    assert same["lo"] < same["mean"] < same["hi"]


def _hist(qs, status="ok"):
    recs, t = [], 0
    for e, q in enumerate(qs):
        for _ in range(4):
            t += 25
            recs.append({"epoch": e, "t": t, "q_sa_mean": q, "q_sa_p99": q * 1.5, "q_next_p99": q * 1.4,
                         "q_sa_max": q * 2, "L_s": 5.0, "L_Q": 0.5, "double_q_gap": 1.0, "td_abs_mean": 0.6,
                         "reward_mean": 1.5})
    probes = [{"epoch": len(qs) - 1, "grad_Ls": 1.0, "grad_LQ": 0.9, "cos": 0.1}]
    return {"status": status, "epochs": [{"epoch": e} for e in range(len(qs))], "best": {"epoch": 0, "ndcg": 0.1},
            "monitor": {"records": recs, "probes": probes}}


def test_stability_aplica_cota_y_crecimiento_de_td_study():
    cfg = load_config()
    conf = {"train": {"reward": {"discover": 1.0, "relisten": 2.0}, "gamma": 0.5, "double_q": "swap"}}
    ok = stability(cfg, conf, _hist([2.0, 2.9, 3.0, 3.0]))           # cota 4; p99 4,5 = 1,13 × cota
    assert ok["ok"] and ok["stops"] and ok["q_mean_expected"] == pytest.approx(3.0)
    grows = stability(cfg, conf, _hist([1.0, 2.0, 3.0]))             # +50 % en la última época
    assert not grows["stops"] and not grows["ok"]
    big = stability(cfg, conf, _hist([5.0, 5.0]))                    # p99 7,5 > 1,5 × 4
    assert not big["stable"] and not big["ok"]
    assert not stability(cfg, conf, _hist([2.0, 2.0], status="diverged"))["ok"]
