"""F7.2 (#45): resúmenes de estabilidad a partir de corridas existentes, sin entrenar."""
import json

import numpy as np
import pytest

from src.report import stability_summary as st


def fake_history(epochs=2, steps=100, every=25, probe_every=50):
    records, probes, log = [], [], []
    for e in range(epochs):
        for s in range(every, steps + 1, every):
            t = e * steps + s
            records.append({"epoch": e, "step": s, "t": t, **{c: float(e + 1) for c in st.RECORD_COLS}})
            if s % probe_every == 0:
                probes.append({"epoch": e, "step": s, "t": t, "grad_Ls": 2.0, "grad_LQ": 1.0 + e,
                               "cos": -0.5 if s == probe_every else 0.5})
        log.append({"epoch": e, "step": steps, "loss": 10.0 - e})
    return {"status": "ok", "log": log, "best": {"epoch": 1, "ndcg": .2, "recall": .1},
            "epochs": [{"epoch": e, "ndcg": .1 * (e + 1), "recall": .05} for e in range(epochs)],
            "monitor": {"every": every, "probe_every": probe_every, "records": records, "probes": probes}}


def test_epoch_summary_uses_per_network_updates_and_separates_validation():
    s = st.epoch_summary(fake_history(), networks=2)
    assert list(s.index) == [1, 2]
    assert s.updates_per_network.tolist() == [50, 100]          # 100 pasos/época repartidos entre 2 redes
    assert s.L_Q.tolist() == [1.0, 2.0] and s.ndcg.tolist() == [.1, .2]
    assert s.ratio.tolist() == [.5, 1.0]                         # mediana de ‖∇L_Q‖/‖∇L_s‖ por época
    assert s.cos_negative_fraction.tolist() == [.5, .5]


def test_q_references_are_mean_and_max_reward_over_one_minus_gamma():
    q_ref, bound = st.q_references({"discover": 1., "relisten": 2.}, .5, 1.52)
    assert q_ref == pytest.approx(3.04) and bound == 4
    with pytest.raises(ValueError):
        st.q_references({"discover": 1., "relisten": 2.}, 1., 1.5)


TABLE = """intro
| Corrida | nDCG@10 | solapamiento con SASRec | mismo top-1 | %ΔMedian (mediana) | ARP@10 | ítems distintos | Gini exposición |
|---|---|---|---|---|---|---|---|
| SASRec | 0.1550 | 100.0% | 100.0% | +11.7 % | 16,326 | 16,751 | 0.850 |
| SASRec s43 | 0.1536 | 41.5% | 53.5% | +14.3 % | 16,340 | 16,437 | 0.856 |
| A | 0.1237 | 29.1% | 43.4% | +69.4 % | 22,355 | 11,796 | 0.912 |
| A′ | 0.1324 | 31.6% | 47.2% | +63.1 % | 22,102 | 12,161 | 0.908 |
| D | 0.1554 | 48.3% | 59.4% | +19.3 % | 17,026 | 15,871 | 0.863 |
| D′ | 0.1570 | 48.4% | 58.5% | +16.8 % | 16,950 | 16,024 | 0.861 |

after
"""


def test_attribution_table_is_parsed_and_contrasted_with_seed_noise():
    t = st.parse_attribution_table(TABLE)
    assert t.loc["SASRec", "ARP@10"] == 16326 and t.loc["A′", "median_delta"] == 63.1
    attr, noise_row = st.reward_vs_noise(t)
    assert noise_row == "SASRec s43" and list(attr.index) == ["A", "D"]
    a, d = attr.loc["A"], attr.loc["D"]
    assert a.ndcg_vs_placebo == pytest.approx(-.0087) and a.ndcg_beyond_noise == "sí"
    assert a.median_delta_vs_placebo_pp == pytest.approx(6.3) and a.median_delta_beyond_noise == "sí"
    # |−0.0016| vs |−0.0014| y |+2.5| vs |+2.6| caen dentro del redondeo de la tabla
    assert d.ndcg_beyond_noise == "empate" and d.median_delta_beyond_noise == "empate"


def test_missing_table_is_an_error():
    with pytest.raises(ValueError):
        st.parse_attribution_table("no table here")


def test_report_end_to_end_without_figures(tmp_path):
    for name, hist, conf in [
        ("SQN", fake_history(), {"loss": "sqn", "double_q": "swap", "reward": {"discover": 1., "relisten": 2.},
                                 "gamma": .5, "n_train_users": 10, "seed": 42}),
        ("SASRec", {**fake_history(), "monitor": None}, {"loss": "ce", "n_train_users": 10, "seed": 42})]:
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "history.json").write_text(json.dumps(hist))
        (d / "config.json").write_text(json.dumps({"train": conf, "users": 5, "split_fingerprint": "x"}))
    out = tmp_path / "rep.md"
    st.main(["--runs", str(tmp_path / "runs"), "--out", str(out), "--no-figs"])
    text = out.read_text()
    assert "## 1. Estabilidad de SQN-B" in text and "## 2. Rendimiento" in text
    assert "no certifica que Q converja" in text and "no mide mejora de política" in text
    assert (tmp_path / "rep_epochs.csv").exists()
    assert np.isfinite(json.loads((tmp_path / "runs/SQN/history.json").read_text())["best"]["ndcg"])
