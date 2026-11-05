"""Variantes del objetivo TD: Double Q con dos redes alternadas (Xin et al. 2020, Alg. 1) y max top-k."""
import copy
import json

import numpy as np
import pytest
import torch

from src.models.sequential import PAD
from src.models.sqn import SQN, DoubleSQN, SQNStep, SwapStep, StabilityMonitor, sqn_step_terms, td_terms
from src.models.sqn.monitor import grad_norms, loss_probe
from src.report.sqn_td_variants import epoch_q, last_growth, suffix

N, D, W = 12, 16, 6


def small(seed=0, dropout=0.0, cls=SQN):
    torch.manual_seed(seed)
    return cls(N, max_len=W, d=D, heads=2, layers=1, dropout=dropout)


def toy_batch(b=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(0, N, (b, W), generator=g)
    seq[:, :2] = PAD
    return {"seq": seq, "target": torch.randint(0, N, (b,), generator=g),
            "exclude": torch.zeros(b, N, dtype=torch.bool), "next_seq": torch.randint(0, N, (b, W), generator=g),
            "next_exclude": torch.zeros(b, N, dtype=torch.bool),
            "done": torch.tensor([False] * (b - 1) + [True]), "reward": torch.rand(b, generator=g)}


# --- top-k ----------------------------------------------------------------------------------------
def test_td_terms_con_candidatos_elige_a_estrella_solo_entre_ellos():
    q = torch.zeros(2, 5)
    online = torch.tensor([[9.0, 1.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0, 7.0]])
    target = torch.arange(10.0).reshape(2, 5)
    cand = torch.tensor([[1, 2], [0, 3]])                    # el máximo global (0 y 4) queda fuera
    args = (q, torch.tensor([0, 0]), torch.tensor([1.0, 1.0]), online, target, torch.tensor([False, False]), 0.5)
    _, y, q_next, online_max = td_terms(*args, candidates=cand)
    assert q_next.tolist() == [2.0, 8.0] and online_max.tolist() == [3.0, 2.0]   # a* = 2 y 3
    assert y.tolist() == [2.0, 5.0]
    _, _, q_next_all, _ = td_terms(*args)
    assert q_next_all.tolist() == [0.0, 9.0]                 # sin candidatos: a* = 0 y 4


def test_sqn_step_terms_topk_usa_el_top_k_supervisado_en_s_siguiente():
    m, tg, b = small(0), small(1), toy_batch()
    b["next_exclude"][0, :3] = True
    _, _, aux = sqn_step_terms(m, tg, b, 0.5, topk=3)
    with torch.no_grad():
        m.eval()
        scores, q_on = m.heads(b["next_seq"], b["next_exclude"])
        q_tg = tg.q_values(b["next_seq"])
    cand = scores.topk(3, dim=1).indices
    best = cand.gather(1, q_on.gather(1, cand).argmax(1, keepdim=True)).squeeze(1)
    live = ~b["done"]
    assert torch.allclose(aux["q_next"][live], q_tg.gather(1, best[:, None]).squeeze(1)[live])
    assert best[0].item() not in (0, 1, 2)                   # lo ya escuchado no puede ser a*


def test_sqnstep_con_topk_lo_pasa_al_objetivo():
    m, b = small(0), toy_batch()
    step = SQNStep(m, 0.5, every=100, topk=2)
    step(m, b)
    _, _, ref = sqn_step_terms(m, step.target, b, 0.5, topk=2)
    assert torch.allclose(step.aux["y"], ref["y"])


# --- dos redes alternadas -------------------------------------------------------------------------
def test_double_sqn_arranca_con_dos_copias_y_recomienda_con_a():
    m = small(0, cls=DoubleSQN)
    assert all(torch.equal(p, q) for p, q in zip(m.a.parameters(), m.b.parameters()))
    assert {n.split(".")[0] for n, _ in m.named_parameters()} == {"a", "b"}
    seq = toy_batch()["seq"]
    with torch.no_grad():
        m.a.q_head.bias += 1.0                               # que a y b difieran
        m.eval()
        assert torch.equal(m.recommend(seq, 3), m.a.recommend(seq, 3))
        assert torch.equal(m.q_values(seq), m.a.q_values(seq)) and torch.equal(m(seq), m.a(seq))
    same = small(0)                                          # `a` se inicializa igual que un SQN simple
    assert all(torch.equal(p, q) for p, q in zip(small(0, cls=DoubleSQN).a.parameters(), same.parameters()))


def test_swapstep_entrena_solo_una_red_por_paso_y_la_otra_evalua():
    m, b = small(0, dropout=0.3, cls=DoubleSQN), toy_batch()
    step = SwapStep(0.5, seed=3)
    m.train()
    loss = step(m, b)
    loss.backward()
    learner, other = (m.a, m.b) if step.learner == "a" else (m.b, m.a)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in learner.parameters())
    assert all(p.grad is None for p in other.parameters())
    assert other.training and learner.training               # modos restaurados
    torch.manual_seed(0)
    _, _, ref = sqn_step_terms(learner, copy.deepcopy(other).eval(), b, 0.5)
    assert torch.allclose(step.aux["q_next"], ref["q_next"])  # la otra evalúa a*, sin dropout


def test_swapstep_alterna_con_moneda_determinista_y_las_redes_divergen():
    m = small(0, cls=DoubleSQN)
    step, again = SwapStep(0.5, seed=1), SwapStep(0.5, seed=1)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    seen = []
    for i in range(12):
        opt.zero_grad(set_to_none=True)
        step(m, toy_batch(seed=i)).backward()
        opt.step()
        seen.append(step.learner)
        again(small(0, cls=DoubleSQN), toy_batch(seed=i))
        assert again.learner == step.learner                 # misma semilla, misma secuencia
    assert set(seen) == {"a", "b"}
    assert not all(torch.equal(p, q) for p, q in zip(m.a.parameters(), m.b.parameters()))


def test_monitor_agrupa_y_sondea_los_parametros_de_double_sqn():
    m, b = small(0, cls=DoubleSQN), toy_batch()
    step = SwapStep(0.5, seed=0)
    loss = step(m, b)
    gs, gq, cos = loss_probe(m, step.terms)
    assert gs > 0 and gq > 0 and -1 <= cos <= 1
    loss.backward()
    g = grad_norms(m)
    assert set(g) == {"grad_total", "grad_encoder", "grad_item_emb", "grad_q_head"}
    assert g["grad_total"] ** 2 == pytest.approx(g["grad_encoder"] ** 2 + g["grad_item_emb"] ** 2
                                                 + g["grad_q_head"] ** 2, rel=1e-5)
    mon = StabilityMonitor(every=1, probe_every=1)
    m.zero_grad(set_to_none=True)
    loss = step(m, b)
    mon.before_backward(m, step, 0, 1)
    loss.backward()
    mon.after_backward(m, step, 0, 1)
    assert mon.records[0]["L_Q"] == pytest.approx(step.terms[1].item()) and len(mon.probes) == 1


# --- recomendador y reporte -----------------------------------------------------------------------
def test_recommender_por_defecto_usa_el_double_q_del_paper_y_target_conserva_la_identidad():
    from src.models.sqn import SQNRecommender
    r = SQNRecommender()                                      # ADR-008: config adopta "swap"
    assert r.double_q == "swap" and r.model_cls is DoubleSQN and r.train_extra["double_q"] == "swap"
    f62 = SQNRecommender(double_q="target")                   # F6.2: misma identidad que antes de las variantes
    assert set(f62.train_extra) == {"gamma", "target_every", "reward"} and f62.model_cls is SQN
    s = SQNRecommender(double_q="swap", next_topk=10)
    assert s.train_extra["double_q"] == "swap" and s.train_extra["next_topk"] == 10 and s.model_cls is DoubleSQN
    with pytest.raises(ValueError):
        SQNRecommender(double_q="soft")
    with pytest.raises(ValueError):
        SQNRecommender(next_topk=0)


def test_recommender_swap_entrena_guarda_y_recarga(tmp_path):
    from src.data.loader import load_temporal_dataset
    from src.models.sequential.train import train_config
    from src.models.sqn import SQNRecommender
    d = load_temporal_dataset("val")
    t = train_config(d.cfg, n_train_users=30, n_val_users=60, limit=320, batch_size=32, max_epochs=1)
    rec = SQNRecommender(train=t, run_dir=tmp_path, double_q="swap", next_topk=5,
                         monitor={"enabled": True, "every": 5, "probe_every": 5}).fit(d)
    assert isinstance(rec.model, DoubleSQN)
    conf = json.loads((tmp_path / "config.json").read_text())
    assert conf["train"]["double_q"] == "swap" and conf["train"]["next_topk"] == 5
    hist = json.loads((tmp_path / "history.json").read_text())
    assert all(np.isfinite(r["L_Q"]) for r in hist["monitor"]["records"])
    back = SQNRecommender.from_run(tmp_path, device="cpu")
    assert back.model_cls is DoubleSQN


def test_helpers_del_reporte():
    assert suffix({"double_q": "target", "next_topk": None}) == ""
    assert suffix({"double_q": "swap", "next_topk": None}) == "_swap"
    assert suffix({"double_q": "target", "next_topk": 10}) == "_top10"
    recs = [{"epoch": e, "q_sa_mean": q} for e, q in ((0, 0.5), (0, 1.0), (1, 1.5), (1, None), (2, 2.0))]
    assert epoch_q(recs) == [1.0, 1.5, 2.0]
    assert last_growth([1.0, 1.5, 2.0]) == pytest.approx(0.25) and np.isnan(last_growth([1.0]))


def test_prueba_de_ruido_con_varias_semillas_y_placebos():
    from src.report.sqn_td_variants import noise_test
    seeds = [10.0, 12.0, 14.0]                                # sd = 2
    r = noise_test(20.0, [25.0, 24.0, 26.0], seeds, 2)
    assert r["effect"] == pytest.approx(-5.0) and r["sd"] == pytest.approx(2.0)
    assert r["outside"] and r["distinct"]                     # |−5| > 4 y fuera de [24, 26]
    assert not noise_test(20.0, [25.0, 24.0, 26.0], seeds, 3)["distinct"]   # |−5| < 6
    assert not noise_test(24.5, [20.0, 30.0], seeds, 0.1)["distinct"]       # dentro del rango de placebos


def test_sqn_train_config_duplica_epocas_y_paciencia_y_los_estudios_quedan_en_f62():
    from src.data.config import load_config
    from src.models.sequential.train import train_config
    from src.models.sqn import sqn_train_config
    from src.report import sqn_stability
    import inspect
    cfg = load_config()
    base, sqn = train_config(cfg), sqn_train_config(cfg)
    assert sqn["max_epochs"] == 2 * base["max_epochs"] and sqn["patience"] == 2 * base["patience"]
    assert sqn_train_config(cfg, max_epochs=1)["max_epochs"] == 1    # los overrides mandan
    assert '"double_q": "target"' in inspect.getsource(sqn_stability.run_or_reuse)   # F6.4 reproducible
