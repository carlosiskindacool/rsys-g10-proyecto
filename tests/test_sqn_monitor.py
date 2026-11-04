"""F6.4 — Instrumentación de estabilidad: estadísticas correctas y sin efecto sobre el entrenamiento."""
import copy
import json
import math

import numpy as np
import pytest
import torch

from src.models.sequential import PAD
from src.models.sequential.train import next_item_step_loss
from src.models.sqn import SQN, SQNStep, StabilityMonitor, sqn_step_terms, td_loss, td_terms
from src.models.sqn.monitor import grad_norms, loss_probe, q_stats
from src.report.sqn_stability import q_bound, reward_analysis

N, D, W = 12, 16, 6


def small(seed=0, dropout=0.0):
    torch.manual_seed(seed)
    return SQN(N, max_len=W, d=D, heads=2, layers=1, dropout=dropout)


def toy_batch(b=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(0, N, (b, W), generator=g)
    seq[:, :2] = PAD
    return {"seq": seq, "target": torch.randint(0, N, (b,), generator=g),
            "exclude": torch.zeros(b, N, dtype=torch.bool), "next_seq": torch.randint(0, N, (b, W), generator=g),
            "next_exclude": torch.zeros(b, N, dtype=torch.bool),
            "done": torch.tensor([False] * (b - 1) + [True]), "reward": torch.rand(b, generator=g)}


def train(model, batches, step_loss, monitor=None, seed=7):
    """El mismo orden de llamadas que `train_loop` (F5.3)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    for i, b in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        loss = step_loss(model, b)
        if monitor is not None:
            monitor.before_backward(model, step_loss, 0, i)
        loss.backward()
        if monitor is not None:
            monitor.after_backward(model, step_loss, 0, i)
        opt.step()
    return model


# --- términos de la pérdida -----------------------------------------------------------------------
def test_td_terms_coincide_con_td_loss_y_anula_terminales():
    g = torch.Generator().manual_seed(0)
    q, on, tg = (torch.randn(4, 5, generator=g) for _ in range(3))
    a, r = torch.tensor([0, 1, 2, 3]), torch.tensor([1.0, 0.5, 2.0, 0.0])
    done = torch.tensor([False, True, False, True])
    q_sa, y, q_next, online_max = td_terms(q, a, r, on, tg, done, 0.5)
    assert torch.nn.functional.mse_loss(q_sa, y).item() == pytest.approx(td_loss(q, a, r, on, tg, done, 0.5).item())
    assert torch.equal(y[done], r[done]) and (q_next[done] == 0).all() and (online_max[done] == 0).all()
    best = on.argmax(1)
    assert torch.allclose(online_max[~done], on[~done, best[~done]])
    assert torch.allclose(q_next[~done], tg[~done, best[~done]])


def test_sqnstep_expone_terms_y_aux_sin_cambiar_la_perdida():
    m, b = small(), toy_batch()
    step = SQNStep(m, gamma=0.5, every=100)
    loss = step(m, b)
    l_s, l_q = step.terms
    assert loss.item() == pytest.approx((l_s + l_q).item())
    ref_s, ref_q, _ = sqn_step_terms(m, step.target, b, 0.5)
    assert l_s.item() == pytest.approx(ref_s.item()) and l_q.item() == pytest.approx(ref_q.item())
    assert step.aux["q_sa"].shape == (6,) and not step.aux["q_sa"].requires_grad


# --- estadísticas ---------------------------------------------------------------------------------
def test_q_stats_a_mano():
    aux = {"q_sa": torch.tensor([1.0, -3.0, 2.0]), "y": torch.tensor([0.0, -1.0, 2.5]),
           "q_next": torch.tensor([4.0, 2.0, 0.0]), "online_max": torch.tensor([5.0, 2.5, 0.0]),
           "reward": torch.tensor([1.0, 0.0, 2.5]), "done": torch.tensor([False, False, True])}
    s = q_stats(aux, (torch.tensor(3.0), torch.tensor(0.25)))
    assert s["L_s"] == 3.0 and s["L_Q"] == 0.25
    assert s["q_sa_mean"] == pytest.approx(0.0) and s["q_sa_max"] == 3.0
    assert s["td_abs_mean"] == pytest.approx((1 + 2 + 0.5) / 3)
    assert s["q_next_mean"] == pytest.approx(3.0)                 # la fila terminal no cuenta
    assert s["double_q_gap"] == pytest.approx(((5 - 4) + (2.5 - 2)) / 2)
    assert s["q_sa_p99"] == pytest.approx(np.quantile([1, 3, 2], 0.99))


def test_normas_de_gradiente_por_grupo_suman_la_total():
    m, b = small(), toy_batch()
    step = SQNStep(m, gamma=0.5, every=100)
    step(m, b).backward()
    g = grad_norms(m)
    assert set(g) == {"grad_total", "grad_encoder", "grad_item_emb", "grad_q_head"}
    assert g["grad_total"] ** 2 == pytest.approx(g["grad_encoder"] ** 2 + g["grad_item_emb"] ** 2 + g["grad_q_head"] ** 2,
                                                 rel=1e-5)


def test_sonda_coincide_con_gradientes_separados_y_no_toca_grad():
    m, b = small(), toy_batch()
    step = SQNStep(m, gamma=0.5, every=100)
    step(m, b)
    gs, gq, cos = loss_probe(m, step.terms)
    assert all(p.grad is None for p in m.parameters())           # la sonda no acumula en .grad
    ps = [p for n, p in m.named_parameters() if n.split(".")[0] in ("blocks", "ln", "pos_emb")]
    a = torch.cat([g.reshape(-1) for g in torch.autograd.grad(step.terms[0], ps, retain_graph=True)])
    c = torch.cat([g.reshape(-1) for g in torch.autograd.grad(step.terms[1], ps, retain_graph=True)])
    assert gs == pytest.approx(a.norm().item(), rel=1e-5) and gq == pytest.approx(c.norm().item(), rel=1e-5)
    assert cos == pytest.approx((a @ c / (a.norm() * c.norm())).item(), abs=1e-5)


# --- el monitor no cambia el entrenamiento --------------------------------------------------------
def test_monitor_no_cambia_el_entrenamiento_con_dropout():
    batches = [toy_batch(seed=s) for s in range(9)]
    plain = train(small(dropout=0.3), batches, SQNStep(small(dropout=0.3), 0.5, 3))
    m = small(dropout=0.3)
    watched = train(m, batches, SQNStep(m, 0.5, 3), StabilityMonitor(every=2, probe_every=2))
    # la SQNStep de `plain` copia un modelo distinto pero idéntico (misma semilla): mismo objetivo
    for k, v in plain.state_dict().items():
        assert torch.equal(v, watched.state_dict()[k]), k


def test_registros_promedian_every_pasos_y_son_json_valido():
    m = small()
    mon = StabilityMonitor(every=4, probe_every=3)
    train(m, [toy_batch(seed=s) for s in range(10)], SQNStep(m, 0.5, 5), mon)
    out = mon.result()
    assert [r["t"] for r in out["records"]] == [4, 8]               # los pasos 9-10 no completan un registro
    assert [p["t"] for p in out["probes"]] == [3, 6, 9]
    assert {"L_s", "L_Q", "q_sa_p99", "q_next_p99", "td_abs_mean", "grad_q_head", "double_q_gap"} <= set(out["records"][0])
    json.dumps(out, allow_nan=False)                                # sin NaN: JSON estricto
    assert all(-1 - 1e-6 <= p["cos"] <= 1 + 1e-6 for p in out["probes"])


def test_con_sasrec_solo_registra_gradientes():
    torch.manual_seed(0)
    from src.models.sequential import SASRec
    m = SASRec(N, max_len=W, d=D, heads=2, layers=1, dropout=0.0)
    mon = StabilityMonitor(every=2, probe_every=1)
    train(m, [toy_batch(seed=s) for s in range(4)], next_item_step_loss, mon)
    assert mon.probes == [] and set(mon.records[0]) == {"epoch", "step", "t", "grad_total", "grad_encoder",
                                                         "grad_item_emb"}


def test_every_invalido():
    with pytest.raises(ValueError):
        StabilityMonitor(every=0)


# --- análisis previo de recompensas ---------------------------------------------------------------
def test_analisis_previo_de_recompensas():
    rows = {r["name"]: r for r in reward_analysis(0.5, {"A": {"discover": 1, "relisten": 5},
                                                          "E": {"discover": 0, "relisten": 1}}, 0.5)}
    a, e = rows["A"], rows["E"]
    assert (a["ratio"], a["mean"], a["var"], a["q_offset"], a["bound"]) == (5, 3, 4, 2, 10)
    assert math.isinf(e["ratio"]) and e["var"] == 0.25 and e["q_offset"] == 0 and e["bound"] == 2
    assert q_bound({"discover": 0.2, "relisten": 1.0}, 0.9) == pytest.approx(10)


# --- con el bucle real ----------------------------------------------------------------------------
def test_sqn_recommender_guarda_el_monitor_en_history(tmp_path):
    from src.data.loader import load_temporal_dataset
    from src.models.sequential.train import train_config
    from src.models.sqn import SQNRecommender
    d = load_temporal_dataset("val")
    t = train_config(d.cfg, n_train_users=30, n_val_users=60, limit=320, batch_size=32, max_epochs=1)
    rec = SQNRecommender(train=t, run_dir=tmp_path, gamma=0.5, target_every=2,
                         monitor={"enabled": True, "every": 5, "probe_every": 5}).fit(d)
    hist = json.loads((tmp_path / "history.json").read_text())
    assert [r["t"] for r in hist["monitor"]["records"]] == [5, 10] and len(hist["monitor"]["probes"]) == 2
    assert all(np.isfinite(r["L_Q"]) for r in hist["monitor"]["records"])
    conf = json.loads((tmp_path / "config.json").read_text())
    assert "monitor" not in conf["train"]                          # no cambia la identidad de la corrida
    off = SQNRecommender(train=t, monitor={"enabled": False})
    assert off.make_monitor() is None and rec.history["monitor"] == hist["monitor"]


# --- F6.4.1: placebo y atribución -----------------------------------------------------------------
def test_placebo_conserva_la_distribucion_y_rompe_la_relacion_con_el_item():
    from src.data.temporal_split import load_temporal_split
    from src.models.sequential import SequenceStore
    from src.models.sqn import RewardLoader
    *_, bnd = load_temporal_split()
    store = SequenceStore.load(users=bnd.user_idx.to_numpy()[:40])
    real = RewardLoader(store, W, batch_size=64, shuffle=False, discover=0.2, relisten=1.0)
    plac = RewardLoader(store, W, batch_size=64, shuffle=False, discover=0.2, relisten=1.0, placebo_seed=0)
    again = RewardLoader(store, W, batch_size=64, shuffle=False, discover=0.2, relisten=1.0, placebo_seed=0)
    assert np.array_equal(np.sort(real.rel), np.sort(plac.rel))          # misma distribución
    assert not np.array_equal(real.rel, plac.rel)                        # otra asignación a las transiciones
    assert np.array_equal(plac.rel, again.rel)                           # determinista dada la semilla
    b_real, b_plac = next(iter(real)), next(iter(plac))
    assert torch.equal(b_real["target"], b_plac["target"]) and torch.equal(b_real["seq"], b_plac["seq"])
    expected = torch.where(torch.from_numpy(plac.rel[:64].astype(np.int64)) > 0, 1.0, 0.2)
    assert torch.allclose(b_plac["reward"], expected)                    # solo cambia la recompensa


def test_placebo_cambia_la_identidad_de_la_corrida_y_las_candidatas_no():
    from src.models.sqn import SQNRecommender
    base = SQNRecommender(reward={"discover": 1.0, "relisten": 2.0})
    plac = SQNRecommender(reward={"discover": 1.0, "relisten": 2.0, "placebo_seed": 0})
    assert "placebo_seed" not in base.train_extra["reward"]
    assert base.train_extra["reward"] != plac.train_extra["reward"]


def test_gini_y_solapamiento_a_mano():
    from src.report.sqn_stability import gini, overlap
    assert gini([5, 5, 5, 5]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 12]) == pytest.approx(0.75)                     # (n-1)/n con todo en un ítem
    a = np.array([[1, 2, 3], [4, 5, 6]])
    b = np.array([[1, 9, 2], [7, 8, 9]])
    ov, top1 = overlap(a, b)
    assert ov == pytest.approx((2 / 3 + 0) / 2) and top1 == 0.5


def test_atribucion_compara_contenido_con_ruido():
    from src.report.sqn_stability import attribution
    def row(lab, d, a, o, n, recs):
        return {"label": lab, "delta": d, "arp": a, "overlap": o, "distinct": n, "recs": np.array(recs)}
    ref = row("SASRec", 10.0, 100, 1.0, 50, [[1, 2], [3, 4]])
    noise = row("s43", 11.0, 101, 0.75, 52, [[1, 2], [3, 9]])          # cambia 1 de 4 -> ruido 25 %
    cand = row("A", 20.0, 130, 0.5, 40, [[1, 7], [8, 9]])
    plac = row("A′", 12.0, 102, 0.55, 48, [[1, 2], [3, 4]])            # cambia 3 de 4 frente a la candidata
    r = attribution([cand], {"A′": plac}, noise, ref)[0]
    assert r["far"] is True                                             # 0,50 < 0,75
    assert r["delta"] == (8.0, 1.0, True) and r["distinct"] == (-8, 2, True)
    assert r["change"] == (pytest.approx(0.75), pytest.approx(0.25), True)
    assert r["split"]["delta"] == (10.0, 2.0, 8.0)                     # total = escala (placebo) + contenido


def test_saltos_de_q_en_cada_sincronizacion():
    from src.report.sqn_stability import sync_jumps
    # Q medio constante dentro de cada tramo de 100 pasos y un escalón en cada sincronización
    recs = [{"t": t, "q_sa_mean": 1.0 + (t - 1) // 100 * 0.5} for t in range(25, 301, 25)]
    recs[2]["q_sa_mean"] = None                                         # registros sin Q se saltan
    assert sync_jumps(recs, 100) == pytest.approx([0.5, 0.5])          # en t=100 y t=200 (t=300 es el final)
    assert sync_jumps([], 100) == []
