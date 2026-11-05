"""F6.2 — SQN: cabezal Q, pérdida TD (Double Q-learning) y paso de entrenamiento con red target."""
import copy

import numpy as np
import pytest
import torch

from src.data.config import load_config
from src.models.sequential import PAD, SASRec, SequenceStore, TransitionLoader
from src.models.sequential.train import next_item_loss
from src.models.sqn import SQN, SQNStep, sqn_from_config, sqn_step_loss, td_loss

N, D, W = 12, 16, 6


def small(cls=SQN, seed=0):
    torch.manual_seed(seed)
    return cls(N, max_len=W, d=D, heads=2, layers=1, dropout=0.0)


def toy_batch(b=5, seed=1):
    g = torch.Generator().manual_seed(seed)
    seq = torch.randint(0, N, (b, W), generator=g)
    seq[:, :2] = PAD
    nxt = torch.randint(0, N, (b, W), generator=g)
    return {"seq": seq, "target": torch.randint(0, N, (b,), generator=g),
            "exclude": torch.zeros(b, N, dtype=torch.bool), "next_seq": nxt,
            "next_exclude": torch.zeros(b, N, dtype=torch.bool),
            "done": torch.tensor([False] * (b - 1) + [True]), "reward": torch.rand(b, generator=g)}


# --- modelo ---------------------------------------------------------------------------------------
def test_cabeza_q_es_lineal_d_a_catalogo():
    m = small()
    assert (m.q_head.in_features, m.q_head.out_features) == (D, N)
    assert m.q_values(toy_batch()["seq"]).shape == (5, N)


def test_recomienda_con_la_cabeza_supervisada():
    """Con los pesos de un SASRec, SQN puntúa y recomienda igual, y cambiar la cabeza Q no lo altera."""
    base, sqn = small(SASRec), small()
    sqn.load_state_dict(base.state_dict(), strict=False)
    b = toy_batch()
    base.eval(), sqn.eval()
    assert torch.equal(sqn(b["seq"], b["exclude"]), base(b["seq"], b["exclude"]))
    before = sqn.recommend(b["seq"], 3)
    torch.nn.init.normal_(sqn.q_head.weight, std=5.0)
    assert torch.equal(sqn.recommend(b["seq"], 3), before)
    assert torch.equal(before, base.recommend(b["seq"], 3))


def test_heads_coincide_con_forward_y_q_values():
    m = small().eval()
    b = toy_batch()
    scores, q = m.heads(b["seq"], b["exclude"])
    assert torch.equal(scores, m(b["seq"], b["exclude"]))
    assert torch.equal(q, m.q_values(b["seq"]))


def test_config_elegida_en_f5_3():
    cfg = load_config()
    m = sqn_from_config(cfg, 100)
    s = cfg["sequential"]["selected"]
    assert (m.max_len, m.d, len(m.blocks), m.q_head.out_features) == (s["window"], s["d"], s["layers"], 100)


# --- pérdida TD -----------------------------------------------------------------------------------
def test_td_a_mano_double_q_y_mascara():
    q = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    action, reward = torch.tensor([2, 0, 0]), torch.tensor([1.0, 0.5, 2.0])
    online = torch.tensor([[9.0, 1.0, 5.0], [0.0, 3.0, 1.0], [1.0, 1.0, 1.0]])
    tgt = torch.tensor([[10.0, 20.0, 30.0], [4.0, 6.0, 8.0], [7.0, 7.0, 7.0]])
    excl = torch.tensor([[True, False, False], [False, False, False], [False, False, False]])
    done = torch.tensor([False, False, True])
    # fila 0: el online prefiere el ítem 0 pero está oculto -> a*=2; la target lo evalúa: 30
    # fila 1: a*=1 (online); target(1)=6 (distinto del argmax de la target, que sería 2 -> 8)
    # fila 2: terminal -> y = r
    y = torch.tensor([1.0 + 0.9 * 30.0, 0.5 + 0.9 * 6.0, 2.0])
    qsa = torch.tensor([3.0, 0.0, 5.0])
    assert td_loss(q, action, reward, online, tgt, done, 0.9, excl).item() == pytest.approx(((qsa - y) ** 2).mean().item())


def test_td_sin_mascara_usa_todo_el_catalogo():
    q = torch.zeros(1, 3)
    online, tgt = torch.tensor([[0.0, 1.0, 0.0]]), torch.tensor([[5.0, 7.0, 9.0]])
    loss = td_loss(q, torch.tensor([0]), torch.tensor([0.0]), online, tgt, torch.tensor([False]), 1.0)
    assert loss.item() == pytest.approx(49.0)


def test_td_gradiente_solo_en_q_de_la_accion_tomada():
    q = torch.zeros(2, 4, requires_grad=True)
    nxt_o, nxt_t = torch.rand(2, 4, requires_grad=True), torch.rand(2, 4, requires_grad=True)
    td_loss(q, torch.tensor([1, 3]), torch.ones(2), nxt_o, nxt_t, torch.tensor([False, False]), 0.9).backward()
    assert (q.grad != 0).nonzero().tolist() == [[0, 1], [1, 3]]
    assert nxt_o.grad is None and nxt_t.grad is None             # el objetivo no lleva gradiente


# --- paso de entrenamiento ------------------------------------------------------------------------
def test_paso_es_ls_mas_lq_y_el_gradiente_llega_al_codificador():
    m, b = small(), toy_batch()
    tgt = copy.deepcopy(m).eval()
    loss = sqn_step_loss(m, tgt, b, 0.5)
    scores, q = m.heads(b["seq"], b["exclude"])
    with torch.no_grad():
        l_q = td_loss(q, b["target"], b["reward"], m.q_values(b["next_seq"]), tgt.q_values(b["next_seq"]),
                      b["done"], 0.5, b["next_exclude"])
    assert loss.item() == pytest.approx((next_item_loss(scores, b["target"]) + l_q).item(), rel=1e-5)
    loss.backward()
    assert m.q_head.weight.grad.abs().sum() > 0
    assert m.item_emb.weight.grad.abs().sum() > 0 and m.blocks[0].qkv.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in tgt.parameters())


def test_sqnstep_sincroniza_la_target_cada_every_pasos():
    m, b = small(), toy_batch()
    step = SQNStep(m, gamma=0.5, every=3)
    assert not step.target.training and not any(p.requires_grad for p in step.target.parameters())
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    init = {k: v.clone() for k, v in m.state_dict().items()}
    def same(a, bb):
        return all(torch.equal(a[k], bb[k]) for k in a)
    for i in range(1, 7):
        opt.zero_grad()
        step(m, b).backward()
        opt.step()
        assert step.n == i
        if i < 3:
            assert same(step.target.state_dict(), init)          # aún la copia del inicio
    # en la llamada 3 se copió el modelo de ANTES de ese paso; el de la llamada 6, el de antes del sexto
    assert not same(step.target.state_dict(), init) and not same(step.target.state_dict(), m.state_dict())
    step(m, b)                                                  # llamada 7: sin sincronizar
    assert not same(step.target.state_dict(), m.state_dict())


def test_sqnstep_aprende_ls_y_lq_bajan():
    m, b = small(), toy_batch(b=16)
    step, opt = SQNStep(m, gamma=0.5, every=5), torch.optim.Adam(m.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = step(m, b)
        first = first if first is not None else loss.item()
        loss.backward()
        opt.step()
    assert np.isfinite(loss.item()) and loss.item() < 0.5 * first


# --- con transiciones reales ----------------------------------------------------------------------
def test_real_paso_con_transition_loader():
    from src.data.temporal_split import load_temporal_split
    *_, bnd = load_temporal_split()
    store = SequenceStore.load(users=bnd.user_idx.to_numpy()[:20])
    b = next(iter(TransitionLoader(store, W, batch_size=32, seed=0)))
    b["reward"] = (b["relistens"] > 0).float()                   # recompensa de prueba; la real es de F6.3
    m = SQN(store.n_items, max_len=W, d=D, heads=2, layers=1, dropout=0.0)
    loss = SQNStep(m, gamma=0.5, every=10)(m, b)
    assert torch.isfinite(loss)
    loss.backward()
    assert m.q_head.weight.grad.abs().sum() > 0


# --- recompensa provisoria y conexión con el bucle de F5.3 ------------------------------------------
def test_recompensa_provisoria():
    from src.models.sqn import reward_from_relistens
    r = reward_from_relistens(torch.tensor([0, 1, 7]), 1.0, 5.0)
    assert r.tolist() == [1.0, 5.0, 5.0]


def test_loss_en_modo_train_no_usa_dropout_en_el_siguiente_estado():
    """El argmax del estado siguiente se calcula sin dropout y deja el modelo en el modo en que estaba."""
    m = SQN(N, max_len=W, d=D, heads=2, layers=1, dropout=0.5).train()
    b = toy_batch()
    t = copy.deepcopy(m).eval()
    a = sqn_step_loss(m, t, b, 0.5)
    assert m.training and torch.isfinite(a)


def test_sqn_recommender_entrena_unos_pasos_con_el_bucle_de_f5_3(tmp_path):
    import json
    from src.data.loader import load_temporal_dataset
    from src.models.sequential.train import train_config
    from src.models.sqn import RewardLoader, SQNRecommender
    d = load_temporal_dataset("val")
    t = train_config(d.cfg, n_train_users=30, n_val_users=60, limit=96, batch_size=32, max_epochs=1)
    rec = SQNRecommender(train=t, run_dir=tmp_path, gamma=0.5, target_every=2, double_q="target").fit(d)   # F6.2
    assert isinstance(rec.model, SQN) and rec.history["status"] == "ok" and len(rec.history["log"]) == 0
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["model"] == "SQN" and cfg["train"]["gamma"] == 0.5 and cfg["train"]["target_every"] == 2
    assert cfg["train"]["reward"] == d.cfg["sequential"]["sqn"]["reward"]
    again = SQNRecommender.from_run(tmp_path).fit(d)           # el checkpoint con q_head se recarga
    assert torch.equal(again.model.q_head.weight, rec.model.q_head.weight)
    assert isinstance(next(iter(RewardLoader(rec.store, 6, 4)))["reward"], torch.Tensor)
