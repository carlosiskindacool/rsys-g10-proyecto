"""SAC architecture/gradient contracts, phase boundary and real checkpoint round-trip."""
import copy
import json

import numpy as np
import pytest
import torch

from src.models.sac import SACRecommender, SACStep, actor_loss
from src.models.sac.monitor import SACMonitor
from src.models.sequential.train import next_item_loss, train_config
from src.models.sqn import DoubleSQN, sqn_step_terms


def small(dropout=0., device="cpu"):
    torch.manual_seed(3)
    return DoubleSQN(12, max_len=6, d=16, heads=2, layers=1, dropout=dropout).to(device)


def batch(device="cpu"):
    g = torch.Generator().manual_seed(5)
    return {"seq": torch.randint(0, 12, (4, 6), generator=g).to(device),
            "target": torch.tensor([0, 1, 2, 3], device=device),
            "exclude": torch.zeros(4, 12, dtype=torch.bool, device=device),
            "next_seq": torch.randint(0, 12, (4, 6), generator=g).to(device),
            "next_exclude": torch.zeros(4, 12, dtype=torch.bool, device=device),
            "done": torch.tensor([False, False, False, True], device=device),
            "reward": torch.tensor([1., 2., 1., 2.], device=device)}


def test_actor_weights_examples_before_averaging_and_detaches_q():
    ce = torch.tensor([1., 3.], requires_grad=True)
    q = torch.tensor([3., 1.], requires_grad=True)
    loss = actor_loss(ce, q)
    assert loss.item() == 3.  # mean(Q) * mean(CE) would incorrectly give 4
    loss.backward()
    assert torch.equal(ce.grad, torch.tensor([1.5, .5]))
    assert q.grad is None
    assert actor_loss(ce, torch.ones(2)).item() == ce.mean().item()
    assert actor_loss(ce, torch.zeros(2)).item() == 0


def test_negative_weights_are_explicit_and_never_silently_transformed():
    ce = torch.tensor([2., 4.], requires_grad=True)
    loss = actor_loss(ce, torch.tensor([-1., .5]))
    loss.backward()
    assert torch.equal(ce.grad, torch.tensor([-.5, .25]))
    with pytest.raises(ValueError, match="negative Q"):
        actor_loss(ce, torch.tensor([-1., .5]), "error")
    with pytest.raises(ValueError): actor_loss(ce, torch.ones(2), "clip")
    with pytest.raises(ValueError): actor_loss(ce.mean(), torch.ones(2))


@pytest.mark.parametrize("warmup", [0, 2])
def test_actor_and_critic_gradients_remain_separate_with_shared_encoder(warmup):
    m, b = small(), batch()
    step = SACStep(.5, warmup, seed=7)
    loss = step(m, b)
    learner, other = (m.a, m.b) if step.learner == "a" else (m.b, m.a)
    actor, td = step.terms
    aq, ae = torch.autograd.grad(actor, [learner.q_head.weight, learner.blocks[0].qkv.weight],
                                 retain_graph=True, allow_unused=True)
    cq, ce = torch.autograd.grad(td, [learner.q_head.weight, learner.blocks[0].qkv.weight], retain_graph=True)
    assert aq is None and ae.abs().sum() > 0  # actor cannot optimize its weight
    assert cq.abs().sum() > 0 and ce.abs().sum() > 0  # TD still trains Q and shared encoder
    loss.backward()
    assert all(p.grad is None for p in other.parameters())
    assert learner.q_head.weight.grad.abs().sum() > 0
    assert not step.aux["weights"].requires_grad


@pytest.mark.parametrize("warmup", [0, 1, 2, 5])
def test_boundary_counts_completed_updates_across_epochs_and_preserves_warmup(tmp_path, warmup):
    m, b = small(.2), batch()
    step = SACStep(.5, warmup, seed=42)
    same_coin = SACStep(.5, warmup, seed=42)
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    phases = []
    for epoch in range(2):
        for j in range(4):
            index = epoch * 4 + j
            opt.zero_grad(set_to_none=True)
            before = step.completed_updates
            loss = step(m, b)
            assert step.completed_updates == before  # not counted until the optimizer has completed
            assert step.learner == ("a" if same_coin.rng.random() < .5 else "b")
            assert m.a.training and m.b.training
            expected = "sqn" if index < warmup else "sac"
            phases.append(step.phase)
            assert step.phase == expected
            if expected == "sqn":
                assert torch.equal(step.terms[0], step.ce)
                assert torch.equal(step.aux["weights"], torch.ones(4))
            else:
                assert torch.equal(step.aux["weights"], step.aux["q_sa"])
            other = m.b if step.learner == "a" else m.a
            old = {k: v.clone() for k, v in other.state_dict().items()}
            loss.backward(); opt.step(); step.after_optimizer_step(m, tmp_path)
            assert all(torch.equal(v, old[k]) for k, v in other.state_dict().items())
    state = step.training_state()
    assert phases == ["sqn"] * warmup + ["sac"] * (8-warmup)
    assert state["completed_updates"] == 8 and state["weighted_updates"] == 8-warmup
    assert sum(state["updates_by_phase_and_network"]["sqn"].values()) == warmup
    assert (tmp_path / "warmup.pt").exists() == (warmup > 0)
    with pytest.raises(RuntimeError): step.after_optimizer_step(m)


def test_nonfinite_attempt_does_not_count_as_optimizer_update():
    b = batch(); b["reward"][0] = float("nan")
    step = SACStep(.5, 1)
    assert not torch.isfinite(step(small(), b))
    assert step.training_state()["completed_updates"] == 0


def test_sqn_scalar_ce_unchanged_and_sac_uses_the_same_forward():
    m, b = small().a.eval(), batch()
    other = copy.deepcopy(m).eval()
    scalar, td, aux = sqn_step_terms(m, other, b, .5)
    per_example, td2, aux2 = sqn_step_terms(m, other, b, .5, ce_reduction="none")
    assert torch.equal(scalar, next_item_loss(m(b["seq"], b["exclude"]), b["target"]))
    assert torch.equal(td, td2) and torch.equal(aux["q_sa"], aux2["q_sa"])
    assert torch.allclose(scalar, per_example.mean())
    calls = []
    handle = m.item_emb.register_forward_hook(lambda *args: calls.append(1))
    sqn_step_terms(m, other, b, .5, ce_reduction="none")
    handle.remove()
    assert len(calls) == 2  # current state once for both heads, plus next state


def test_monitor_has_explicit_terms_and_keeps_phase_windows_separate():
    m, b = small(), batch()
    step, mon = SACStep(.5, 2), SACMonitor(every=5, probe_every=1)
    for t in range(4):
        m.zero_grad(set_to_none=True)
        loss = step(m, b)
        mon.before_backward(m, step, 0, t+1)
        loss.backward(); mon.after_backward(m, step, 0, t+1)
        step.after_optimizer_step(m)
    logs = mon.result()
    assert [r["phase"] for r in logs["records"]] == ["sqn", "sac"]
    assert [r["steps"] for r in logs["records"]] == [2, 2]
    assert len(logs["probes"]) == 4
    for r in logs["records"]:
        assert "L_s" not in r and all(k in r for k in ("L_CE", "L_actor", "L_TD", "weight_negative_fraction"))
        assert r["grad_q_head"] > 0 and np.isfinite(r["loss"])
    assert mon.result() == logs


@pytest.mark.parametrize("kw", [{"warmup_updates":-1}, {"warmup_updates":True}, {"warmup_updates":1.5},
                                 {"td_weight":0}, {"td_weight":float("nan")}, {"gamma":2},
                                 {"negative_q":"clip"}])
def test_invalid_method_parameters_are_rejected(kw):
    values = {"gamma":.5,"warmup_updates":2, **kw}
    with pytest.raises(ValueError): SACStep(**values)


def test_recommender_is_additional_and_requires_correct_double_q_and_phase():
    from src.models.sqn import SQNRecommender
    sqn, sac = SQNRecommender(), SACRecommender()
    assert sqn.name == "SQN" and sac.name == "SAC" and sac.model_cls is DoubleSQN
    assert "training_mode" not in sqn.train_extra and sac.train_extra["training_mode"] == "xin_sac"
    with pytest.raises(ValueError): SACRecommender(double_q="target")
    with pytest.raises(ValueError): SACRecommender().fit(None)


def test_real_training_crosses_epoch_boundary_and_reloads_selected_sac_checkpoint(tmp_path):
    from src.data.loader import load_temporal_dataset
    from src.eval.persist import load_topk
    from src.rerank.adapter import candidate_pools, rerank_pools
    d = load_temporal_dataset("val")
    t = train_config(d.cfg, n_train_users=15, n_val_users=20, limit=64,
                     batch_size=16, max_epochs=2, patience=1)
    rec = SACRecommender(window=6, d=16, heads=2, layers=1, dropout=0., train=t,
                         warmup_updates=5, run_dir=tmp_path,
                         monitor={"enabled":True,"every":1,"probe_every":4}).fit(d)
    h, c = rec.history, json.loads((tmp_path/"config.json").read_text())
    assert h["status"] == "ok" and [e["selection_eligible"] for e in h["epochs"]] == [False, True]
    assert h["best"]["epoch"] == 1 and c["checkpoint_training_state"]["weighted_updates"] == 3
    assert c["training_state"]["completed_updates"] == 8 and (tmp_path/"warmup.pt").exists()
    back = SACRecommender.from_run(tmp_path, store=rec.store).fit(d)
    users, recs = load_topk(tmp_path)
    assert np.array_equal(back.recommend_batch(users,10), recs)
    assert back.warmup_updates == 5 and back.reward == rec.reward
    pools = candidate_pools(back, users[:2], 20)
    items = d.items.sort_values("item_idx")
    medians = d.user_profiles.set_index("user_idx").loc[users[:2],"median_pop"].to_numpy()
    out, _ = rerank_pools(pools, items.popularity.to_numpy(), medians, 10, 0.)
    assert np.array_equal(out, np.stack([ids[:10] for ids,_ in pools]))


def test_insufficient_budget_cannot_be_reported_as_a_trained_sac_run(tmp_path):
    from src.data.loader import load_temporal_dataset
    d = load_temporal_dataset("val")
    t = train_config(d.cfg, n_train_users=10, n_val_users=10, limit=32, batch_size=16, max_epochs=1)
    rec = SACRecommender(window=6, d=8, heads=2, layers=1, train=t, warmup_updates=10,
                         monitor=None, run_dir=tmp_path).fit(d)
    assert rec.history["status"] == "incomplete_selection"
    assert not (tmp_path/"model.pt").exists() and not (tmp_path/"topk.parquet").exists()
    with pytest.raises(ValueError, match="no selected checkpoint"):
        SACRecommender.from_run(tmp_path)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_mps_sac_forward_backward_is_finite():
    m, b = small(.2, "mps"), batch("mps")
    step = SACStep(.5,0)
    loss = step(m,b)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_sac_warmup_is_bitwise_equal_to_independent_sqn_updates():
    from src.models.sqn import SwapStep
    a = small(.3); b = copy.deepcopy(a)
    sa, sb = SwapStep(.5, seed=11), SACStep(.5, 10, seed=11)
    oa, ob = torch.optim.Adam(a.parameters(), lr=.001), torch.optim.Adam(b.parameters(), lr=.001)
    for _ in range(4):
        bt = batch(); rng = torch.get_rng_state()
        oa.zero_grad(set_to_none=True); la = sa(a, bt); la.backward(); oa.step()
        torch.set_rng_state(rng)
        ob.zero_grad(set_to_none=True); lb = sb(b, bt); lb.backward(); ob.step(); sb.after_optimizer_step(b)
        assert torch.equal(la,lb) and sa.learner == sb.learner
        assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())


def test_direct_sac_api_refuses_to_overwrite_existing_runs(tmp_path):
    p=tmp_path/"model.pt";p.write_bytes(b"existing SQN checkpoint")
    rec=SACRecommender(train={"seed":42},run_dir=tmp_path,warmup_updates=0)
    with pytest.raises(ValueError,match="empty"):
        rec.fit(None)
    assert p.read_bytes()==b"existing SQN checkpoint"


def test_explicit_profile_reward_replaces_the_config_reward():
    from src.models.sac.recommender import load_sac_config
    from src.models.sac.train import _method_params
    spec = load_sac_config("config/sac_b_candidate.yaml")
    assert spec["sac"]["reward"] == {"discover": 1.0, "relisten": 2.0}
    profile = {"candidate": "relative_clipped", "alpha": 0.328683}
    params = _method_params(spec, reward=profile)
    assert "reward" not in params and params["warmup_updates"] == 384
    assert _method_params(spec, reward=None)["reward"] == {"discover": 1.0, "relisten": 2.0}
    assert spec["sac"]["reward"] == {"discover": 1.0, "relisten": 2.0}  # config is not mutated
