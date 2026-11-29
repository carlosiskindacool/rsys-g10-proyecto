"""F10.10 (#127): CE ponderada por recompensa inmediata, sin cabeza Q ni TD."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.sequential.data import SequenceStore, TrainLoader
from src.models.sequential.sasrec import SASRec
from src.models.sequential.train import next_item_step_loss
from src.models.sqn.profile_reward import VERSION
from src.models.sqn.recommender import SQNRecommender
from src.models.weighted_ce import (WeightedCERecommender, WeightedCEStep, load_weighted_ce_config,
                                    normalize_weights, reward_weights, weighted_ce)

WEIGHTING = dict(transform="identity", normalization="batch_mean", negative="error", zero_sum="error")


def small():
    torch.manual_seed(3)
    return SASRec(12, max_len=6, d=16, heads=2, layers=1, dropout=0.)


def batch(reward):
    g = torch.Generator().manual_seed(5)
    return {"seq": torch.randint(0, 12, (4, 6), generator=g), "target": torch.tensor([0, 1, 2, 3]),
            "exclude": torch.zeros(4, 12, dtype=torch.bool), "reward": torch.tensor(reward)}


def store():
    return SequenceStore(np.array([4, 9, 21]), np.array([0, 1, 1, 2, 1, 2, 1]),
                         np.array([1, 1, 0, 1, 1, 1, 1], bool), np.array([0, 3, 5, 7]),
                         np.array([3, 2, 2]), np.array([3, 2, 2]), 3)


def test_ce_is_weighted_per_example_before_averaging():
    scores = torch.tensor([[2., 0., 0.], [0., 0., 2.]], requires_grad=True)
    target = torch.tensor([0, 0])
    loss, ce, w = weighted_ce(scores, target, torch.tensor([3., 1.]), WEIGHTING)
    torch.testing.assert_close(w, torch.tensor([1.5, .5]))
    torch.testing.assert_close(loss, (1.5 * ce[0] + .5 * ce[1]) / 2)
    assert not torch.isclose(loss, ce.mean())   # weight*mean(CE) would ignore the per-example pairing
    loss.backward()
    assert scores.grad is not None


@pytest.mark.parametrize("value", [1., 2., .37])
def test_constant_positive_weights_recover_sasrec_ce_and_gradients(value):
    b = batch([value] * 4)
    base_model, weighted_model = small(), small()
    base = next_item_step_loss(base_model, b)
    weighted = WeightedCEStep(WEIGHTING)(weighted_model, b)
    torch.testing.assert_close(weighted, base)
    base.backward()
    weighted.backward()
    for p, q in zip(base_model.parameters(), weighted_model.parameters()):
        torch.testing.assert_close(p.grad, q.grad)


def test_b_signal_is_not_constant_and_differs_from_sasrec():
    b = batch([1., 2., 1., 2.])   # alpha=0: discover=1, relisten=2
    step = WeightedCEStep(WEIGHTING)
    loss = step(small(), b)
    torch.testing.assert_close(step.weights, torch.tensor([2 / 3, 4 / 3, 2 / 3, 4 / 3]))
    assert not torch.isclose(loss, next_item_step_loss(small(), b))


def test_weights_carry_no_gradient_and_are_normalized_to_mean_one():
    r = torch.tensor([2., 1., .8, 1.9], requires_grad=True)
    w = normalize_weights(reward_weights(r))
    assert not w.requires_grad
    torch.testing.assert_close(w.mean(), torch.tensor(1.))


@pytest.mark.parametrize("reward", [[-.1, 1.], [float("nan"), 1.], [float("inf"), 1.]])
def test_negative_or_nonfinite_rewards_fail_without_transformation(reward):
    with pytest.raises(ValueError):
        reward_weights(torch.tensor(reward))


def test_zero_sum_fails_and_isolated_zero_weight_is_allowed():
    with pytest.raises(ValueError, match="zero"):
        normalize_weights(torch.zeros(3))
    torch.testing.assert_close(normalize_weights(torch.tensor([0., 2.])), torch.tensor([0., 2.]))


@pytest.mark.parametrize("override", [dict(transform="clip"), dict(negative="shift"), dict(zero_sum="skip"),
                                      dict(normalization="none"), dict(extra=1)])
def test_unknown_weighting_is_rejected(override):
    with pytest.raises(ValueError):
        WeightedCEStep({**WEIGHTING, **override})


def test_recommender_has_no_q_head_or_td_and_saves_its_weighting():
    rec = WeightedCERecommender()
    assert rec.model_cls is SASRec and not hasattr(SASRec, "heads")
    assert rec.weighting == load_weighted_ce_config()["weighting"] == WEIGHTING
    assert rec.train_extra == {"reward": {"discover": 1., "relisten": 2.}, "weighting": WEIGHTING,
                               "q_head": False, "td": False}
    step, _ = rec.training_setup()
    assert isinstance(step, WeightedCEStep)


@pytest.mark.parametrize("alpha", [0., .25])
def test_loader_reward_is_the_same_one_sqn_consumes(alpha):
    data = SimpleNamespace(items=pd.DataFrame({"item_idx": [2, 0, 1], "popularity": [300, 50, 100]}),
                           user_profiles=pd.DataFrame({"user_idx": [9, 4], "median_pop": [200, 100]}))
    reward = dict(candidate="relative_clipped", alpha=alpha, version=VERSION, discover=1., relisten=2.)
    out = []
    for cls in (SQNRecommender, WeightedCERecommender):
        rec = cls(reward=reward)
        rec.data = data
        _, loader = rec.training_setup()
        out.append(next(iter(loader(store(), 2, 3, shuffle=False))))
    assert torch.equal(out[0]["reward"], out[1]["reward"])
    plain = next(iter(TrainLoader(store(), 2, 3, shuffle=False)))
    for key in plain:
        assert torch.equal(out[1][key], plain[key])   # same SASRec inputs, only the reward is added


def test_profile_reward_validation_is_shared_with_sqn():
    bad = dict(candidate="relative_clipped", alpha=-1, version=VERSION, discover=1., relisten=2.)
    with pytest.raises(ValueError):
        WeightedCERecommender(reward=bad)
    with pytest.raises(ValueError):
        WeightedCERecommender(reward={"discover": 1.})


def test_short_training_run_is_finite_and_reduces_loss():
    model, step = small(), WeightedCEStep(WEIGHTING)
    b = batch([2., 1., .8, 1.9])
    opt = torch.optim.Adam(model.parameters(), lr=.01)
    losses = []
    for _ in range(20):
        opt.zero_grad()
        loss = step(model, b)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert all(np.isfinite(losses)) and losses[-1] < losses[0]
    assert step.training_state()["batches"] == 20


@pytest.mark.parametrize("flags, expected_batch", [([], None), (["--dry-run"], 32), (["--batch-size", "64"], 64)])
def test_cli_uses_selected_sasrec_budget_and_supports_overrides(monkeypatch, tmp_path, flags, expected_batch):
    from types import SimpleNamespace
    from src.data.config import load_config
    from src.models.weighted_ce import train as cli

    cfg = load_config()
    monkeypatch.setattr(cli, "load_temporal_dataset", lambda cut: SimpleNamespace(cfg=cfg))

    def capture_training(self, data):
        self.history = {"status": "ok", "best": {"epoch": 0}}
        return self

    monkeypatch.setattr(cli.WeightedCERecommender, "fit", capture_training)
    rec = cli.main(["--run-dir", str(tmp_path), *flags])
    selected = cfg["sequential"]["selected"]
    assert rec.train["batch_size"] == (expected_batch or selected["batch_size"])
    assert rec.train["lr"] == selected["lr"]
