"""Control γ = 0 (#120): mismas verificaciones de presupuesto que la recompensa, salvo γ."""
import json

import pandas as pd
import pytest

from src.models.sqn.profile_reward import read_profile_reward
from src.report import f120_gamma as m


def _configs(gamma=0.0):
    train = dict(lr=0.001, batch_size=512, max_epochs=20, patience=6, gamma=0.5, double_q="swap",
                 n_train_users=10000, reward={"discover": 1.0, "relisten": 2.0})
    base = dict(model="SQN", cut="val", arch={"d": 64}, users_md5="x", users=5000, k=10, seed=42,
                exclude_seen=True, history="train", split_fingerprint="f", protocol="ADR-007",
                status="ok", train=train)
    candidate = json.loads(json.dumps(base))
    candidate["train"].update(gamma=gamma, reward=read_profile_reward(m.REWARD))
    return base, candidate


def test_defaults():
    s = m.settings([])
    assert s["run"] == m.ROOT / "data/processed/runs/f120/gamma0_relative_clipped_15pct"
    assert s["out"] == m.ROOT / "reports/f120"
    assert s["evaluation"] == m.ROOT / "data/processed/runs/f120/evaluation/gamma0_relative_clipped_15pct"
    assert s["gamma05"] is None


def test_gamma0_passes_with_frozen_reward():
    control, candidate = _configs()
    m.validate_gamma0(control, candidate)
    assert candidate["train"]["gamma"] == 0.0  # the check does not mutate the candidate


def test_rejects_nonzero_gamma():
    control, candidate = _configs(gamma=0.5)
    with pytest.raises(ValueError, match="gamma = 0"):
        m.validate_gamma0(control, candidate)


def test_rejects_other_budget_changes():
    control, candidate = _configs()
    candidate["train"]["lr"] = 0.01
    with pytest.raises(ValueError):
        m.validate_gamma0(control, candidate)


def test_reward_is_the_one_frozen_in_adr016():
    assert m.frozen_reward().startswith("7b5a98c3")


def test_epoch_table_reports_y_equals_r():
    history = {"best_epoch": 1, "epochs": [
        dict(epoch=0, ndcg=0.1, recall=0.05, seconds=10.0), dict(epoch=1, ndcg=0.2, recall=0.06, seconds=25.0)],
        "monitor": {"records": [
            dict(epoch=e, L_s=1.0, L_Q=0.5, q_sa_mean=1.0, reward_mean=1.3, y_mean=1.3,
                 grad_encoder=0.4, grad_q_head=0.6) for e in (0, 0, 1)]}}
    table = m.epoch_table(history)
    assert table.epoch.tolist() == [1, 2]
    assert table.epoch_seconds.tolist() == [10.0, 15.0]
    assert table.selected.tolist() == [False, True]
    assert table.max_y_minus_r.max() == pytest.approx(0.0)
    assert isinstance(table, pd.DataFrame)


def test_rerank_comparison_is_skipped_without_frontier(tmp_path):
    opts = {"out": tmp_path, "rerank": tmp_path}
    assert m.reranked(opts, None, None, None, {}) is None
    assert "Pendiente" in "\n".join(m.rerank_lines(None))
