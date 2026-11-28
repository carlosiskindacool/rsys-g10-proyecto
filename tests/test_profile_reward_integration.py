from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.models.sac.recommender import SACRecommender
from src.models.sequential.data import SequenceStore
from src.models.sqn.profile_reward import CANDIDATES, VERSION
from src.models.sqn.recommender import SQNRecommender


@pytest.mark.parametrize("candidate", CANDIDATES)
@pytest.mark.parametrize("alpha", [0., .25])
def test_sqn_and_sac_consume_same_train_reward(candidate, alpha):
    # Same target track, sparse user IDs and shuffled profile/item tables.
    store = SequenceStore(np.array([4, 9, 21]), np.array([0, 1, 1, 2, 1, 2, 1]),
                          np.array([1, 1, 0, 1, 1, 1, 1], bool), np.array([0, 3, 5, 7]),
                          np.array([3, 2, 2]), np.array([3, 2, 2]), 3)
    data = SimpleNamespace(items=pd.DataFrame({"item_idx": [2, 0, 1], "popularity": [300, 50, 100]}),
                           user_profiles=pd.DataFrame({"user_idx": [9, 4], "median_pop": [200, 100]}))
    reward = dict(candidate=candidate, alpha=alpha, version=VERSION, discover=1., relisten=2.)
    baseline = SQNRecommender()
    _, loader = baseline.training_setup()
    original = next(iter(loader(store, 2, 3, shuffle=False)))
    for cls in [SQNRecommender, SACRecommender]:
        rec = cls(reward=reward)
        rec.data = data
        _, loader = rec.training_setup()
        b = next(iter(loader(store, 2, 3, shuffle=False)))
        for key in original.keys() - {"reward"}:
            assert torch.equal(b[key], original[key])
        if alpha == 0:
            assert torch.equal(b["reward"], original["reward"])
        else:
            cost = .5 if candidate == "relative_clipped" else 1/3
            torch.testing.assert_close(b["reward"], torch.tensor([2., 1.-alpha*cost, 1.]))
            assert b["profile_valid"].tolist() == [True, True, False]
        assert rec.train_extra["reward"] == reward


@pytest.mark.parametrize("override", [dict(alpha=-1), dict(alpha=float("nan")), dict(version="unknown"),
                                      dict(candidate="unknown"), dict(relisten=5), dict(placebo_seed=42)])
def test_reject_invalid_profile_experiment(override):
    reward = dict(candidate="relative_clipped", alpha=.1, version=VERSION, discover=1., relisten=2.)
    with pytest.raises(ValueError):
        SQNRecommender(reward={**reward, **override})
