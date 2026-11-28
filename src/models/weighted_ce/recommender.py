"""WeightedCERecommender: SASRec con CE ponderada por recompensa inmediata (F10.10, #127).

Mismo modelo (`SASRec`, sin cabeza Q), mismos datos, presupuesto (`sequential.train`) y evaluación que
SASRec. Cambian solo el loader, que agrega `reward` con el `RewardLoader` de SQN (B o una candidata de
ADR-015 tal cual), y el paso (`WeightedCEStep`). Recomienda con la cabeza de ranking de SASRec.

    d = load_temporal_dataset("val")
    m = WeightedCERecommender(train=train_config(d.cfg), reward=spec, run_dir=run_dir).fit(d)
"""
import json
from functools import partial
from pathlib import Path

import yaml

from ...data.config import ROOT, load_config
from ..sequential.recommender import SASRecRecommender
from ..sequential.sasrec import SASRec
from ..sqn.data import RewardLoader
from ..sqn.profile_reward import validate_profile_reward
from .loss import WeightedCEStep, validate_weighting

DEFAULT_CONFIG = ROOT / "config/weighted_ce.yaml"


def load_weighted_ce_config(path=None):
    spec = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    validate_weighting(spec["weighting"])
    return spec


def validate_reward(reward):
    """B ({discover, relisten}) o una recompensa de perfil completa de ADR-015."""
    if any(k in reward for k in ("candidate", "alpha", "version")):
        validate_profile_reward(reward)
        return True
    if set(reward) != {"discover", "relisten"}:
        raise ValueError("reward must be B {discover, relisten} or a full profile reward")
    return False


class WeightedCERecommender(SASRecRecommender):
    name = "WeightedCE"
    model_cls = SASRec
    loss_name = "reward_weighted_next_item_cross_entropy"

    def __init__(self, *args, reward=None, weighting=None, **kw):
        super().__init__(*args, **kw)
        self.reward = dict(load_config()["sequential"]["sqn"]["reward"] if reward is None else reward)
        self.profile_reward = validate_reward(self.reward)
        self.weighting = validate_weighting(load_weighted_ce_config()["weighting"] if weighting is None
                                            else weighting)
        self.train_extra = {"reward": self.reward, "weighting": self.weighting,
                            "q_head": False, "td": False}
        self.step = None

    @property
    def label(self):
        return (f"WeightedCE(W={self.window}, d={self.arch['d']}, L={self.arch['layers']}, "
                f"H={self.arch['heads']})")

    @classmethod
    def from_run(cls, run_dir, **kw):
        t = json.loads((Path(run_dir) / "config.json").read_text())["train"]
        kw.setdefault("reward", t["reward"])
        kw.setdefault("weighting", t["weighting"])
        return super().from_run(run_dir, **kw)

    def training_setup(self):
        loader = partial(RewardLoader, discover=self.reward["discover"], relisten=self.reward["relisten"],
                         profile_reward=self.reward if self.profile_reward else None,
                         train_data=getattr(self, "data", None))
        self.step = WeightedCEStep(self.weighting)
        return self.step, loader
