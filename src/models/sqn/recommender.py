"""SQNRecommender: el adaptador de SASRec con modelo SQN y la pérdida L_s + L_Q (F6.2/F6.3).

Recomienda con la cabeza supervisada, así que `evaluate`, `save_run` y los reportes son los de SASRec. Solo
cambian el modelo (`SQN`), el loader (`RewardLoader`) y el paso (`SQNStep`):

    d = load_temporal_dataset("val")
    m = SQNRecommender(train=train_config(d.cfg), run_dir=run_dir).fit(d)   # γ, recompensa y target_every: config
"""
from functools import partial

from ...data.config import load_config
from ..sequential.recommender import SASRecRecommender
from .data import RewardLoader
from .loss import SQNStep
from .model import SQN


class SQNRecommender(SASRecRecommender):
    name = "SQN"
    model_cls = SQN
    loss_name = "sqn_next_item_cross_entropy+td"

    def __init__(self, *args, gamma=None, target_every=None, reward=None, **kw):
        super().__init__(*args, **kw)
        c = load_config()["sequential"]["sqn"]
        self.gamma = c["gamma"] if gamma is None else gamma
        self.target_every = c["target_every"] if target_every is None else target_every
        self.reward = c["reward"] if reward is None else reward
        self.train_extra = {"gamma": self.gamma, "target_every": self.target_every, "reward": self.reward}

    @property
    def label(self):
        return (f"SQN(W={self.window}, d={self.arch['d']}, L={self.arch['layers']}, "
                f"H={self.arch['heads']}, γ={self.gamma})")

    def training_setup(self):
        loader = partial(RewardLoader, discover=self.reward["discover"], relisten=self.reward["relisten"])
        return SQNStep(self.model, self.gamma, self.target_every), loader
