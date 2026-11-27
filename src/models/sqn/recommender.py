"""SQNRecommender: el adaptador de SASRec con modelo SQN y la pérdida L_s + L_Q (F6.2/F6.3).

Recomienda con la cabeza supervisada, así que `evaluate`, `save_run` y los reportes son los de SASRec. Solo
cambian el modelo, el loader (`RewardLoader`) y el paso. Por defecto (ADR-008), el modelo es `DoubleSQN` y el paso
`SwapStep` (Xin et al. 2020, Algoritmo 1). Con `double_q="target"` son `SQN` y `SQNStep`, la copia sincronizada
de F6.2:

    d = load_temporal_dataset("val")
    m = SQNRecommender(train=sqn_train_config(d.cfg), run_dir=run_dir).fit(d)   # γ, recompensa, objetivo TD: config
"""
import json
from functools import partial
from pathlib import Path

from ...data.config import load_config
from ..sequential.recommender import SASRecRecommender
from ..sequential.train import train_config
from .data import RewardLoader
from .profile_reward import validate_profile_reward
from .loss import SQNStep, SwapStep
from .monitor import StabilityMonitor
from .model import SQN, DoubleSQN

_CFG = object()                 # "tomar de config": permite pasar next_topk=None explícito
DOUBLE_Q = ("target", "swap")


def sqn_train_config(cfg, **overrides):
    """`train_config` con lo propio de SQN encima (`sequential.sqn.train`).

    ADR-008: con el Double Q del paper, cada red recibe la mitad de las actualizaciones, así que SQN usa el doble
    de épocas y de paciencia que SASRec."""
    return train_config(cfg, **{**cfg["sequential"]["sqn"].get("train", {}), **overrides})


class SQNRecommender(SASRecRecommender):
    name = "SQN"
    model_cls = SQN
    loss_name = "sqn_next_item_cross_entropy+td"

    def __init__(self, *args, gamma=None, target_every=None, reward=None, monitor=None, double_q=None,
                 next_topk=_CFG, **kw):
        super().__init__(*args, **kw)
        c = load_config()["sequential"]["sqn"]
        self.gamma = c["gamma"] if gamma is None else gamma
        self.target_every = c["target_every"] if target_every is None else target_every
        self.reward = c["reward"] if reward is None else reward
        self.profile_reward = any(k in self.reward for k in ("candidate", "alpha", "version"))
        if self.profile_reward:
            validate_profile_reward(self.reward)
        self.double_q = c.get("double_q", "target") if double_q is None else double_q
        self.next_topk = c.get("next_topk") if next_topk is _CFG else next_topk
        if self.double_q not in DOUBLE_Q:
            raise ValueError(f"double_q debe ser uno de {DOUBLE_Q}, no {self.double_q!r}")
        if self.next_topk is not None and self.next_topk < 1:
            raise ValueError("next_topk debe ser >= 1 o None")
        self.train_extra = {"gamma": self.gamma, "target_every": self.target_every, "reward": self.reward}
        # variantes del objetivo TD: solo entran a la identidad si no son las de F6.2 (las corridas previas se
        # siguen reutilizando). Con "swap", target_every no se usa.
        if self.double_q != "target":
            self.train_extra["double_q"] = self.double_q
        if self.next_topk is not None:
            self.train_extra["next_topk"] = self.next_topk
        self.model_cls = DoubleSQN if self.double_q == "swap" else SQN
        # F6.4: instrumentación por paso (no cambia el entrenamiento, por eso no entra en `train_extra`)
        self.monitor_cfg = c["monitor"] if monitor is None else monitor

    @property
    def label(self):
        return (f"SQN(W={self.window}, d={self.arch['d']}, L={self.arch['layers']}, "
                f"H={self.arch['heads']}, γ={self.gamma})")

    @classmethod
    def from_run(cls, run_dir, **kw):
        """Como el de SASRec, con la clase del modelo de la corrida (`DoubleSQN` si se entrenó con "swap")."""
        t = json.loads((Path(run_dir) / "config.json").read_text())["train"]
        kw.setdefault("double_q", t.get("double_q", "target"))
        for key in ("gamma", "reward", "next_topk"):
            if key in t:
                kw.setdefault(key, t[key])
        if "target_every" in t:
            kw.setdefault("target_every", t["target_every"])
        return super().from_run(run_dir, **kw)

    def fit(self, data):
        if self.profile_reward and self.checkpoint is None and self.train is not None and self.run_dir:
            path = Path(self.run_dir)
            if path.exists() and any(path.iterdir()):
                raise ValueError("profile reward requires an empty run directory")
        return super().fit(data)

    def training_setup(self):
        loader = partial(RewardLoader, discover=self.reward["discover"], relisten=self.reward["relisten"],
                         placebo_seed=self.reward.get("placebo_seed"),
                         profile_reward=self.reward if self.profile_reward else None,
                         train_data=getattr(self, "data", None))
        if self.double_q == "swap":
            return SwapStep(self.gamma, seed=self.seed, topk=self.next_topk), loader
        return SQNStep(self.model, self.gamma, self.target_every, topk=self.next_topk), loader

    def make_monitor(self):
        m = self.monitor_cfg
        if not m or not m.get("enabled", True):
            return None
        return StabilityMonitor(every=m["every"], probe_every=m["probe_every"])
