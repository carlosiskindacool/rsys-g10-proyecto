"""SAC variant; SQN remains independently available with unchanged default behavior."""
import json
from pathlib import Path

import yaml

from ...data.config import ROOT
from ..sequential.train import CKPT
from ..sqn.recommender import SQNRecommender, sqn_train_config
from .loss import SACStep
from .monitor import SACMonitor


def load_sac_config(path=None):
    return yaml.safe_load((Path(path) if path else ROOT / "config/sac.yaml").read_text())


def sac_train_config(cfg, spec=None, **overrides):
    spec = spec or load_sac_config()
    return sqn_train_config(cfg, **{**spec.get("train", {}), **overrides})


class SACRecommender(SQNRecommender):
    name = "SAC"
    loss_name = "xin_sac_raw_q_weighted_ce+td"

    def __init__(self, *args, warmup_updates=None, negative_q=None, td_weight=None, **kw):
        spec = load_sac_config()["sac"]
        warmup_updates = spec["warmup_updates"] if warmup_updates is None else warmup_updates
        negative_q = spec["negative_q"] if negative_q is None else negative_q
        td_weight = spec["td_weight"] if td_weight is None else td_weight
        kw.setdefault("double_q", "swap")
        super().__init__(*args, **kw)
        if self.double_q != "swap":
            raise ValueError("SAC of Xin uses alternating Double Q (double_q=swap)")
        # Validate even when reconstructing a model only for inference.
        SACStep(self.gamma, warmup_updates, negative_q=negative_q, td_weight=td_weight)
        self.warmup_updates, self.negative_q, self.td_weight = warmup_updates, negative_q, td_weight
        if self.train is not None:
            self.train = dict(self.train)
            start = self.train.setdefault("selection_start_update", warmup_updates + 1)
            if start < warmup_updates + 1:
                raise ValueError("SAC checkpoint selection must start after at least one weighted update")
        self.train_extra.update(training_mode="xin_sac", warmup_updates=warmup_updates,
                                q_weight_mode="raw", negative_q=negative_q, td_weight=td_weight,
                                td_reduction="mean_squared_error", optimizer_transition="preserve",
                                inference_head="supervised_a", exact_resume=False)
        self.sac_step = None

    @property
    def label(self):
        return (f"SAC-Xin(W={self.window}, d={self.arch['d']}, L={self.arch['layers']}, "
                f"gamma={self.gamma}, warmup={self.warmup_updates})")

    def training_setup(self):
        _, loader = super().training_setup()  # reuse the same reward/transition interface as SQN
        self.sac_step = SACStep(self.gamma, self.warmup_updates, seed=self.seed, topk=self.next_topk,
                                negative_q=self.negative_q, td_weight=self.td_weight)
        return self.sac_step, loader

    def make_monitor(self):
        m = self.monitor_cfg
        if not m or not m.get("enabled", True): return None
        return SACMonitor(every=m["every"], probe_every=m["probe_every"])

    @classmethod
    def from_run(cls, run_dir, **kw):
        run_dir = Path(run_dir)
        conf = json.loads((run_dir / "config.json").read_text())
        if conf["model"] != cls.name or conf["train"].get("training_mode") != "xin_sac":
            raise ValueError("not a SAC-Xin run")
        state = conf.get("checkpoint_training_state") or {}
        if not state.get("weighted_updates", 0) or not (run_dir / CKPT).exists():
            raise ValueError("run has no selected checkpoint trained in the SAC phase")
        t = conf["train"]
        for key in ("warmup_updates", "negative_q", "td_weight"):
            kw.setdefault(key, t[key])
        return super().from_run(run_dir, **kw)

    def fit(self, data):
        if self.checkpoint is None and self.train is None:
            raise ValueError("SAC requires a training configuration or a checkpoint")
        if self.checkpoint is None and self.run_dir is not None:
            path = Path(self.run_dir)
            if path.exists() and any(path.iterdir()):
                raise ValueError("SAC output directory must be empty; preserve existing model runs")
        return super().fit(data)
