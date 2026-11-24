"""GRU-CE adapter reusing the temporal loader, trainer and evaluation of SASRec."""
import json
from pathlib import Path
import yaml

from ...data.config import ROOT
from ..sequential.recommender import SASRecRecommender
from ..sequential.train import CKPT, train_config
from .model import GRUCE


def load_gru_config(path=None):
    path = Path(path) if path is not None else ROOT / "config/gru_ce.yaml"
    return yaml.safe_load(path.read_text())


def gru_train_config(cfg, spec=None, **overrides):
    spec = spec or load_gru_config()
    return train_config(cfg, **{**spec["train"], **overrides})


class GRUCERecommender(SASRecRecommender):
    name = "GRU_CE"
    model_cls = GRUCE
    loss_name = "next_item_cross_entropy"

    def __init__(self, window=None, d=None, layers=None, dropout=None, **kw):
        spec = load_gru_config()["model"]
        super().__init__(window=spec["window"] if window is None else window,
                         d=spec["d"] if d is None else d,
                         layers=spec["layers"] if layers is None else layers,
                         dropout=spec["dropout"] if dropout is None else dropout,
                         heads=1, **kw)
        del self.arch["heads"]

    @property
    def label(self):
        return f"GRU-CE(W={self.window}, d={self.arch['d']}, L={self.arch['layers']})"

    @property
    def train_extra(self):
        return {"gru_variant": "windowed_embedded_untied_output",
                "hidden_reset": "each_window", "negative_sampling": "none_full_catalog",
                "n_parameters": sum(p.numel() for p in self.model.parameters())}

    @classmethod
    def from_run(cls, run_dir, **kw):
        run_dir = Path(run_dir)
        conf = json.loads((run_dir / "config.json").read_text())
        if conf["model"] != cls.name:
            raise ValueError("checkpoint is not a GRU_CE run")
        a = conf["arch"]
        return cls(window=a["window"], d=a["d"], layers=a["layers"], dropout=a["dropout"],
                   checkpoint=run_dir / CKPT, **kw)

    def fit(self, data):
        if self.checkpoint is None and self.train is None:
            raise ValueError("GRU-CE requires a training configuration or checkpoint")
        return super().fit(data)
