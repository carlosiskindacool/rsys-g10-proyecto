"""Recompensa provisoria de SQN (F6.3 fija los valores definitivos) y el loader que la agrega al batch."""
import torch

from ..sequential.data import TransitionLoader


def reward_from_relistens(relistens, discover, relisten):
    """r_t (B,): `discover` si el ítem se descubrió y no volvió a escucharse en train, `relisten` si sí."""
    return torch.where(relistens > 0, torch.tensor(relisten), torch.tensor(discover))


class RewardLoader(TransitionLoader):
    """`TransitionLoader` + `reward` (B,) float32 a partir de `relistens` (ADR-002)."""

    def __init__(self, *args, discover=1.0, relisten=5.0, **kw):
        super().__init__(*args, **kw)
        self.discover, self.relisten = discover, relisten

    def _batch(self, sel):
        b = super()._batch(sel)
        b["reward"] = reward_from_relistens(b["relistens"], self.discover, self.relisten).float()
        return b
