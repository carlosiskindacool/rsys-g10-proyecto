"""Recompensa provisoria de SQN (F6.3 fija los valores definitivos) y el loader que la agrega al batch."""
import numpy as np
import torch

from ..sequential.data import TransitionLoader


def reward_from_relistens(relistens, discover, relisten):
    """r_t (B,): `discover` si el ítem se descubrió y no volvió a escucharse en train, `relisten` si sí."""
    return torch.where(relistens > 0, torch.tensor(relisten), torch.tensor(discover))


class RewardLoader(TransitionLoader):
    """`TransitionLoader` + `reward` (B,) float32 a partir de `relistens` (ADR-002).

    `placebo_seed` (F6.4.1, solo para validar): permuta las re-escuchas entre todas las transiciones con esa
    semilla. La recompensa conserva exactamente su distribución (misma media y varianza) pero deja de tener
    relación con el ítem, el usuario o la popularidad: separa el efecto del CONTENIDO de la recompensa del de
    agregar una L_Q de la misma escala. No usar para entrenar modelos que se reporten como SQN.
    """

    def __init__(self, *args, discover=1.0, relisten=5.0, placebo_seed=None, **kw):
        super().__init__(*args, **kw)
        self.discover, self.relisten, self.placebo_seed = discover, relisten, placebo_seed
        if placebo_seed is not None:
            self.rel = np.random.default_rng(placebo_seed).permutation(self.rel)

    def _batch(self, sel):
        b = super()._batch(sel)
        b["reward"] = reward_from_relistens(b["relistens"], self.discover, self.relisten).float()
        return b
