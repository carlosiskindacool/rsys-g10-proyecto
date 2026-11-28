"""Recompensa de relevancia y penalización opcional por popularidad del ítem (ADR-015)."""
import numpy as np
import torch

from ..sequential.data import TransitionLoader
from .profile_reward import penalty, validate_profile_reward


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

    def __init__(self, *args, discover=1.0, relisten=5.0, placebo_seed=None,
                 profile_reward=None, train_data=None, **kw):
        super().__init__(*args, **kw)
        self.discover, self.relisten, self.placebo_seed = discover, relisten, placebo_seed
        self.alpha = 0.
        if profile_reward is not None:
            validate_profile_reward(profile_reward)
            if placebo_seed is not None or (discover, relisten) != (1., 2.):
                raise ValueError("mitigation requires unpermuted B=(1,2)")
            self.alpha = profile_reward["alpha"]
            self.candidate = profile_reward["candidate"]
            if self.alpha:
                # Index explicitly: parquet row order and sampled store rows are not global IDs.
                if train_data is None:
                    raise ValueError("positive alpha requires train popularity and profiles")
                items = train_data.items.set_index("item_idx")
                if not items.index.is_unique:
                    raise ValueError("duplicate item_idx in train popularity")
                self.popularity = items.loc[np.arange(self.store.n_items), "popularity"].to_numpy(float)
                if not np.isfinite(self.popularity).all() or (self.popularity < 0).any():
                    raise ValueError("invalid item train popularity")
                profiles = train_data.user_profiles.set_index("user_idx")
                if not profiles.index.is_unique:
                    raise ValueError("duplicate user_idx in train profiles")
                self.medians = profiles.median_pop.reindex(self.store.users).to_numpy(float)
        if placebo_seed is not None:
            self.rel = np.random.default_rng(placebo_seed).permutation(self.rel)

    def _batch(self, sel):
        b = super()._batch(sel)
        b["reward"] = reward_from_relistens(b["relistens"], self.discover, self.relisten).float()
        if self.alpha:
            rows = self.rows[sel]
            targets = self.store.items[self.store.offset[rows] + self.pos[sel]]
            cost, valid = penalty(self.popularity[targets], self.medians[rows], self.candidate)
            b["profile_valid"] = self._tensor(valid)
            b["popularity_cost"] = self._tensor(cost.astype(np.float32))
            b["reward"] = b["reward"] - self.alpha * b["popularity_cost"]
        return b
