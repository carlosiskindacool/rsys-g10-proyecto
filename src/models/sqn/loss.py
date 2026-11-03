"""SQN — pérdida TD (L_Q) y paso de entrenamiento L = L_s + L_Q.

L_s es la cross-entropy de SASRec (`next_item_loss`, sin cambios). L_Q es el error TD de Double Q-learning
sobre la transición (s_t, a_t, r_t, s_{t+1}) que arma el `TransitionLoader` (F6.1):

    y   = r_t + γ · (1 - done) · Q_target(s_{t+1}, a*)
    a*  = argmax_{i ∉ next_exclude} Q_online(s_{t+1}, i)
    L_Q = mean( (Q_online(s_t, a_t) - y)² )

- El `max` se toma solo sobre ítems que el usuario no ha escuchado en s_{t+1} (ADR-002): `next_exclude`.
- Double Q: la red online elige a*, la red target lo evalúa. El objetivo `y` no lleva gradiente.
- En una transición terminal (`done`) no hay s_{t+1}: y = r_t.
- La recompensa `r_t` NO la define este módulo: el batch debe traer `reward` (B,). Sus valores se fijan en
  F6.3 (ADR-002); aquí solo se consume.

`SQNStep` es el `step_loss(model, batch)` que espera `train_loop` (F5.3): guarda la red target y un
contador interno para sincronizarla cada `every` pasos, así el bucle no necesita saber de SQN.
"""
import copy

import torch

from ..sequential.train import next_item_loss


def td_loss(q, action, reward, q_next_online, q_next_target, done, gamma, next_exclude=None):
    """Error TD cuadrático medio (Double Q-learning). `q`, `q_next_*` (B, n_items); el resto (B,).

    `q_next_online` elige la acción a*, `q_next_target` la evalúa. Solo `q` recibe gradiente.
    """
    q_sa = q.gather(1, action[:, None]).squeeze(1)
    with torch.no_grad():
        online = q_next_online if next_exclude is None else q_next_online.masked_fill(next_exclude, float("-inf"))
        best = online.argmax(1, keepdim=True)
        q_next = q_next_target.gather(1, best).squeeze(1)
        y = reward.to(q.dtype) + gamma * (~done).to(q.dtype) * q_next
    return torch.nn.functional.mse_loss(q_sa, y)


def sqn_step_loss(model, target, batch, gamma):
    """L = L_s + L_Q para un batch de `TransitionLoader` + `reward`. `target` es la copia congelada del SQN."""
    scores, q = model.heads(batch["seq"], batch["exclude"])
    l_s = next_item_loss(scores, batch["target"])
    with torch.no_grad():
        was = model.training
        model.eval()                                  # a* sin dropout (y MPS no admite dropout en SDPA sin grad)
        try:
            q_next_online = model.q_values(batch["next_seq"])
        finally:
            model.train(was)
        q_next_target = target.q_values(batch["next_seq"])
    l_q = td_loss(q, batch["target"], batch["reward"], q_next_online, q_next_target,
                  batch["done"], gamma, batch["next_exclude"])
    return l_s + l_q


class SQNStep:
    """`step_loss` para `train_loop`: `SQNStep(model, gamma, every)`; la red target se copia de la online
    cada `every` llamadas (antes de ese momento usa la copia del inicio)."""

    def __init__(self, online, gamma, every):
        self.target, self.gamma, self.every, self.n = copy.deepcopy(online), gamma, every, 0
        self.target.eval().requires_grad_(False)    # sin dropout ni gradiente: es solo el objetivo

    def __call__(self, model, batch):
        self.n += 1
        if self.n % self.every == 0:
            self.target.load_state_dict(model.state_dict())
        return sqn_step_loss(model, self.target, batch, self.gamma)
