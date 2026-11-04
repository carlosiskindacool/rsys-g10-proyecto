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


def td_terms(q, action, reward, q_next_online, q_next_target, done, gamma, next_exclude=None):
    """(Q(s_t, a_t), objetivo y, Q_target(s_{t+1}, a*), max_i Q_online(s_{t+1}, i)), todos (B,).

    Double Q-learning: `q_next_online` elige a* (fuera de `next_exclude`) y `q_next_target` lo evalúa. Solo
    Q(s_t, a_t) lleva gradiente. Los dos últimos valen 0 en las filas terminales (no entran al objetivo).
    """
    q_sa = q.gather(1, action[:, None]).squeeze(1)
    with torch.no_grad():
        online = q_next_online if next_exclude is None else q_next_online.masked_fill(next_exclude, float("-inf"))
        best = online.argmax(1, keepdim=True)
        live = (~done).to(q.dtype)
        q_next = q_next_target.gather(1, best).squeeze(1) * live
        online_max = online.gather(1, best).squeeze(1) * live
        y = reward.to(q.dtype) + gamma * q_next
    return q_sa, y, q_next, online_max


def td_loss(q, action, reward, q_next_online, q_next_target, done, gamma, next_exclude=None):
    """Error TD cuadrático medio (Double Q-learning). `q`, `q_next_*` (B, n_items); el resto (B,).

    `q_next_online` elige la acción a*, `q_next_target` la evalúa. Solo `q` recibe gradiente.
    """
    q_sa, y, *_ = td_terms(q, action, reward, q_next_online, q_next_target, done, gamma, next_exclude)
    return torch.nn.functional.mse_loss(q_sa, y)


def sqn_step_terms(model, target, batch, gamma):
    """(L_s, L_Q, aux) de un batch de `TransitionLoader` + `reward`. `target` es la copia congelada del SQN.

    `aux` (sin gradiente, para la instrumentación de F6.4): `q_sa`, `y`, `q_next` (Q_target(s_{t+1}, a*)),
    `online_max` (max Q_online(s_{t+1}, ·) fuera de lo escuchado) y `done`, todos (B,).
    """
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
    q_sa, y, q_next, online_max = td_terms(q, batch["target"], batch["reward"], q_next_online, q_next_target,
                                           batch["done"], gamma, batch["next_exclude"])
    l_q = torch.nn.functional.mse_loss(q_sa, y)
    aux = {"q_sa": q_sa.detach(), "y": y, "q_next": q_next, "online_max": online_max, "done": batch["done"],
           "reward": batch["reward"]}
    return l_s, l_q, aux


def sqn_step_loss(model, target, batch, gamma):
    """L = L_s + L_Q para un batch de `TransitionLoader` + `reward`. `target` es la copia congelada del SQN."""
    l_s, l_q, _ = sqn_step_terms(model, target, batch, gamma)
    return l_s + l_q


class SQNStep:
    """`step_loss` para `train_loop`: `SQNStep(model, gamma, every)`; la red target se copia de la online
    cada `every` llamadas (antes de ese momento usa la copia del inicio).

    Tras cada llamada deja `terms = (L_s, L_Q)` (con grafo) y `aux` (sin gradiente) del último paso: los lee
    `StabilityMonitor` (F6.4). No cambian la pérdida ni el entrenamiento.
    """

    def __init__(self, online, gamma, every):
        self.target, self.gamma, self.every, self.n = copy.deepcopy(online), gamma, every, 0
        self.target.eval().requires_grad_(False)    # sin dropout ni gradiente: es solo el objetivo
        self.terms, self.aux = None, None

    def __call__(self, model, batch):
        self.n += 1
        if self.n % self.every == 0:
            self.target.load_state_dict(model.state_dict())
        l_s, l_q, self.aux = sqn_step_terms(model, self.target, batch, self.gamma)
        self.terms = (l_s, l_q)
        return l_s + l_q
