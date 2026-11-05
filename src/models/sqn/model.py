"""SQN (Xin et al., 2020): SASRec + cabezal Q.

El codificador y la cabeza supervisada son los de SASRec (`sequential/sasrec.py`); se agrega una capa
lineal `q_head: d -> n_items` que da Q(s_t, a) para cada ítem a partir del MISMO estado latente `h_t`:

    score(i | s_t) = h_t · e_i            cabeza supervisada (L_s); es la que recomienda
    Q(s_t, i)      = W_q h_t + b_q        cabeza Q (L_Q)

`forward` y `recommend` heredan de SASRec y usan solo la cabeza supervisada: el SQN recomienda como el
baseline y se evalúa con el mismo `SASRecRecommender`/`evaluate`. La cabeza Q solo interviene en el
entrenamiento (`loss.py`), donde sus gradientes llegan al codificador compartido.
"""
import copy

import torch.nn as nn

from ..sequential.sasrec import SASRec


class SQN(SASRec):
    name = "SQN"

    def __init__(self, n_items, max_len=50, d=64, heads=2, layers=2, dropout=0.2):
        super().__init__(n_items, max_len, d, heads, layers, dropout)
        self.q_head = nn.Linear(d, n_items)
        self._init(self.q_head)

    @property
    def label(self):
        return f"SQN(W={self.max_len}, d={self.d}, L={len(self.blocks)})"

    def q_values(self, seq):
        """Q(s_t, ·) para cada ítem del catálogo. (B, n_items). Sin ocultar nada: quien llama enmascara."""
        return self.q_head(self.state(seq))

    def heads(self, seq, exclude=None):
        """(scores supervisados, Q) con una sola pasada del codificador. Ambos (B, n_items).

        `exclude` solo se aplica a los scores (el softmax de L_s oculta lo ya escuchado); Q sale completo.
        """
        h = self.state(seq)
        scores = self.item_scores(h)
        if exclude is not None:
            scores = scores.masked_fill(exclude, float("-inf"))
        return scores, self.q_head(h)


class DoubleSQN(nn.Module):
    """Dos SQN que aprenden por separado para el Double Q de Xin et al. (2020, Algoritmo 1; `SwapStep`).

    `b` arranca como copia de `a` ("Q′ y G′ como copias de G y Q"); después cada una aprende en los pasos que le
    toca. Recomienda y se evalúa con `a` (el paper no dice cuál usa); el resto de atributos y métodos
    (`recommend`, `heads`, `q_values`, ...) son los de `a`, así que el adaptador y la evaluación no cambian.
    """
    name = "SQN"

    def __init__(self, n_items, max_len=50, d=64, heads=2, layers=2, dropout=0.2):
        super().__init__()
        self.a = SQN(n_items, max_len, d, heads, layers, dropout)
        self.b = copy.deepcopy(self.a)

    def forward(self, *args, **kw):
        return self.a(*args, **kw)

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("a"), name)


def sqn_from_config(cfg, n_items, **overrides):
    """SQN con la configuración elegida en F5.3 (`sequential.selected`)."""
    s = {k: cfg["sequential"]["selected"][k] for k in ("window", "d", "heads", "layers", "dropout")}
    s.update(overrides)
    return SQN(n_items, max_len=s["window"], d=s["d"], heads=s["heads"], layers=s["layers"], dropout=s["dropout"])
