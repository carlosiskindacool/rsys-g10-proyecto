"""F10.10 (#127) — CE por ejemplo ponderada por la recompensa inmediata, sin cabeza Q ni TD.

Especificación: docs/control_supervisado_ponderado.md. Para cada ejemplo b del batch:

    CE_b   = cross-entropy del ítem descubierto (mismo cálculo que SASRec, sin reducir)
    w_b    = g(r_b) >= 0                     g = "identity": w_b = r_b
    w~_b   = w_b / mean_b(w_b)               normalización "batch_mean": el peso medio del batch es 1
    L      = mean_b(w~_b * CE_b)             = sum(w_b * CE_b) / sum(w_b)

Contratos (sin transformaciones silenciosas):
- Los pesos se calculan solo con la recompensa del batch y no llevan gradiente.
- Pesos positivos constantes dan exactamente la CE media de SASRec (`next_item_loss`).
- Una recompensa negativa o no finita detiene el entrenamiento con ValueError (`negative: error`); no se
  recorta ni se desplaza. Con B=(1,2) y costo en [0,1], r >= 1 - alpha, así que alpha < 1 nunca la produce.
- Si todos los pesos del batch son cero, la normalización no está definida: ValueError (`zero_sum: error`).
- Alpha=0 deja la señal B (1 o 2): los pesos NO son constantes y la pérdida no es la CE base.
"""
import math

import torch
import torch.nn.functional as F

TRANSFORMS = ("identity",)
NORMALIZATIONS = ("batch_mean",)
NEGATIVE = ("error",)
ZERO_SUM = ("error",)


def validate_weighting(spec):
    """`spec` = {transform, normalization, negative, zero_sum}; rechaza claves o valores desconocidos."""
    expected = {"transform": TRANSFORMS, "normalization": NORMALIZATIONS, "negative": NEGATIVE,
                "zero_sum": ZERO_SUM}
    if not isinstance(spec, dict) or set(spec) != set(expected):
        raise ValueError(f"weighting must define exactly {sorted(expected)}")
    for key, allowed in expected.items():
        if spec[key] not in allowed:
            raise ValueError(f"weighting.{key} must be one of {allowed}, not {spec[key]!r}")
    return dict(spec)


def reward_weights(reward, transform="identity", negative="error"):
    """w = g(r) (B,), sin gradiente. Falla ante recompensas negativas o no finitas."""
    if transform not in TRANSFORMS or negative not in NEGATIVE:
        raise ValueError("unsupported weight transform or negative-reward policy")
    r = reward.detach().float()
    if r.ndim != 1 or r.numel() == 0:
        raise ValueError("reward must be a nonempty per-example vector")
    if not torch.isfinite(r).all():
        raise ValueError("non-finite reward; no implicit transformation is applied")
    if (r < 0).any():
        raise ValueError("negative reward in weighted CE; no implicit clipping or shifting is applied")
    return r


def normalize_weights(weights, normalization="batch_mean", zero_sum="error"):
    """w / mean(w): el peso medio del batch queda en 1. Suma cero -> ValueError."""
    if normalization not in NORMALIZATIONS or zero_sum not in ZERO_SUM:
        raise ValueError("unsupported weight normalization or zero-sum policy")
    total = weights.sum()
    if not total.item() > 0:
        raise ValueError("all weights in the batch are zero; weighted CE is undefined")
    return weights * (weights.numel() / total)


def weighted_ce(scores, target, reward, weighting):
    """(pérdida escalar, CE por ejemplo, pesos normalizados). La CE se pondera ANTES de promediar."""
    ce = F.cross_entropy(scores, target, reduction="none")
    if reward.shape != ce.shape:
        raise ValueError("reward and per-example CE must have the same shape")
    w = reward_weights(reward, weighting["transform"], weighting["negative"]).to(ce.dtype)
    w = normalize_weights(w, weighting["normalization"], weighting["zero_sum"])
    return (w * ce).mean(), ce, w


class WeightedCEStep:
    """`step_loss(model, batch)` de `train_loop`: SASRec con CE ponderada por `batch["reward"]`.

    Solo usa la cabeza de ranking (`model(seq, exclude)`); no hay cabeza Q, objetivo TD ni bootstrap.
    Guarda resúmenes de los pesos para `history.json -> epochs[].training_state`.
    """

    def __init__(self, weighting):
        self.weighting = validate_weighting(weighting)
        self.ce = self.weights = None
        self.stats = {"batches": 0, "raw_weight_min": math.inf, "raw_weight_max": -math.inf,
                      "normalized_weight_max": 0.0}

    def __call__(self, model, batch):
        scores = model(batch["seq"], batch["exclude"])
        loss, ce, w = weighted_ce(scores, batch["target"], batch["reward"], self.weighting)
        self.ce, self.weights = ce.detach(), w
        raw = batch["reward"].detach()
        self.stats["batches"] += 1
        self.stats["raw_weight_min"] = min(self.stats["raw_weight_min"], float(raw.min()))
        self.stats["raw_weight_max"] = max(self.stats["raw_weight_max"], float(raw.max()))
        self.stats["normalized_weight_max"] = max(self.stats["normalized_weight_max"], float(w.max()))
        return loss

    def training_state(self):
        return dict(self.stats)
