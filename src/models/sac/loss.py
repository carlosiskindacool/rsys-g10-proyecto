"""Self-Supervised Actor-Critic of Xin; shared SQN heads, weighted CE + TD.

The critic weight is detached, per example, before averaging. TD keeps its graph.
No entropy objective, reward shift, clipping or weight normalization is applied.
"""
from pathlib import Path
import math

import torch

from ..sqn.loss import SwapStep, sqn_step_terms


def actor_loss(ce, q, negative_q="allow"):
    """Raw-Q weighted CE. ``error`` rejects negative weights instead of transforming them."""
    if negative_q not in ("allow", "error"):
        raise ValueError("negative_q must be allow or error")
    if ce.ndim != 1 or q.shape != ce.shape or ce.numel() == 0:
        raise ValueError("CE and Q must be nonempty per-example vectors of the same shape")
    weights = q.detach()
    if negative_q == "error" and (weights < 0).any():
        raise ValueError("negative Q weights in SAC; no implicit clipping or shifting is applied")
    return (weights * ce).mean()


class SACStep(SwapStep):
    """Alternating Double Q, with exactly N completed SQN optimizer updates first.

    ``after_optimizer_step`` commits counters and saves warmup weights; train_loop
    invokes it only after a successful optimizer step. A failed/nonfinite attempt
    therefore cannot be counted as a completed update.
    """
    def __init__(self, gamma, warmup_updates, seed=0, topk=None, negative_q="allow", td_weight=1.0):
        if isinstance(warmup_updates, bool) or not isinstance(warmup_updates, int) or warmup_updates < 0:
            raise ValueError("warmup_updates must be an integer >= 0")
        if not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError("gamma must be finite and in [0, 1]")
        if not math.isfinite(td_weight) or td_weight <= 0:
            raise ValueError("td_weight must be finite and positive: the critic must keep learning")
        if negative_q not in ("allow", "error"):
            raise ValueError("negative_q must be allow or error")
        super().__init__(gamma, seed=seed, topk=topk)
        self.warmup_updates, self.negative_q, self.td_weight = warmup_updates, negative_q, td_weight
        self.completed_updates = 0
        self.counts = {phase: {net: 0 for net in ("a", "b")} for phase in ("sqn", "sac")}
        self.phase, self.pending = None, False
        self.ce, self.td = None, None

    def __call__(self, model, batch):
        if self.pending:
            raise RuntimeError("confirm the previous optimizer update with after_optimizer_step first")
        self.phase = "sqn" if self.completed_updates < self.warmup_updates else "sac"
        self.learner = "a" if self.rng.random() < 0.5 else "b"
        learner, other = (model.a, model.b) if self.learner == "a" else (model.b, model.a)
        was = other.training
        other.eval()
        try:
            ce, self.td, aux = sqn_step_terms(learner, other, batch, self.gamma, self.topk,
                                             ce_reduction="none" if self.phase == "sac" else "mean")
        finally:
            other.train(was)
        self.ce = ce if ce.ndim == 0 else ce.mean()
        weights = aux["q_sa"] if self.phase == "sac" else torch.ones_like(aux["q_sa"])
        actor = actor_loss(ce, weights, self.negative_q) if self.phase == "sac" else self.ce
        self.terms = (actor, self.td_weight * self.td)
        self.aux = {**aux, "weights": weights.detach()}
        self.pending = True
        return self.terms[0] + self.terms[1]

    def after_optimizer_step(self, model, run_dir=None):
        if not self.pending:
            raise RuntimeError("no pending SAC optimizer update")
        self.completed_updates += 1
        self.counts[self.phase][self.learner] += 1
        self.pending = False
        if self.completed_updates == self.warmup_updates and run_dir is not None:
            path = Path(run_dir)
            path.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), path / "warmup.pt")

    def training_state(self):
        return {"completed_updates": self.completed_updates, "warmup_updates": self.warmup_updates,
                "last_phase": self.phase, "next_phase": "sqn" if self.completed_updates < self.warmup_updates else "sac",
                "updates_by_phase_and_network": {k: dict(v) for k, v in self.counts.items()},
                "weighted_updates": sum(self.counts["sac"].values())}
