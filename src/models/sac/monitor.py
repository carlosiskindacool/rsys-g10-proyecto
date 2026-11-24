"""SAC diagnostics with explicit actor/critic names and phase-separated windows."""
import numpy as np
import torch

from ..sqn.monitor import grad_norms, loss_probe, q_stats


class SACMonitor:
    def __init__(self, every=25, probe_every=50):
        if every < 1 or probe_every < 1:
            raise ValueError("every and probe_every must be >= 1")
        self.every, self.probe_every = every, probe_every
        self.records, self.probes, self.window = [], [], []
        self.t, self.last = 0, None

    def before_backward(self, model, step_loss, epoch, step):
        if (self.t + 1) % self.probe_every == 0:
            ga, gq, cos = loss_probe(model, step_loss.terms)
            self.probes.append({"epoch": epoch, "step": step, "update": self.t + 1,
                                "phase": step_loss.phase, "grad_actor": ga, "grad_TD": gq, "cos": cos})

    def after_backward(self, model, step_loss, epoch, step):
        phase = step_loss.phase
        if self.window and phase != self.last["phase"]:
            self._flush()
        self.t += 1
        aux = step_loss.aux
        q, w = torch.stack([aux["q_sa"], aux["weights"]]).detach().float().cpu().numpy()
        actor, td_weighted, ce, td = torch.stack([*step_loss.terms, step_loss.ce, step_loss.td]).detach().float().cpu().tolist()
        row = {**grad_norms(model), **q_stats(aux), "L_CE": ce, "L_actor": actor,
               "L_TD": td, "L_TD_weighted": td_weighted, "loss": actor + td_weighted,
               "q_negative_fraction": float((q < 0).mean()), "weight_mean": float(w.mean()),
               "weight_min": float(w.min()), "weight_max": float(w.max()),
               "weight_p99_abs": float(np.quantile(np.abs(w), .99)),
               "weight_negative_fraction": float((w < 0).mean())}
        self.window.append(row)
        self.last = {"epoch": epoch, "step": step, "update": self.t, "phase": phase}
        if len(self.window) >= self.every:
            self._flush()

    def _flush(self):
        if not self.window:
            return
        out = {**self.last, "steps": len(self.window), "first_update": self.t - len(self.window) + 1}
        for key in self.window[0]:
            vals = np.asarray([r[key] for r in self.window], dtype=float)
            vals = vals[np.isfinite(vals)]
            if not len(vals): out[key] = None
            elif key == "weight_min": out[key] = float(vals.min())
            elif key in ("weight_max", "q_sa_max"): out[key] = float(vals.max())
            else: out[key] = float(vals.mean())
        self.records.append(out)
        self.window = []

    def result(self):
        self._flush()  # retain the final partial window; never mix the two phases
        return {"every": self.every, "probe_every": self.probe_every,
                "aggregation": "mean of per-step statistics; p99 is mean of batch p99; extrema retain min/max",
                "records": self.records, "probes": self.probes}
