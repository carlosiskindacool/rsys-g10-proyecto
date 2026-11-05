"""F6.4 — Instrumentación de estabilidad del entrenamiento: Q, error TD, gradientes y L_s / L_Q por paso.

`StabilityMonitor` se engancha a `train_loop` (F5.3) con dos llamadas por paso y no cambia el entrenamiento:
no consume números aleatorios, no toca `.grad` ni los pesos, y la pérdida que se optimiza es la misma.

    loss = step_loss(model, batch)
    monitor.before_backward(model, step_loss, epoch, step)   # sonda: gradiente de L_s y de L_Q por separado
    loss.backward()
    monitor.after_backward(model, step_loss, epoch, step)    # normas de .grad y estadísticas de Q / TD
    opt.step()

Qué registra (en `history.json -> monitor`, ver `result()`):

    records   cada `every` pasos, el promedio de esos pasos (los `*_max` son el máximo):
              L_s, L_Q                      las dos pérdidas por separado (su suma es la pérdida del bucle)
              q_sa_{mean,std,p99,max}       Q(s_t, a_t) de la acción tomada (p99 y max sobre |Q|)
              q_next_{mean,p99}             Q_target(s_{t+1}, a*): lo que bootstrapea el objetivo TD
              online_max_{mean,p99}         max Q_online(s_{t+1}, ·) fuera de lo escuchado (elige a*)
              double_q_gap                  online_max - q_next: cuánto sobreestima la online respecto de la target
              y_mean, reward_mean           objetivo TD y recompensa media del batch
              td_abs_mean, td_std           |Q(s_t, a_t) - y| y su desviación
              grad_{total,encoder,item_emb,q_head}   normas del gradiente total, por grupo de parámetros
    probes    cada `probe_every` pasos, sobre el cuerpo compartido del codificador (`probe_params`):
              grad_Ls, grad_LQ              norma del gradiente de cada pérdida por separado
              cos                           coseno entre ambos: < 0 = las pérdidas tiran el codificador en
                                            direcciones opuestas (L_Q compite con L_s)

`item_emb` se separa del resto del codificador porque es también la cabeza supervisada (pesos atados): su
gradiente de L_s es el de la capa de salida y taparía el del cuerpo. Con un `step_loss` sin `terms`/`aux`
(p. ej. SASRec) solo se registran las normas de gradiente. Las curvas salen de `src/report/sqn_stability.py`.
"""
import numpy as np
import torch

PROBE_PARAMS = ("blocks", "ln", "pos_emb")     # cuerpo del codificador compartido por las dos cabezas
MAX_KEYS = ("q_sa_max",)


def _part(name):
    """Componente del SQN al que pertenece un parámetro, también dentro de `DoubleSQN` (`a.blocks...`)."""
    parts = name.split(".")
    return parts[1] if parts[0] in ("a", "b") and len(parts) > 1 else parts[0]


def _group(name):
    top = _part(name)
    return top if top in ("q_head", "item_emb") else "encoder"


def _p99(x):
    return float(np.quantile(np.abs(x), 0.99)) if len(x) else float("nan")


def q_stats(aux, terms=None):
    """Estadísticas de un paso a partir de `aux` (tensores (B,) de `sqn_step_terms`). Una sola copia a CPU."""
    keys = ("q_sa", "y", "q_next", "online_max", "reward")
    v = torch.stack([aux[k].detach().float() for k in keys] + [aux["done"].float()]).cpu().numpy()
    q_sa, y, q_next, online_max, reward, done = v
    live = done < 0.5
    td = q_sa - y
    out = {"q_sa_mean": float(q_sa.mean()), "q_sa_std": float(q_sa.std()), "q_sa_p99": _p99(q_sa),
           "q_sa_max": float(np.abs(q_sa).max()),
           "q_next_mean": float(q_next[live].mean()) if live.any() else float("nan"),
           "q_next_p99": _p99(q_next[live]),
           "online_max_mean": float(online_max[live].mean()) if live.any() else float("nan"),
           "online_max_p99": _p99(online_max[live]),
           "double_q_gap": float((online_max - q_next)[live].mean()) if live.any() else float("nan"),
           "y_mean": float(y.mean()), "reward_mean": float(reward.mean()),
           "td_abs_mean": float(np.abs(td).mean()), "td_std": float(td.std())}
    if terms is not None:
        ls, lq = torch.stack([t.detach().float() for t in terms]).cpu().tolist()
        out.update(L_s=ls, L_Q=lq)
    return out


def grad_norms(model):
    """Normas L2 de `.grad` total y por grupo (`encoder`, `item_emb`, `q_head`). Una sola copia a CPU."""
    names, sq = [], []
    for name, p in model.named_parameters():
        if p.grad is not None:
            names.append(_group(name))
            sq.append(p.grad.detach().float().pow(2).sum())
    if not sq:
        return {}
    sq = torch.stack(sq).cpu().numpy()
    out = {"grad_total": float(np.sqrt(sq.sum()))}
    for g in ("encoder", "item_emb", "q_head"):
        sel = [s for s, n in zip(sq, names) if n == g]
        if sel:
            out[f"grad_{g}"] = float(np.sqrt(np.sum(sel)))
    return out


def loss_probe(model, terms, params=PROBE_PARAMS):
    """(‖∇L_s‖, ‖∇L_Q‖, cos) sobre los parámetros cuyo nombre empieza por `params`. No toca `.grad`."""
    ps = [p for n, p in model.named_parameters() if p.requires_grad and _part(n) in params]
    flat = []
    for t in terms:
        gs = torch.autograd.grad(t, ps, retain_graph=True, allow_unused=True)
        flat.append(torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1) for g, p in zip(gs, ps)]))
    a, b = flat
    na, nb = a.norm(), b.norm()
    cos = (a @ b) / (na * nb).clamp_min(1e-12)
    na, nb, cos = torch.stack([na, nb, cos]).float().cpu().tolist()
    return na, nb, cos


class StabilityMonitor:
    def __init__(self, every=25, probe_every=50, probe_params=PROBE_PARAMS):
        if every < 1 or probe_every < 1:
            raise ValueError("every y probe_every deben ser >= 1")
        self.every, self.probe_every, self.probe_params = every, probe_every, tuple(probe_params)
        self.records, self.probes, self._window, self.t = [], [], [], 0

    def before_backward(self, model, step_loss, epoch, step):
        """Cada `probe_every` pasos: gradiente de L_s y de L_Q por separado (sin acumular en `.grad`)."""
        terms = getattr(step_loss, "terms", None)
        if terms is None or (self.t + 1) % self.probe_every:
            return
        gs, gq, cos = loss_probe(model, terms, self.probe_params)
        self.probes.append({"epoch": epoch, "step": step, "t": self.t + 1, "grad_Ls": gs, "grad_LQ": gq, "cos": cos})

    def after_backward(self, model, step_loss, epoch, step):
        self.t += 1
        row = grad_norms(model)
        aux = getattr(step_loss, "aux", None)
        if aux is not None:
            row.update(q_stats(aux, getattr(step_loss, "terms", None)))
        self._window.append(row)
        if self.t % self.every == 0:
            self._flush(epoch, step)

    def _flush(self, epoch, step):
        if not self._window:
            return
        keys = self._window[0].keys()
        rec = {"epoch": epoch, "step": step, "t": self.t}
        for k in keys:
            vals = np.array([r[k] for r in self._window], dtype=float)
            ok = vals[np.isfinite(vals)]
            rec[k] = (float(ok.max() if k in MAX_KEYS else ok.mean()) if len(ok) else None)   # None: JSON válido
        self.records.append(rec)
        self._window = []

    def result(self):
        """Lo que se guarda en `history.json -> monitor` (los pasos del final que no completan `every` se
        descartan para que todos los registros promedien el mismo número de pasos)."""
        return {"every": self.every, "probe_every": self.probe_every, "probe_params": list(self.probe_params),
                "records": self.records, "probes": self.probes}
