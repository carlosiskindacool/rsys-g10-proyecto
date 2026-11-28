"""F6.4 — Curvas de estabilidad de SQN y estudio de candidatas de recompensa -> reports/sqn_stability.md.

La corrida de prueba de la instrumentación (`src/models/sqn/monitor.py`) entrena SQN con cada candidata de
recompensa de `config/data.yaml -> sequential.sqn.reward_study` (mismo protocolo que la búsqueda de #99: muestra
chica de usuarios, pocas épocas, una semilla) y SASRec con el mismo protocolo como referencia. Todo en el corte
`val` (ADR-007); `test` no se toca. Cada corrida se guarda en data/processed/runs/temporal/val/<tag>/ y se
reutiliza si su configuración no cambió y ya trae la instrumentación.

    fig12_sqn_q_escala.png     Q(s,a), Q_target(s',a*) y max Q_online(s') por paso, con la cota r_max / (1 - γ)
    fig13_sqn_perdidas.png     L_s, L_Q y |error TD| por paso
    fig14_sqn_gradientes.png   ‖∇L_s‖ y ‖∇L_Q‖ sobre el cuerpo del codificador compartido
    fig15_sqn_coseno.png       coseno entre ∇L_s y ∇L_Q (negativo = las pérdidas compiten)
    fig16_sqn_atribucion.png   (F6.4.1) solapamiento con SASRec y %ΔMedian de cada candidata, su placebo y SASRec
                               con otra semilla

ATRIBUCIÓN (F6.4.1). Que el SQN cambie el Top-K de SASRec no prueba que lo cambie la recompensa: dos SASRec
con distinta semilla tampoco coinciden, y una L_Q ruidosa puede degradar el codificador sin importar qué
premia. Por eso cada candidata se compara con (a) SASRec con otra semilla (`noise_seed`): ruido de
entrenamiento, y (b) su PLACEBO (`placebo_seed`): la misma recompensa con las re-escuchas permutadas entre
transiciones, con igual media y varianza pero sin relación con el ítem ni con su popularidad. La diferencia
candidata − placebo estima el efecto del contenido de la recompensa; se distingue del ruido si supera la
diferencia entre las dos semillas de SASRec (regla fijada en el config antes de ver resultados).

ANÁLISIS PREVIO (sin entrenar). Con recompensa `discover` / `relisten` y una fracción p de descubrimientos que
se re-escuchan, la recompensa tiene media d + pΔ y varianza p(1-p)Δ², con Δ = relisten - discover. Esa
varianza es ruido que Q(s_t, a_t) no puede explicar si desde s_t no se predice la re-escucha: es, en orden de
magnitud, el piso de L_Q, y entra al codificador compartido junto con L_s. La parte constante d de la
recompensa solo suma d / (1 - γ) a todos los Q: agranda la escala sin distinguir ítems.

NO ELIGE la recompensa. Marca qué candidatas pasan el filtro fijado antes de ver resultados (estabilidad de Q y
caída de nDCG@10 frente a SASRec) y deja la decisión al equipo (se fija en F6.3).

    python -m src.report.sqn_stability
    python -m src.report.sqn_stability --n-users 50 --max-epochs 1 --limit 2000 --out /tmp/sqn_stab.md --no-figs
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.persist import load_run, load_topk
from ..eval.runner import aggregate
from ..models.sequential import SequenceStore
from ..models.sequential.train import identity, resolve_device, run_config, samples, train_config
from ..models.sqn import SQNRecommender
from ..viz import NEUTRAL, SERIES, TEXT, TEXT2, finish, new_fig
from . import sasrec_hparams
from .h1_results import _tbl

NAN = float("nan")


# --- análisis previo ------------------------------------------------------------------------------
def q_bound(reward, gamma):
    """Cota de Q: la mayor recompensa sobre (1 - γ)."""
    return max(reward["discover"], reward["relisten"]) / (1.0 - gamma)


def reward_analysis(p, cands, gamma):
    """Por candidata: razón, media y varianza de la recompensa, parte constante de Q y cota."""
    rows = []
    for name, r in cands.items():
        d, re = float(r["discover"]), float(r["relisten"])
        delta = re - d
        rows.append({"name": name, "discover": d, "relisten": re, "ratio": re / d if d > 0 else float("inf"),
                     "delta": delta, "mean": d + p * delta, "var": p * (1 - p) * delta ** 2,
                     "q_mean": (d + p * delta) / (1 - gamma), "q_offset": d / (1 - gamma), "bound": q_bound(r, gamma)})
    return rows


# --- corridas -------------------------------------------------------------------------------------
def tag(name, reward, gamma, every, n):
    return f"SQN_stab_{name}_d{reward['discover']:g}_r{reward['relisten']:g}_g{gamma:g}_e{every}_u{n}"


def run_or_reuse(cfg, d, reward, tcfg, run_dir, verbose=True, **td):
    """Entrena SQN con `reward` e instrumentación, o reutiliza la corrida si es idéntica y ya la trae.
    `td`: variante del objetivo TD (`double_q`, `next_topk`). Por defecto, la de F6.2 (copia sincronizada): F6.4 se
    midió con ella, y fijarla aquí mantiene reproducibles sus corridas aunque config adopte otra (ADR-008)."""
    td = {"double_q": "target", "next_topk": None, **td}
    sel = cfg["sequential"]["selected"]
    rec = SQNRecommender(window=sel["window"], d=sel["d"], heads=sel["heads"], layers=sel["layers"],
                         dropout=sel["dropout"], device=cfg["sequential"]["train"]["device"], train=tcfg,
                         run_dir=run_dir, reward=dict(reward), verbose=verbose, **td)
    f, h = run_dir / "config.json", run_dir / "history.json"
    if f.exists() and h.exists():
        saved, hist = json.loads(f.read_text()), json.loads(h.read_text())
        if identity(saved) == identity(run_config(rec, d, tcfg)) and "monitor" in hist:
            if verbose:
                print(f"{run_dir.name}: reutilizada", flush=True)
            return saved, hist
    if verbose:
        print(f"\n== {run_dir.name}", flush=True)
    rec.fit(d)
    return json.loads(f.read_text()), rec.history


def _last_epoch(rows):
    if not rows:
        return []
    e = max(r["epoch"] for r in rows)
    return [r for r in rows if r["epoch"] == e]


def _mean(rows, k):
    v = [r[k] for r in rows if r.get(k) is not None]
    return float(np.mean(v)) if v else NAN


def sync_jumps(records, every):
    """Salto de Q(s,a) medio en cada sincronización de la red target (paso múltiplo de `every`): registro
    posterior − registro anterior, saltándose el que mezcla pasos de antes y después.

    Con la target fija, la online ajusta r + γ·Q_target; si la iteración contrae, cada salto es ~γ veces el
    anterior. Saltos que no se achican = Q sigue creciendo, aunque todavía no haya pasado la cota.
    """
    out = []
    if not records:
        return out
    for s in range(every, records[-1]["t"], every):
        before = [r for r in records if r["t"] < s and r.get("q_sa_mean") is not None]
        after = [r for r in records if r["t"] > s and r.get("q_sa_mean") is not None]
        if before and after:
            out.append(after[0]["q_sa_mean"] - before[-1]["q_sa_mean"])
    return out


def summarize(name, reward, conf, hist, gamma, tol, ref_ndcg, max_drop, var, every=None):
    """Fila del reporte: calidad, escala de Q en la última época, pérdidas, gradientes y filtro."""
    mon = hist.get("monitor") or {"records": [], "probes": []}
    last, probes = _last_epoch(mon["records"]), _last_epoch(mon["probes"])
    b = q_bound(reward, gamma)
    jumps = sync_jumps(mon["records"], every) if every else []
    q99 = max(_mean(last, "q_sa_p99"), _mean(last, "q_next_p99"))
    qmax = max((r["q_sa_max"] for r in mon["records"] if r.get("q_sa_max") is not None), default=NAN)
    best = conf.get("best") or {}
    ndcg = best.get("ndcg", NAN)
    gr = [p["grad_LQ"] / p["grad_Ls"] for p in probes if p["grad_Ls"] > 0]
    finite = all(np.isfinite(x) for x in (q99, _mean(last, "L_s"), _mean(last, "L_Q")))
    stable = hist["status"] != "diverged" and finite and q99 <= tol * b
    keeps = np.isfinite(ndcg) and np.isfinite(ref_ndcg) and ndcg >= (1 - max_drop) * ref_ndcg
    return {"name": name, **reward, "ndcg": ndcg, "recall": best.get("recall", NAN), "best_epoch": best.get("epoch"),
            "epochs": len(hist["epochs"]), "status": hist["status"], "minutes": hist.get("seconds", 0) / 60,
            "bound": b, "q99": q99, "q99_ratio": q99 / b, "q_max": qmax,
            "q_sa_mean": _mean(last, "q_sa_mean"), "gap": _mean(last, "double_q_gap"),
            "L_s": _mean(last, "L_s"), "L_Q": _mean(last, "L_Q"), "var": var, "td": _mean(last, "td_abs_mean"),
            "grad_ratio": float(np.median(gr)) if gr else NAN,
            "cos": float(np.median([p["cos"] for p in probes])) if probes else NAN,
            "stable": stable, "keeps": bool(keeps), "passes": bool(stable and keeps), "jumps": jumps,
            "jump_bound": float(np.mean(jumps)) / b if jumps else NAN,
            "jump_ratio": jumps[-1] / jumps[0] if len(jumps) > 1 and jumps[0] > 0 else NAN,
            "q_mean_bound": _mean(last, "q_sa_mean") / b,
            "records": mon["records"], "probes": mon["probes"]}


# --- atribución (F6.4.1) --------------------------------------------------------------------------
def gini(counts):
    """Gini de exposición sobre todo el catálogo (ítems nunca recomendados cuentan con 0). Cálculo local hasta
    que F4.2 formalice la métrica."""
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())) if x.sum() > 0 else NAN


def overlap(a, b):
    """(solapamiento medio del top-k, fracción de usuarios con el mismo top-1). `a`, `b`: (usuarios, k)."""
    k = a.shape[1]
    inter = np.array([len(set(x) & set(y)) for x, y in zip(a.tolist(), b.tolist())])
    return float(inter.mean() / k), float((a[:, 0] == b[:, 0]).mean())


def topk_row(label, kind, run_dir, ref_users, ref_recs, n_items):
    """Calidad, sesgo, exposición y solapamiento con SASRec de una corrida guardada (val)."""
    users, recs = load_topk(run_dir)
    if not np.array_equal(users, ref_users):
        raise ValueError(f"{run_dir.name}: no evalúa los mismos usuarios que SASRec")
    _, per_user = load_run(run_dir)
    a = aggregate(per_user)
    ov, top1 = overlap(recs, ref_recs)
    cnt = np.bincount(recs.ravel(), minlength=n_items)
    return {"label": label, "kind": kind, "ndcg": a["nDCG@10"], "delta": a["Median %ΔMedian"], "arp": a["ARP@10"],
            "distinct": int(np.count_nonzero(cnt)), "gini": gini(cnt), "overlap": ov, "top1": top1, "recs": recs}


def attribution(cand, placebo, noise, ref):
    """Por candidata: efecto del contenido (candidata − placebo) frente al ruido (SASRec otra semilla − SASRec).

    `placebo`: filas por etiqueta; el placebo de la candidata `A` es `A′`. En el Top-K se compara directamente
    la fracción del top-10 que cambia entre candidata y placebo con la que cambia entre las dos semillas de
    SASRec. Candidata y placebo comparten semilla (diseño pareado), así que la referencia de ruido es
    conservadora: una diferencia que la supera no es atribuible a la semilla.
    """
    out = []
    noise_change = 1 - overlap(ref["recs"], noise["recs"])[0]
    for c in cand:
        pl = placebo[c["label"] + "′"]
        row = {"name": c["label"], "far": c["overlap"] < noise["overlap"]}
        for k in ("delta", "arp", "distinct"):
            content, nz = c[k] - pl[k], noise[k] - ref[k]
            row[k] = (content, nz, abs(content) > abs(nz))
        change = 1 - overlap(c["recs"], pl["recs"])[0]
        row["change"] = (change, noise_change, change > noise_change)
        # cand − SASRec = (placebo − SASRec: entrenar Q con esa escala) + (cand − placebo: qué se premia)
        row["split"] = {k: (c[k] - ref[k], pl[k] - ref[k], c[k] - pl[k]) for k in ("delta", "arp")}
        out.append(row)
    return out


# --- figuras --------------------------------------------------------------------------------------
def _series(rows, k):
    return (np.array([r["t"] for r in rows], dtype=float),
            np.array([NAN if r.get(k) is None else r[k] for r in rows], dtype=float))


def _epoch_lines(ax, rows):
    for a, b in zip(rows, rows[1:]):
        if b["epoch"] != a["epoch"]:
            ax.axvline(a["t"], color=NEUTRAL, lw=0.6, ls=":", zorder=1)


def _grid(summ, name, title, subtitle, draw, ylabel, logy=False):
    ncols = 3
    nrows = -(-(len(summ) + 1) // ncols)          # un panel libre para la leyenda
    fig, axes = new_fig(11.5, 3.1 * nrows + 0.6, ncols=ncols, nrows=nrows)
    axes = np.atleast_1d(axes).ravel()
    handles = []
    for ax, s in zip(axes, summ):
        handles = draw(ax, s) or handles
        _epoch_lines(ax, s["records"])
        ax.set_title(f"{s['name']}: descubrir {s['discover']:g} · re-escucha {s['relisten']:g}",
                     color=TEXT, fontsize=9, loc="left")
        if logy:
            ax.set_yscale("log")
        ax.set_ylabel(ylabel, color=TEXT2, fontsize=8.5)
    for ax in axes[len(summ):]:
        ax.axis("off")
    if handles:
        axes[len(summ)].legend(handles=handles, loc="center", frameon=False, fontsize=9, labelcolor=TEXT)
    for ax in axes[-ncols:]:
        ax.set_xlabel("paso de entrenamiento (punteado = fin de época)", color=TEXT2, fontsize=8.5)
    return finish(fig, name, title, subtitle)


def figures(summ, sub, sfx="", paper=False):
    ev, ch = ("la otra red", "la red que aprende") if paper else ("Q_target", "Q_online")

    def q(ax, s):
        r = s["records"]
        hs = [ax.plot(*_series(r, "q_sa_mean"), color=SERIES[0], lw=1.6, label="Q(s,a) medio")[0],
              ax.plot(*_series(r, "q_next_p99"), color=SERIES[1], lw=1.4, label=f"p99 de Q(s', a*) según {ev}"
                      if paper else "p99 de Q_target(s', a*)")[0],
              ax.plot(*_series(r, "online_max_p99"), color=SERIES[2], lw=1.1, label=f"p99 de max Q(s') según {ch}"
                      if paper else "p99 de max Q_online(s')")[0],
              ax.axhline(s["bound"], color=NEUTRAL, lw=1.2, ls="--", label="cota r_max / (1 − γ)")]
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        return hs

    def losses(ax, s):
        r = s["records"]
        return [ax.plot(*_series(r, "L_s"), color=SERIES[0], lw=1.6, label="L_s (cross-entropy)")[0],
                ax.plot(*_series(r, "L_Q"), color=SERIES[1], lw=1.6, label="L_Q (error TD²)")[0],
                ax.plot(*_series(r, "td_abs_mean"), color=SERIES[2], lw=1.1, label="|error TD| medio")[0]]

    def grads(ax, s):
        p = s["probes"]
        t = [x["t"] for x in p]
        return [ax.plot(t, [x["grad_Ls"] for x in p], color=SERIES[0], lw=1.4, label="‖∇L_s‖")[0],
                ax.plot(t, [x["grad_LQ"] for x in p], color=SERIES[1], lw=1.4, label="‖∇L_Q‖")[0]]

    def cosine(ax, s, k=5):
        p = s["probes"]
        t, c = np.array([x["t"] for x in p], dtype=float), np.array([x["cos"] for x in p], dtype=float)
        ax.axhline(0, color=NEUTRAL, lw=1.0)
        ax.set_ylim(-1, 1)
        hs = [ax.plot(t, c, color=SERIES[0], lw=0, marker="o", ms=2.5, alpha=0.45, label="cos(∇L_s, ∇L_Q) por sonda")[0]]
        if len(c) >= k:
            hs.append(ax.plot(t[k - 1:], np.convolve(c, np.ones(k) / k, mode="valid"), color=SERIES[0], lw=1.7,
                              label=f"media móvil de {k} sondas")[0])
        return hs

    return [_grid(summ, "fig12_sqn_q_escala" + sfx, "Escala de Q durante el entrenamiento", sub, q, "Q"),
            _grid(summ, "fig13_sqn_perdidas" + sfx, "L_s, L_Q y error TD por paso", sub, losses, "pérdida"),
            _grid(summ, "fig14_sqn_gradientes" + sfx, "Gradiente de cada pérdida sobre el codificador compartido",
                  sub, grads, "norma L2", logy=True),
            _grid(summ, "fig15_sqn_coseno" + sfx, "¿Compiten L_s y L_Q por el codificador?", sub, cosine, "coseno")]


def fig_attribution(rows, attr, sub, name="fig16_sqn_atribucion"):
    """Izquierda: %ΔMedian de cada candidata y su placebo frente a las dos semillas de SASRec (cuánto del cambio
    de sesgo aparece también con el placebo). Derecha: fracción del top-10 que cambia entre candidata y placebo
    frente a la que cambia entre dos semillas de SASRec."""
    fig, (ax, bx) = new_fig(10.5, 3.9, ncols=2, gridspec_kw={"width_ratios": [1.35, 1]})
    by = {r["label"]: r for r in rows}
    ref = next(r for r in rows if r["kind"] == "ref")
    noise = next(r for r in rows if r["kind"] == "noise")
    cands = [r for r in rows if r["kind"] == "cand"]
    ys = np.arange(len(cands))[::-1]
    ax.axvline(ref["delta"], color=NEUTRAL, lw=1.2, ls="--", label="SASRec (semilla base)", zorder=1)
    ax.axvline(noise["delta"], color=NEUTRAL, lw=1.0, ls=":", label=f"{noise['label']} (otra semilla)", zorder=1)
    for y, c in zip(ys, cands):
        pl = by[c["label"] + "′"]
        ax.plot([ref["delta"], pl["delta"]], [y, y], color=SERIES[1], lw=2.2, alpha=0.35, zorder=2,
                solid_capstyle="butt")
        ax.plot([pl["delta"], c["delta"]], [y, y], color=SERIES[0], lw=2.2, alpha=0.55, zorder=2,
                solid_capstyle="butt")
        ax.plot([pl["delta"]], [y], ls="none", marker="s", ms=7, color=SERIES[1], mec="#fcfcfb", zorder=5,
                label="placebo (re-escuchas permutadas)" if y == ys[0] else None)
        ax.plot([c["delta"]], [y], ls="none", marker="o", ms=8, color=SERIES[0], mec="#fcfcfb", zorder=6,
                label="candidata" if y == ys[0] else None)
    ax.set_yticks(ys, [f"{c['label']}  ({c['label']}′)" for c in cands])
    ax.set_xlabel("mediana de %ΔMedian (más alto = más popular que el perfil)", color=TEXT2, fontsize=9)
    ax.set_title("Sesgo: SASRec → placebo (escala) → candidata (contenido)", color=TEXT, fontsize=9.5, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="lower right")
    ch = {r["name"]: r["change"] for r in attr}
    bx.barh(ys, [100 * ch[c["label"]][0] for c in cands], color=SERIES[0], height=0.55, zorder=3)
    nz = 100 * attr[0]["change"][1] if attr else NAN
    bx.axvline(nz, color=NEUTRAL, lw=1.2, ls="--", zorder=4)
    bx.annotate(f"ruido: dos semillas de SASRec ({nz:.0f}%)", (nz, ys[0] + 0.5), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8, color=TEXT2)
    bx.set_ylim(ys[-1] - 0.5, ys[0] + 0.8)
    for y, c in zip(ys, cands):
        bx.annotate(f"{100 * ch[c['label']][0]:.0f}%", (100 * ch[c["label"]][0], y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=TEXT)
    bx.set_yticks(ys, [c["label"] for c in cands])
    bx.set_xlim(0, 100)
    bx.set_xlabel("% del top-10 que cambia entre candidata y su placebo", color=TEXT2, fontsize=9)
    bx.set_title("Top-K: contenido de la recompensa vs ruido de semilla", color=TEXT, fontsize=9.5, loc="left")
    return finish(fig, name, "¿Cambia el Top-K por la recompensa o por el ruido?", sub)


# --- reporte --------------------------------------------------------------------------------------
def _f(x, fmt="{:.2f}"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def run(cfg=None, n_users=None, max_epochs=None, limit=None, out=None, figs=True, verbose=True, double_q="target"):
    """`double_q="target"`: el estudio original de F6.4 (copia sincronizada de F6.2). `"swap"`: el mismo estudio
    con el Double Q del paper (ADR-008) y el doble de épocas, porque cada red recibe la mitad de las actualizaciones;
    escribe `sqn_stability_paper.md` y figuras con sufijo `_paper`. Los nombres de las corridas son los de
    `sqn_td_variants` (`_swap_ep10`), así que B y C se reutilizan."""
    from copy import deepcopy
    cfg = deepcopy(cfg or load_config())
    cfg["evaluation"]["suite"] = "legacy"  # reproduce the historical stability study
    seq, sq = cfg["sequential"], cfg["sequential"]["sqn"]
    paper = double_q == "swap"
    rs = dict(sq["reward_study"])
    if paper:
        rs["max_epochs"] = 2 * rs["max_epochs"]
    rs.update({k: v for k, v in (("n_users", n_users), ("max_epochs", max_epochs)) if v})
    sel, gamma, every = seq["selected"], sq["gamma"], sq["target_every"]
    base_epochs = sq["reward_study"]["max_epochs"]
    rsfx = ("_swap" + (f"_ep{rs['max_epochs']}" if rs["max_epochs"] != base_epochs else "")) if paper else ""
    td = {"double_q": double_q}
    fsfx = "_paper" if paper else ""
    jevery = None if paper else every                         # sin sincronizaciones con el Double Q del paper
    d = load_temporal_dataset("val", cfg)
    assert d.cut == "val"                                     # el corte test no se toca
    runs = processed_dir(cfg) / "runs" / "temporal" / "val"
    tcfg = train_config(cfg, lr=sel["lr"], batch_size=sel["batch_size"], n_train_users=rs["n_users"],
                        max_epochs=rs["max_epochs"], patience=rs["patience"], limit=limit)
    store = SequenceStore.load(cfg, users=samples(cfg, tcfg)[0])
    p = float((store.relistens() > 0).mean())
    prior = reward_analysis(p, rs["candidates"], gamma)

    sp = sasrec_hparams.base_params(cfg)                      # referencia: SASRec con el mismo protocolo
    sp.update(lr=sel["lr"], batch_size=sel["batch_size"])
    ref_tag = sasrec_hparams.tag(sp, rs["n_users"]) + ("" if limit is None else f"_lim{limit}")
    s_conf, _ = sasrec_hparams.run_or_reuse(cfg, d, sp, tcfg, runs / ref_tag, verbose)
    ref = (s_conf.get("best") or {}).get("ndcg", NAN)

    summ = []
    for a in prior:
        reward = {"discover": a["discover"], "relisten": a["relisten"]}
        t = tag(a["name"], reward, gamma, every, rs["n_users"]) + rsfx + ("" if limit is None else f"_lim{limit}")
        conf, hist = run_or_reuse(cfg, d, reward, tcfg, runs / t, verbose, **td)
        summ.append(summarize(a["name"], reward, conf, hist, gamma, rs["q_bound_tol"], ref, rs["max_ndcg_drop"],
                              a["var"], jevery))
        if paper:
            from .sqn_td_variants import epoch_q, last_growth
            g = last_growth(epoch_q(summ[-1]["records"]))
            summ[-1].update(growth=g, stops=bool(np.isfinite(g) and g < sq["td_study"]["max_last_growth"]))

    # F6.4.1: SASRec con otra semilla y placebo de cada candidata (mismo protocolo y usuarios)
    noise_tag = ref_tag + f"_s{rs['noise_seed']}"
    sasrec_hparams.run_or_reuse(cfg, d, sp, {**tcfg, "seed": rs["noise_seed"]}, runs / noise_tag, verbose)
    ref_users, ref_recs = load_topk(runs / ref_tag)
    pl_jumps = {}
    n_items = len(d.items)
    trows = [topk_row("SASRec", "ref", runs / ref_tag, ref_users, ref_recs, n_items),
             topk_row(f"SASRec s{rs['noise_seed']}", "noise", runs / noise_tag, ref_users, ref_recs, n_items)]
    for a in prior:
        reward = {"discover": a["discover"], "relisten": a["relisten"]}
        t = tag(a["name"], reward, gamma, every, rs["n_users"]) + rsfx + ("" if limit is None else f"_lim{limit}")
        pr = {**reward, "placebo_seed": rs["placebo_seed"]}
        tp = tag(f"{a['name']}_placebo{rs['placebo_seed']}", reward, gamma, every, rs["n_users"]) + rsfx + \
            ("" if limit is None else f"_lim{limit}")
        _, h_pl = run_or_reuse(cfg, d, pr, tcfg, runs / tp, verbose, **td)
        pl_jumps[a["name"]] = sync_jumps((h_pl.get("monitor") or {}).get("records", []), every) if not paper else []
        trows.append(topk_row(a["name"], "cand", runs / t, ref_users, ref_recs, n_items))
        trows.append(topk_row(a["name"] + "′", "placebo", runs / tp, ref_users, ref_recs, n_items))
    by = {r["label"]: r for r in trows}
    attr = attribution([r for r in trows if r["kind"] == "cand"], by, trows[1], trows[0])

    sub = (f"SQN W={sel['window']} d={sel['d']} · γ {gamma:g} · "
           + ("Double Q del paper (ADR-008) · " if paper else f"target_every {every} · ")
           + f"{rs['n_users']:,} usuarios de train, hasta {rs['max_epochs']} épocas · corte val")
    paths = (figures(summ, sub, fsfx, paper) + [fig_attribution(trows, attr, sub, "fig16_sqn_atribucion" + fsfx)]) \
        if figs else []

    # comprobación del piso de L_Q con las corridas versionadas de 10.000 usuarios (#92, #98)
    check = None
    h_sqn, h_sas = runs / "SQN" / "history.json", runs / "SASRec" / "history.json"
    c_sqn = json.loads((runs / "SQN" / "config.json").read_text())["train"] if h_sqn.exists() else {}
    # solo con el SQN de F6.2 (copia sincronizada, recompensa 1/5, commit 746859d): F6.3 lo reemplazó (ADR-008)
    if h_sqn.exists() and h_sas.exists() and c_sqn.get("double_q", "target") == double_q:
        l_sqn, l_sas = (json.loads(h.read_text())["log"][-1]["loss"] for h in (h_sqn, h_sas))
        r = c_sqn["reward"]
        check = (r, l_sqn, l_sas, p * (1 - p) * (r["relisten"] - r["discover"]) ** 2)

    # ruido con varias semillas de SASRec (td_study): sd de %ΔMedian, si las corridas existen
    seed_d = [trows[0]["delta"]]
    for sd in sq["td_study"]["noise_seeds"]:
        rd = runs / (ref_tag + f"_s{sd}")
        if (rd / "topk.parquet").exists():
            seed_d.append(topk_row(f"SASRec s{sd}", "noise", rd, ref_users, ref_recs, n_items)["delta"])
    seed_sd = float(np.std(seed_d, ddof=1)) if len(seed_d) > 2 else NAN
    mult = sq["td_study"]["noise_sd_mult"]

    L = []
    w = L.append
    if paper:
        w("# Estabilidad de SQN y candidatas de recompensa, con el Double Q del paper (F6.4 rehecho)\n")
        w("_Generado por `src/report/sqn_stability.py --double-q swap`. Es el estudio de "
          "[`sqn_stability.md`](sqn_stability.md) repetido con el objetivo TD adoptado en "
          "[ADR-008](../docs/decisions/ADR-008-double-q-sqn.md): dos redes que se alternan con una moneda, sin "
          "copia sincronizada. Todas las cifras salen del código y se miden en el corte `val`; el corte `test` no se "
          "consulta._\n")
        w("## Pregunta\n")
        w("F6.4 eligió la recompensa con la copia sincronizada de F6.2, donde Q no convergía con ninguna candidata. "
          "Con el objetivo TD ya corregido, ¿qué candidatas entrenan estables sin degradar la recomendación? "
          "¿Sigue siendo B (descubrir 1, re-escucha 2) la que se fijó en F6.3? ¿Cambia la recompensa el Top-K?\n")
    else:
        w("# Estabilidad de SQN y candidatas de recompensa (F6.4)\n")
        w("_Generado por `src/report/sqn_stability.py`. Todas las cifras salen del código y se miden en el corte `val` "
          "([ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md)); el corte `test` no se consulta. "
          "**Este reporte no elige la recompensa**: marca qué candidatas pasan un filtro fijado antes de ver los "
          "resultados y deja la decisión al equipo (se fija en F6.3)._\n")
        w("## Pregunta\n")
        w("La recompensa provisoria (descubrir 1, re-escuchar 5) deja Q sobre su cota teórica y baja el nDCG@10 "
          "frente a SASRec (#99). ¿Es por la **razón** entre las dos recompensas o por su **escala**? ¿Qué candidata "
          "entrena estable sin degradar la recomendación?\n")
    w("## Análisis previo (sin entrenar)\n")
    w(f"En la muestra de entrenamiento ({rs['n_users']:,} usuarios, {len(store.relistens()):,} transiciones) una "
      f"fracción **p = {p:.3f}** de los descubrimientos se vuelve a escuchar dentro de train. Con recompensa "
      "`d` al descubrir y `d + Δ` si además se re-escucha:\n")
    w("- **Media** d + pΔ y **varianza** p(1−p)Δ². La varianza es ruido que Q(s_t, a_t) no puede explicar si desde "
      "s_t no se anticipa la re-escucha: es, en orden de magnitud, el **piso de L_Q**, y ese error entra al "
      "codificador compartido junto con L_s.")
    w("- La parte constante `d` solo suma d / (1 − γ) a todos los Q: **agranda la escala sin distinguir ítems**.")
    w(f"- Xin et al. (2020, §4.1.4) usan γ = 0,5 y razón compra/click 5, sin fijar valores absolutos; en §4.3.1 el "
      "rendimiento cae con razones altas, que atribuyen a la inestabilidad de las actualizaciones TD.\n")
    w("Diseño: razón {5, 2} × escala {la de #98/#99, máximo 1}, más una candidata sin parte constante.\n")
    t = pd.DataFrame([{"Candidata": a["name"], "descubrir": f"{a['discover']:g}", "re-escucha": f"{a['relisten']:g}",
                       "razón": "∞" if not np.isfinite(a["ratio"]) else f"{a['ratio']:g}",
                       "E[r]": f"{a['mean']:.2f}", "Var(r) ≈ piso de L_Q": f"{a['var']:.3f}",
                       "Q medio ≈ E[r]/(1−γ)": f"{a['q_mean']:.2f}", "parte constante de Q": f"{a['q_offset']:.2f}",
                       "cota de Q": f"{a['bound']:.1f}"} for a in prior]).set_index("Candidata")
    w(_tbl(t, fmt="{}") + "\n")
    if check:
        r, l_sqn, l_sas, pred = check
        w(f"**Comprobación con las corridas versionadas** ({'SQN final de F6.3, Double Q del paper, 20 épocas; ' if paper else ''}"
          f"10.000 usuarios{'' if paper else ', 10 épocas'}): la pérdida final del SQN "
          f"(descubrir {r['discover']:g}, re-escucha {r['relisten']:g}) es {l_sqn:.2f} y la de SASRec {l_sas:.2f}; la "
          f"diferencia, {l_sqn - l_sas:.2f}, es del orden del piso predicho, {pred:.2f}. Con esa recompensa L_Q pesa "
          f"{(l_sqn - l_sas) / l_sqn:.0%} de la pérdida total al final del entrenamiento.\n")
    w("## Protocolo\n")
    td_txt = ("Double Q del paper (ADR-008): dos redes alternadas, sin target_every" if paper
              else f"target_every {every} (provisorios de `sequential.sqn`)")
    w(f"- SQN con la arquitectura, lr y batch de F5.3 (W {sel['window']}, d {sel['d']}, {sel['layers']} capas, lr "
      f"{sel['lr']:g}, batch {sel['batch_size']}); γ {gamma:g}, {td_txt}.")
    w(f"- {rs['n_users']:,} usuarios de entrenamiento, hasta {rs['max_epochs']} épocas (patience {rs['patience']}), "
      f"una semilla; validación en los {seq['val_users']:,} usuarios fijos de SASRec. "
      + ("El doble de épocas que F6.4, porque cada red recibe la mitad de las actualizaciones (mismo protocolo que "
         "la variante `paper` de [`sqn_td_variants.md`](sqn_td_variants.md), cuyas corridas de B y C se reutilizan)."
         if paper else "Mismo protocolo que la búsqueda de #99, para que las cifras se puedan cruzar."))
    w(f"- Referencia: SASRec con el mismo protocolo, nDCG@10 **{_f(ref, '{:.4f}')}**.")
    w(f"- Instrumentación (`sequential.sqn.monitor`): registro cada {sq['monitor']['every']} pasos, sonda de "
      f"gradientes cada {sq['monitor']['probe_every']}. Dispositivo `{resolve_device(seq['train']['device'])}`.\n")
    w("**Filtro (fijado antes de ver resultados):**\n")
    qn = "Q(s', a*) según la red que evalúa" if paper else "Q_target(s', a*)"
    w(f"1. **Estable**: no diverge, todo finito y el p99 de |Q| (acción tomada y {qn}) en la última "
      f"época no pasa de {rs['q_bound_tol']:g} × la cota.")
    w(f"2. **No degrada**: nDCG@10 de val ≥ {1 - rs['max_ndcg_drop']:.0%} del de SASRec con el mismo protocolo."
      + ("" if not paper else f" SASRec usa {base_epochs} épocas; con el doble, cada red del SQN recibe las mismas "
         "actualizaciones que SASRec."))
    if paper:
        w(f"3. **Deja de crecer** (lectura de `td_study`): Q(s,a) medio sube menos de "
          f"{sq['td_study']['max_last_growth']:.0%} en la última época.")
    w("")
    w("## Resultados (val)\n")
    t = pd.DataFrame([{
        "Candidata": s["name"], "d / re": f"{s['discover']:g} / {s['relisten']:g}", "nDCG@10": _f(s["ndcg"], "{:.4f}"),
        "vs SASRec": _f(s["ndcg"] / ref - 1 if ref else NAN, "{:+.1%}"), "Recall@10": _f(s["recall"], "{:.4f}"),
        "Épocas": s["epochs"], "Estado": s["status"], "Q p99 / cota": _f(s["q99_ratio"]),
        "Q medio / cota": _f(s["q_mean_bound"]),
        **({"Q sube en la última época": _f(s["growth"], "{:+.1%}")} if paper else
           {"salto por sync / cota": _f(s["jump_bound"]), "último / primer salto": _f(s["jump_ratio"])}),
        "Q máx": _f(s["q_max"]),
        ("gap elige−evalúa" if paper else "gap online−target"): _f(s["gap"], "{:.3f}"), "L_s": _f(s["L_s"]),
        "L_Q": _f(s["L_Q"], "{:.3f}"),
        "piso Var(r)": _f(s["var"], "{:.3f}"), "‖∇L_Q‖/‖∇L_s‖": _f(s["grad_ratio"], "{:.2f}"),
        "cos": _f(s["cos"], "{:+.2f}"),
        "Pasa": "sí" if s["passes"] and (not paper or s["stops"]) else "**no**"} for s in summ]).set_index("Candidata")
    w(_tbl(t, fmt="{}") + "\n")
    if paper:
        w("Columnas de estabilidad: promedio de los registros de la **última época** (p99 de |Q|, L_s, L_Q, gap) o "
          "mediana de sus sondas (‖∇L_Q‖/‖∇L_s‖, cos), sobre el cuerpo del codificador. `Q máx` es el mayor |Q(s,a)| de "
          "toda la corrida. `gap elige−evalúa`: cuánto más vale a* para la red que lo eligió que para la que lo evalúa "
          "(el sesgo del máximo que el Double Q no deja entrar al objetivo). `piso Var(r)`: el piso de L_Q del análisis "
          "previo. `Q sube en la última época`: cambio de Q(s,a) medio entre las dos últimas épocas.\n")
    else:
        w("Columnas de estabilidad: promedio de los registros de la **última época** (p99 de |Q|, L_s, L_Q, gap) o mediana "
          "de sus sondas (‖∇L_Q‖/‖∇L_s‖, cos), sobre el cuerpo del codificador (bloques, layer norm y posiciones). "
          "`Q máx` es el mayor |Q(s,a)| de toda la corrida. `gap online−target` mide cuánto sobreestima la red online "
          "el valor que la target asigna a a*. `piso Var(r)` es el piso de L_Q predicho por el análisis previo. "
          f"`salto por sync / cota`: cuánto sube Q(s,a) medio en cada sincronización de la red target (cada {every} "
          "pasos), promedio sobre las sincronizaciones y dividido por la cota. `último / primer salto`: si la iteración "
          f"contrae, cada salto es ~γ veces el anterior, así que con n saltos este cociente debería rondar γ^(n−1).\n")
    passing = [s["name"] for s in summ if s["passes"] and (not paper or s["stops"])]
    w("## Para decidir\n")
    w(f"- **Pasan el filtro:** {', '.join(passing) if passing else 'ninguna'}.")
    for s in summ:
        why = []
        if not s["stable"]:
            why.append(f"Q sobre la cota ({_f(s['q99_ratio'])} × cota)" if s["status"] != "diverged" else "divergió")
        if not s["keeps"]:
            why.append(f"nDCG@10 {_f(s['ndcg'] / ref - 1 if ref else NAN, '{:+.1%}')} frente a SASRec")
        if paper and not s["stops"]:
            why.append(f"Q sigue creciendo ({_f(s['growth'], '{:+.1%}')} en la última época)")
        if why:
            w(f"- {s['name']} no pasa: {'; '.join(why)}.")
    grow = [s for s in summ if len(s["jumps"]) > 1 and s["jump_ratio"] > 2 * gamma ** (len(s["jumps"]) - 1)]
    if grow:
        n = len(grow[0]["jumps"])
        same = [k for k, v in pl_jumps.items() if len(v) == n]
        bounds = {s["name"]: s["bound"] for s in summ}
        w(f"- **Q no converge en {', '.join(s['name'] for s in grow)}** ({len(grow)} de {len(summ)}): en cada una de "
          f"las {n} sincronizaciones de la target, Q(s,a) medio sube un salto que no se achica (último / primer "
          f"salto {', '.join(_f(s['jump_ratio']) for s in grow)}; con contracción sería ~{gamma ** (n - 1):.2f}). "
          "El filtro mira dónde está Q al final de la corrida, no si dejó de crecer: con más pasos (10.000 usuarios, "
          "más sincronizaciones) Q seguiría subiendo. "
          + (f"Los placebos saltan lo mismo (salto medio / cota "
             f"{', '.join(k + '′ ' + _f(np.mean(v) / bounds[k]) for k, v in pl_jumps.items() if v)}), "
             "así que el crecimiento no depende de qué transiciones se premian. " if same else "")
          + "La recompensa no lo corrige; lo controlan γ y target_every, que siguen provisorios.")
    if paper:
        fixed = cfg["sequential"]["sqn"]["reward"]
        chosen = next((s["name"] for s in summ if s["discover"] == fixed["discover"] and
                       s["relisten"] == fixed["relisten"]), None)
        if chosen:
            w(f"- **La recompensa fijada en F6.3** (descubrir {fixed['discover']:g}, re-escucha {fixed['relisten']:g}; "
              f"candidata {chosen}) {'pasa' if chosen in passing else '**no pasa**'} el filtro con el objetivo TD "
              "adoptado. El modelo final con 10.000 usuarios está en [`sqn_eval.md`](sqn_eval.md).")
    w("- Entre las que pasan, la elección es del equipo. Lo que el reporte permite comparar: la razón entre "
      "recompensas (cuánto distingue descubrir de re-escuchar, ADR-002), cuánto pesa L_Q en el codificador "
      "(‖∇L_Q‖/‖∇L_s‖: cerca de 0, el RL casi no influye; sobre 1, domina) y si las pérdidas compiten (cos < 0).\n")
    w("## ¿La recompensa cambia el Top-K, o es ruido? (F6.4.1)\n")
    w(f"Cada candidata se compara con **SASRec con otra semilla** ({rs['noise_seed']}; mide el ruido de entrenamiento) "
      f"y con su **placebo** (`′`: la misma recompensa con las re-escuchas permutadas entre transiciones con semilla "
      f"{rs['placebo_seed']}; igual media y varianza, sin relación con el ítem ni con su popularidad). Mismos usuarios "
      "de val y mismo protocolo. Solapamiento: fracción del top-10 compartida con SASRec, promediada por usuario.\n")
    t = pd.DataFrame([{"Corrida": r["label"], "nDCG@10": f"{r['ndcg']:.4f}", "solapamiento con SASRec": f"{r['overlap']:.1%}",
                       "mismo top-1": f"{r['top1']:.1%}", "%ΔMedian (mediana)": f"{r['delta']:+.1f} %",
                       "ARP@10": f"{r['arp']:,.0f}", "ítems distintos": f"{r['distinct']:,}",
                       "Gini exposición": f"{r['gini']:.3f}"} for r in trows]).set_index("Corrida")
    w(_tbl(t, fmt="{}") + "\n")
    w("**Efecto del contenido de la recompensa** (candidata − placebo) frente al **ruido** (SASRec otra semilla − "
      "SASRec). Regla fijada en el config antes de ver resultados: el efecto se distingue del ruido si es mayor en "
      "valor absoluto. Con una sola semilla de cada lado es una señal, no una prueba.\n")
    t = pd.DataFrame([{"Candidata": r["name"],
                       "se aleja de SASRec más que otra semilla": "sí" if r["far"] else "no",
                       "top-10 que cambia vs placebo": f"{r['change'][0]:.1%} (ruido {r['change'][1]:.1%})"
                                                        f"{' ✓' if r['change'][2] else ''}",
                       **{lab: f"{r[k][0]:{fmt}} (ruido {r[k][1]:{fmt}}){' ✓' if r[k][2] else ''}"
                          for k, lab, fmt in (("delta", "Δ %ΔMedian (pp)", "+.1f"), ("arp", "Δ ARP@10", "+,.0f"),
                                              ("distinct", "Δ ítems distintos", "+,d"))}}
                      for r in attr]).set_index("Candidata")
    w(_tbl(t, fmt="{}") + "\n")
    w("Lectura: `se aleja de SASRec más que otra semilla` = su solapamiento con SASRec es menor que el de SASRec con "
      "otra semilla (la señal Q llega al Top-K más allá del ruido). `top-10 que cambia vs placebo` = fracción del "
      "top-10 distinta entre la candidata y su placebo; el ruido es la fracción distinta entre las dos semillas de "
      "SASRec. En las columnas Δ, candidata − placebo y, entre paréntesis, SASRec otra semilla − SASRec. `✓`: el "
      "efecto del contenido supera al ruido. Candidata y placebo comparten semilla, así que la referencia de ruido es "
      "conservadora: un `✓` no se explica por la semilla; su ausencia no prueba que no haya efecto.\n")
    w("**¿De dónde sale el cambio de sesgo frente a SASRec?** El total (candidata − SASRec) se separa en lo que "
      "produce entrenar Q con esa escala de recompensa (placebo − SASRec) y lo que agrega qué transiciones se "
      "premian (candidata − placebo).\n")
    t = pd.DataFrame([{"Candidata": r["name"],
                       **{f"{lab}: {part}": f"{r['split'][k][i]:{fmt}}"
                          for k, lab, fmt in (("delta", "%ΔMedian (pp)", "+.1f"), ("arp", "ARP@10", "+,.0f"))
                          for i, part in enumerate(("total", "escala (placebo)", "contenido"))}}
                      for r in attr]).set_index("Candidata")
    w(_tbl(t, fmt="{}") + "\n")
    w(f"Ruido de semilla en las mismas columnas: %ΔMedian {trows[1]['delta'] - trows[0]['delta']:+.1f} pp, "
      f"ARP@10 {trows[1]['arp'] - trows[0]['arp']:+,.0f}.\n")
    if paper and np.isfinite(seed_sd):
        dist = [r["name"] for r in attr if abs(r["split"]["delta"][2]) > mult * seed_sd]
        w(f"**Con más semillas.** Entre {len(seed_d)} semillas de SASRec (las de "
          f"[`sqn_td_variants.md`](sqn_td_variants.md)), %ΔMedian tiene desviación estándar {seed_sd:.1f} pp. Con la "
          f"regla de `td_study` (|contenido| > {mult:g} × sd = {mult * seed_sd:.1f} pp), el contenido de la "
          f"recompensa se distingue del ruido en: {', '.join(dist) or 'ninguna'}. Aquí hay un solo placebo por "
          "candidata, así que no se exige quedar fuera del rango de placebos.\n")
    if paths:
        w("## Figuras\n")
        for pth in paths:
            w(f"![{pth.stem}](figures/{pth.name})\n")
    w("## Limitaciones\n")
    w("- Muestra chica, pocas épocas y una semilla: diferencias de nDCG@10 de pocos puntos porcentuales son ruido "
      "(en F5.3, ~2 % entre configuraciones).")
    if paper:
        w("- γ = 0,5 está fijado en F6.3 (#99: 0,9 empeora el nDCG@10). La recompensa elegida ya se reentrenó con "
          "10.000 usuarios: ver [`sqn_eval.md`](sqn_eval.md).")
    else:
        w("- γ y target_every quedan en sus valores provisorios; la candidata elegida debe reentrenarse con 10.000 "
          "usuarios (`python -m src.models.sqn.train`) y revisarse con estas mismas curvas antes de cerrar F6.3.")
    w("- El piso Var(r) es una aproximación: ignora cuánto de la re-escucha se puede anticipar desde s_t y la "
      "varianza que agrega el término γ·Q(s', a*).")
    w("- El sesgo y el solapamiento de F6.4.1 son evidencia preliminar (1.000 usuarios, una semilla por corrida, "
      "corte val); la evaluación de sesgo con el protocolo completo es de F7 y F8.\n")
    out = Path(out) if out else ROOT / cfg["paths"]["reports"] / f"sqn_stability{'_paper' if paper else ''}.md"
    out.write_text("\n".join(L))
    # resumen legible por otros reportes (p. ej. las tablas del informe Midterm)
    keys = ("name", "discover", "relisten", "ndcg", "q99_ratio", "growth", "stable", "keeps", "stops", "passes")
    (runs / f"sqn_stability{fsfx}.json").write_text(json.dumps({
        "ref_ndcg": ref, "seed_sd": seed_sd, "noise_sd_mult": mult, "n_users": rs["n_users"],
        "max_epochs": rs["max_epochs"], "double_q": double_q,
        "candidates": [{k: s[k] for k in keys if k in s} for s in summ],
        "attribution": [{"name": a["name"], "far": a["far"], "change": list(a["change"]),
                         **{k: list(a[k]) for k in ("delta", "arp", "distinct")},
                         "split": {k: list(v) for k, v in a["split"].items()}} for a in attr],
    }, indent=2, default=float))
    return out, summ, prior


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-users", type=int, help="usuarios de entrenamiento (por defecto reward_study.n_users)")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--limit", type=int, help="recorta cada época (solo para pruebas; cambia el nombre de las corridas)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--double-q", choices=["target", "swap"], default="target",
                    help="target: el estudio original de F6.4; swap: rehecho con el Double Q del paper (ADR-008)")
    a = ap.parse_args()
    print(run(n_users=a.n_users, max_epochs=a.max_epochs, limit=a.limit, out=a.out, figs=not a.no_figs,
              double_q=a.double_q)[0])
