"""F6.3 — SQN final frente al baseline secuencial (SASRec) con los 115.779 usuarios -> reports/sqn_eval.md.

Recarga el checkpoint de SQN (`runs/temporal/val/SQN/`, entrenado solo con train por
`python -m src.models.sqn.train`: Double Q del paper (ADR-008), recompensa y γ de `sequential.sqn`) y lo evalúa
con el mismo protocolo y los mismos usuarios que SASRec en F5.4 (ADR-007):

    val   historial = train;         relevantes = descubrimientos de val
    test  historial = train + val;   relevantes = descubrimientos de test   (resultado oficial; no elige nada)

Guarda listas, métricas por usuario y config en `runs/temporal/test/SQN/` y `runs/temporal/val/SQN_eval/` (en
val, `SQN/` es la carpeta del checkpoint), y las reutiliza si el checkpoint no cambió. SASRec sale de
`sasrec_eval.evaluate_sasrec`, que también reutiliza.

Además revisa el criterio de estabilidad de F6.3 ("sin divergencia de Q ni escalas anómalas") con la
instrumentación de F6.4 guardada en `history.json -> monitor`, y compara la diferencia SQN − SASRec con una
diferencia pareada por usuario (bootstrap).

    python -m src.report.sqn_eval
"""
import hashlib
import json
import time

import numpy as np
import pandas as pd

from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.persist import load_run, save_run
from ..eval.runner import aggregate, aggregate_by_group, evaluate
from ..models.sequential.train import CKPT
from ..models.sqn import SQNRecommender
from ..viz import NEUTRAL, SERIES, TEXT, TEXT2, finish, new_fig
from .baselines_temporal import K, run_config, runs_dir
from .h1_results import _tbl
from .sasrec_curves import checkpoint_dir as sasrec_dir
from .sasrec_eval import evaluate_sasrec
from .sqn_stability import NAN, _epoch_lines, _f, _series, q_bound, summarize
from .sqn_td_variants import epoch_q, last_growth

CUTS = ("val", "test")
GROUPS = ("niche", "middle", "mainstream")
N_BOOT = 1000


def checkpoint_dir(cfg):
    return runs_dir(cfg) / "val" / "SQN"


def eval_dir(cfg, cut):
    return runs_dir(cfg) / cut / ("SQN" if cut == "test" else "SQN_eval")


def _md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def eval_config(rec, d, cfg):
    ck = checkpoint_dir(cfg)
    trained = json.loads((ck / "config.json").read_text())
    conf = run_config("SQN", rec, d)
    conf.update(arch=trained["arch"], train=trained["train"], trained_on_cut="val",
                checkpoint=str((ck / CKPT).relative_to(ROOT)), checkpoint_md5=_md5(ck / CKPT))
    return conf


def evaluate_sqn(cfg, cut, reuse=True, verbose=True):
    """Métricas por usuario de SQN en el corte, sobre todos los usuarios elegibles."""
    d = load_temporal_dataset(cut, cfg)
    rec = SQNRecommender.from_run(checkpoint_dir(cfg), device=cfg["sequential"]["train"]["device"])
    conf = eval_config(rec, d, cfg)
    out = eval_dir(cfg, cut)
    if reuse and (out / "config.json").exists() and (out / "per_user.parquet").exists():
        saved, per_user = load_run(out)
        keys = ("model", "cut", "split_fingerprint", "users", "checkpoint_md5", "arch", "train")
        if all(saved.get(k) == conf[k] for k in keys):
            if verbose:
                print(f"{cut}/SQN: reutilizado", flush=True)
            return per_user, saved
    t0 = time.time()
    rec.fit(d)                               # carga los pesos (red `a` del Double Q)
    rec.set_history(d.history_csr)
    per_user, recs = evaluate(rec, d, k=K, batch=1000, verbose=verbose, suite="legacy")
    conf.update(seconds=time.time() - t0, device=rec.device)
    save_run(out, d.eval_user_idx, recs, per_user, conf)
    if verbose:
        print(f"{cut}/SQN: {aggregate(per_user, K)}", flush=True)
    return per_user, conf


def paired(a, b, col, seed=0, n_boot=N_BOOT):
    """Diferencia media por usuario (b − a) en `col` con IC 95 % por bootstrap sobre usuarios."""
    m = a[["user_idx", col]].merge(b[["user_idx", col]], on="user_idx", suffixes=("_a", "_b")).dropna()
    diff = (m[f"{col}_b"] - m[f"{col}_a"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"mean": float(diff.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(diff)),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def stability(cfg, conf, hist):
    """Criterio de F6.3 con la lectura de F6.4 / td_study: sin divergencia, Q p99 ≤ tol × cota, Q deja de crecer."""
    t, sq = conf["train"], cfg["sequential"]["sqn"]
    reward, gamma = t["reward"], t["gamma"]
    rs, ts = sq["reward_study"], sq["td_study"]
    s = summarize("SQN", reward, {"best": hist.get("best")}, hist, gamma, rs["q_bound_tol"], NAN, 1.0, NAN,
                  t.get("target_every") if t.get("double_q", "target") == "target" else None)
    qs = epoch_q(s["records"])
    g = last_growth(qs)
    er = [r["reward_mean"] for r in s["records"] if r.get("reward_mean") is not None]
    s.update(qs=qs, growth=g, stops=bool(np.isfinite(g) and g < ts["max_last_growth"]),
             tol=rs["q_bound_tol"], max_growth=ts["max_last_growth"],
             q_mean_expected=float(np.mean(er)) / (1 - gamma) if er else NAN)   # E[r] de los batches de train
    s["ok"] = bool(s["stable"] and s["stops"])
    return s


def fig_training(st, sas_hist, sqn_hist, sub, name="fig18_sqn_final"):
    """Izquierda: Q(s,a) medio y p99 por paso con la cota. Derecha: nDCG@10 de val por actualizaciones por red."""
    fig, (a1, a2) = new_fig(11.0, 4.0, ncols=2)
    rec = st["records"]
    x, y = _series(rec, "q_sa_mean")
    a1.plot(x, y, color=SERIES[0], lw=1.6, label="Q(s,a) medio")
    x, y = _series(rec, "q_sa_p99")
    a1.plot(x, y, color=SERIES[1], lw=1.2, label="Q(s,a) p99")
    _epoch_lines(a1, rec)
    a1.axhline(st["bound"], color=NEUTRAL, lw=1.2, ls="--", label="cota r_max / (1 − γ)")
    a1.axhline(st["q_mean_expected"], color=NEUTRAL, lw=1.0, ls=":", label="E[r] / (1 − γ)")
    a1.set_ylim(bottom=0)
    a1.set_title("Escala de Q (red que aprende en cada paso)", color=TEXT, fontsize=9.5, loc="left")
    a1.set_xlabel("paso de entrenamiento (punteado = fin de época)", color=TEXT2, fontsize=8.5)
    a1.set_ylabel("Q", color=TEXT2, fontsize=8.5)
    a1.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="lower right")
    for hist, label, per, color in ((sas_hist, "SASRec", 1.0, NEUTRAL), (sqn_hist, "SQN (cada red, ½ por época)", 0.5,
                                                                          SERIES[0])):
        ep = pd.DataFrame(hist["epochs"])
        a2.plot((ep.epoch + 1) * per, ep.ndcg, color=color, lw=1.6, marker="o", ms=3, label=label)
        b = hist["best"]
        a2.plot([(b["epoch"] + 1) * per], [b["ndcg"]], marker="o", ms=7, mfc="none", mec=color, mew=1.5)
    a2.set_title("nDCG@10 de val por época (5.000 usuarios)", color=TEXT, fontsize=9.5, loc="left")
    a2.set_xlabel("actualizaciones por red, en épocas de SASRec (círculo = mejor época)", color=TEXT2, fontsize=8.5)
    a2.set_ylabel("nDCG@10", color=TEXT2, fontsize=8.5)
    a2.legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="lower right")
    return finish(fig, name, "SQN final (F6.3): estabilidad y calidad durante el entrenamiento", sub)


def run(cfg=None, reuse=True, figs=True, verbose=True):
    cfg = cfg or load_config()
    ck = checkpoint_dir(cfg)
    sqn_conf = json.loads((ck / "config.json").read_text())
    sqn_hist = json.loads((ck / "history.json").read_text())
    sas_hist = json.loads((sasrec_dir(cfg) / "history.json").read_text())
    per_user, confs = {}, {}
    for cut in CUTS:
        sas, _ = evaluate_sasrec(cfg, cut, reuse, verbose)
        sqn, confs[cut] = evaluate_sqn(cfg, cut, reuse, verbose)
        per_user[cut] = {"SASRec": sas, "SQN": sqn}
    summary = {c: pd.DataFrame({m: aggregate(pu, K) for m, pu in models.items()}).T for c, models in per_user.items()}
    for s in summary.values():
        s.index.name = "Modelo"
    pair = {c: {col: paired(per_user[c]["SASRec"], per_user[c]["SQN"], col) for col in ("ndcg", "recall", "arp")}
            for c in CUTS}
    st = stability(cfg, sqn_conf, sqn_hist)
    t = sqn_conf["train"]
    sel = cfg["sequential"]["selected"]
    sub = (f"SQN W={sel['window']} d={sel['d']} · Double Q del paper (ADR-008) · descubrir {t['reward']['discover']:g}"
           f" / re-escucha {t['reward']['relisten']:g} · γ {t['gamma']:g} · {t['n_train_users']:,} usuarios · corte val")
    paths = [fig_training(st, sas_hist, sqn_hist, sub)] if figs else []
    cols = [f"nDCG@{K}", f"Recall@{K}", "Median %ΔMedian", f"ARP@{K}"]
    n = int(summary["test"]["usuarios"].iloc[0])

    L = []
    w = L.append
    w("# SQN final frente al baseline secuencial (F6.3)\n")
    w(f"_Generado por `src/report/sqn_eval.py` (k={K}). Protocolo: "
      "[ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md). Todas las cifras salen del código._\n")
    w("## Modelo\n")
    w(f"- **Objetivo:** L = L_s + L_Q, sin peso extra en L_Q. El TD usa el Double Q del Algoritmo 1 de Xin et al. "
      f"(2020): dos redes que se alternan con una moneda y nunca se copian "
      f"([ADR-008](../docs/decisions/ADR-008-double-q-sqn.md)). Recomienda la cabeza supervisada de la red `a`.")
    w(f"- **Recompensa (ADR-002):** descubrir {t['reward']['discover']:g}; descubrir y volver a escuchar en train "
      f"{t['reward']['relisten']:g}. γ = {t['gamma']:g}, así que la cota de Q es {st['bound']:g}. Es la candidata B "
      "de [`sqn_stability.md`](sqn_stability.md), pasa el filtro rehecho con este objetivo TD "
      "([`sqn_stability_paper.md`](sqn_stability_paper.md)) y es la candidata conservadora de [`sqn_hparams.md`](sqn_hparams.md); "
      "se eligió en val.")
    w(f"- **Entrenamiento:** la arquitectura, el lr y el batch son los de SASRec (F5.3), con {t['n_train_users']:,} "
      f"usuarios. Se entrenó hasta {t['max_epochs']} épocas con paciencia {t['patience']}: el doble que SASRec, "
      f"porque cada red recibe la mitad de las actualizaciones. Mejor época: {sqn_hist['best']['epoch'] + 1} de "
      f"{len(sqn_hist['epochs'])} ({sqn_hist['status']}), en {sqn_hist.get('seconds', 0) / 3600:.1f} h.")
    w(f"- **Checkpoint:** `{confs['test']['checkpoint']}` (md5 `{confs['test']['checkpoint_md5'][:12]}…`).\n")

    w("## Estabilidad (criterio de F6.3)\n")
    w("La lectura es la de F6.4 y `td_study`, fijada antes de entrenar. Se mide en la última época, con la "
      "instrumentación de `history.json -> monitor`.\n")
    rows = [
        ("Divergencia de la pérdida", "no" if st["status"] != "diverged" else "**sí**", "no"),
        ("Q p99 / cota", _f(st["q99_ratio"]), f"≤ {st['tol']:g}"),
        ("Q(s,a) medio en la última época", _f(st["q_sa_mean"]), f"E[r]/(1−γ) ≈ {st['q_mean_expected']:.2f}"),
        ("Crecimiento de Q(s,a) medio en la última época", _f(st["growth"], "{:+.1%}"), f"< {st['max_growth']:.0%}"),
        ("Q(s,a) máximo en todo el entrenamiento", _f(st["q_max"]), "informativo"),
        ("Brecha entre la red que elige a* y la que lo evalúa", _f(st["gap"], "{:.3f}"), "informativo"),
        ("‖∇L_Q‖ / ‖∇L_s‖ en el codificador (mediana)", _f(st["grad_ratio"]), "informativo"),
    ]
    w(_tbl(pd.DataFrame(rows, columns=["Medida", "SQN", "Criterio"]).set_index("Medida"), fmt="{}") + "\n")
    w(f"Q(s,a) medio por época: {' → '.join(f'{q:.2f}' for q in st['qs'])}.\n")
    w(f"**Veredicto: {'cumple' if st['ok'] else 'NO cumple'}** el criterio de estabilidad "
      f"(sin divergencia, Q p99 ≤ {st['tol']:g} × cota y Q deja de crecer).\n")

    w("## Corte test (resultado oficial)\n")
    w(f"**{n:,} usuarios**, los mismos que SASRec en F5.4. Se corre una sola vez, con la configuración ya cerrada "
      "en val; no se usó para elegir nada.\n")
    w(_tbl(summary["test"][cols]) + "\n")
    w("## Corte val\n")
    w(_tbl(summary["val"][cols]) + "\n")

    w("## Diferencia SQN − SASRec por usuario\n")
    w(f"Media de la diferencia por usuario, con IC 95 % por bootstrap ({N_BOOT} remuestreos de usuarios). Es una "
      "lectura preliminar: el test pareado del proyecto es F4.4.\n")
    prow = []
    for c in CUTS:
        for col, lab, fmt in (("ndcg", f"nDCG@{K}", "{:+.4f}"), ("recall", f"Recall@{K}", "{:+.4f}"),
                              ("arp", f"ARP@{K}", "{:+,.0f}")):
            p = pair[c][col]
            base = summary[c].loc["SASRec", lab]
            prow.append({"Corte": c, "Métrica": lab, "SQN − SASRec": fmt.format(p["mean"]),
                         "relativo": f"{p['mean'] / base:+.1%}" if base else "—",
                         "IC 95 %": f"[{fmt.format(p['lo'])}, {fmt.format(p['hi'])}]",
                         "excluye 0": "sí" if p["excludes_zero"] else "no"})
    w(_tbl(pd.DataFrame(prow).set_index("Corte"), fmt="{}") + "\n")
    d_test = summary["test"].loc["SQN", "Median %ΔMedian"] - summary["test"].loc["SASRec", "Median %ΔMedian"]
    w(f"Median %ΔMedian es una mediana entre usuarios, sin diferencia pareada. En test cambia {d_test:+.1f} pp. Como "
      "referencia de ruido, en F6.4 cinco semillas de SASRec (1.000 usuarios) variaron esta métrica con desviación "
      "estándar 4,1 pp ([`sqn_td_variants.md`](sqn_td_variants.md)).\n")

    w("## Por tercil de mainstreaminess (corte test)\n")
    bygroup = {m: aggregate_by_group(pu, K) for m, pu in per_user["test"].items()}
    for metric in ("Median %ΔMedian", f"nDCG@{K}"):
        g = pd.DataFrame({m: bygroup[m][metric] for m in bygroup}).T[list(GROUPS)]
        g.index.name = "Modelo"
        w(f"**{metric}**\n")
        w(_tbl(g, fmt="{:+,.1f}%" if "%" in metric else "{:.4f}") + "\n")
    w("Los terciles están confundidos con el largo del historial (ver [`stratified.md`](stratified.md)).\n")

    if paths:
        w("## Entrenamiento\n")
        for pth in paths:
            w(f"![{pth.stem}](figures/{pth.name})\n")
    w("## Límites\n")
    w("- Es una semilla. Las diferencias de nDCG@10 de pocos puntos porcentuales pueden ser ruido de entrenamiento: "
      "con 1.000 usuarios, dos semillas de SASRec comparten solo ~41 % del top-10. El bootstrap mide la "
      "variación entre usuarios, no entre entrenamientos.")
    w("- La cabeza Q no recomienda: solo actúa a través del codificador compartido. Si el SQN cambia o no el Top-K "
      "por la recompensa lo estudia F7 (ADR-004).")
    w(f"- Evaluación en `{confs['test'].get('device', '?')}`; {confs['test'].get('seconds', 0):.0f} s (test) y "
      f"{confs['val'].get('seconds', 0):.0f} s (val), cuando se calculó.\n")
    out = ROOT / cfg["paths"]["reports"] / "sqn_eval.md"
    out.write_text("\n".join(L))
    return out, summary, st


if __name__ == "__main__":
    path, s, st = run()
    print(path)
    print("estable:", st["ok"])
    for c, df in s.items():
        print(f"\n== {c}\n{df.to_string()}")
