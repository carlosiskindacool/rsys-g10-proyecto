"""Variantes del objetivo TD de SQN: ¿se corrige el crecimiento de Q de F6.4? -> reports/sqn_td_variants.md.

En F6.4 (`reports/sqn_stability.md`) Q(s,a) medio sube un escalón en cada sincronización de la red target y no
converge con ninguna recompensa, ni siquiera con el placebo. Hay dos hipótesis:

- `paper`: el Double Q de F6.2 no es el de Xin et al. (2020, Algoritmo 1). Allí hay dos redes que aprenden y se
  alternan, y nunca se copian. Aquí, en cambio, una copia congelada vuelve a ser igual a la online cada
  `target_every` pasos, y justo después la red que evalúa a* tiene el mismo error que la que lo eligió.
- `top10`: el max sobre ~56k ítems elige ítems cuyo Q casi no se entrenó. Se restringe a* al top-10 de la
  cabeza supervisada en s_{t+1} (idea de discrete BCQ, Fujimoto et al. 2019).

Cada variante se entrena con las candidatas `td_study.candidates` y sus placebos, con el mismo protocolo, la
misma referencia SASRec y el mismo ruido de semilla que F6.4. `actual` reutiliza las corridas de F6.4. Con
`swap` cada red recibe ~la mitad de las actualizaciones, así que se repite con el doble de épocas
(`double_epochs`, solo las candidatas). **No elige la ruta:** marca qué variantes cumplen la lectura fijada
antes de ver los resultados.

    python -m src.report.sqn_td_variants [--variants paper top10] [--no-report]

`--variants` entrena solo esas variantes (para correrlas en paralelo); el reporte necesita todas.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.persist import load_topk
from ..models.sequential import SequenceStore
from ..models.sequential.train import resolve_device, samples, train_config
from ..viz import NEUTRAL, SERIES, TEXT, TEXT2, finish, new_fig
from . import sasrec_hparams
from .h1_results import _tbl
from .sqn_stability import NAN, _epoch_lines, _f, _series, attribution, overlap, reward_analysis, run_or_reuse, \
    summarize, tag, topk_row

NAMES = {"actual": "actual (F6.2: copia sincronizada)", "paper": "paper (dos redes alternadas)",
         "top10": "top-10 (max restringido)"}


def suffix(v):
    """Sufijo del nombre de la corrida: vacío para la variante de F6.2 (reutiliza las corridas de F6.4)."""
    s = "" if v.get("double_q", "target") == "target" else f"_{v['double_q']}"
    return s + (f"_top{v['next_topk']}" if v.get("next_topk") else "")


def epoch_q(records):
    """Q(s,a) medio del último registro de cada época."""
    by = {}
    for r in records:
        if r.get("q_sa_mean") is not None:
            by[r["epoch"]] = r["q_sa_mean"]
    return [by[e] for e in sorted(by)]


def last_growth(qs):
    """Cuánto subió Q(s,a) medio en la última época, relativo a su valor final."""
    return (qs[-1] - qs[-2]) / abs(qs[-1]) if len(qs) > 1 and qs[-1] else NAN


def noise_test(cand, placebos, seeds, mult):
    """¿El desplazamiento de una métrica por el contenido de la recompensa se distingue del ruido?

    `cand`: valor de la candidata; `placebos`: valores de sus placebos (otras permutaciones); `seeds`: valores
    de SASRec con distintas semillas (incluida la base). Distinguible si |cand − media(placebos)| > mult × sd
    entre semillas y la candidata queda fuera del rango de los placebos.
    """
    pl, sd = np.asarray(placebos, float), float(np.std(seeds, ddof=1)) if len(seeds) > 1 else NAN
    effect = cand - pl.mean()
    outside = bool(cand < pl.min() or cand > pl.max())
    return {"effect": effect, "sd": sd, "placebo_mean": float(pl.mean()), "placebo_min": float(pl.min()),
            "placebo_max": float(pl.max()), "outside": outside,
            "distinct": bool(np.isfinite(sd) and abs(effect) > mult * sd and outside)}


def run(cfg=None, variants=None, limit=None, out=None, figs=True, report=True, verbose=True):
    cfg = cfg or load_config()
    seq, sq = cfg["sequential"], cfg["sequential"]["sqn"]
    rs, ts = sq["reward_study"], sq["td_study"]
    sel, gamma, every = seq["selected"], sq["gamma"], sq["target_every"]
    todo = list(ts["variants"]) if variants is None else list(variants)
    d = load_temporal_dataset("val", cfg)
    assert d.cut == "val"                                     # el corte test no se toca
    runs = processed_dir(cfg) / "runs" / "temporal" / "val"
    lim = "" if limit is None else f"_lim{limit}"

    def tcfg_for(epochs):
        return train_config(cfg, lr=sel["lr"], batch_size=sel["batch_size"], n_train_users=rs["n_users"],
                            max_epochs=epochs, patience=rs["patience"], limit=limit)

    tcfg = tcfg_for(rs["max_epochs"])
    store = SequenceStore.load(cfg, users=samples(cfg, tcfg)[0])
    p = float((store.relistens() > 0).mean())
    prior = {a["name"]: a for a in reward_analysis(p, {c: rs["candidates"][c] for c in ts["candidates"]}, gamma)}

    sp = sasrec_hparams.base_params(cfg)                      # referencia y ruido: los mismos de F6.4
    sp.update(lr=sel["lr"], batch_size=sel["batch_size"])
    ref_tag = sasrec_hparams.tag(sp, rs["n_users"]) + lim
    noise_tag = ref_tag + f"_s{rs['noise_seed']}"
    s_conf, _ = sasrec_hparams.run_or_reuse(cfg, d, sp, tcfg, runs / ref_tag, verbose)
    sasrec_hparams.run_or_reuse(cfg, d, sp, {**tcfg, "seed": rs["noise_seed"]}, runs / noise_tag, verbose)
    ref = (s_conf.get("best") or {}).get("ndcg", NAN)

    plan = []                                                  # (variante, candidata, tipo, épocas)
    for v in todo:
        for c in ts["candidates"]:
            plan += [(v, c, "cand", rs["max_epochs"]), (v, c, "placebo", rs["max_epochs"])]
            if v in ts.get("double_epochs", []):
                plan.append((v, c, "cand", 2 * rs["max_epochs"]))
    done = {}
    for v, c, kind, ep in plan:
        var = ts["variants"][v]
        reward = dict(rs["candidates"][c])
        name = c if kind == "cand" else f"{c}_placebo{rs['placebo_seed']}"
        if kind == "placebo":
            reward["placebo_seed"] = rs["placebo_seed"]
        t = tag(name, rs["candidates"][c], gamma, every, rs["n_users"]) + suffix(var) + \
            ("" if ep == rs["max_epochs"] else f"_ep{ep}") + lim
        td = {"double_q": var["double_q"], "next_topk": var["next_topk"]}
        conf, hist = run_or_reuse(cfg, d, reward, tcfg_for(ep), runs / t, verbose, **td)
        done[(v, c, kind, ep)] = (conf, hist, runs / t)
    seed_tags = {tcfg["seed"]: ref_tag}
    pl_tags = {}
    if "actual" in todo or report:                            # dispersión del ruido (variante actual)
        for sd in ts.get("noise_seeds", []):
            seed_tags[sd] = ref_tag + f"_s{sd}"
            sasrec_hparams.run_or_reuse(cfg, d, sp, {**tcfg, "seed": sd}, runs / seed_tags[sd], verbose)
        for c in ts["candidates"]:
            for ps in ts.get("placebo_seeds", []):
                t = tag(f"{c}_placebo{ps}", rs["candidates"][c], gamma, every, rs["n_users"]) + lim
                run_or_reuse(cfg, d, {**rs["candidates"][c], "placebo_seed": ps}, tcfg, runs / t, verbose)
                pl_tags[(c, ps)] = t
    if not report:
        return None

    ref_users, ref_recs = load_topk(runs / ref_tag)
    n_items = len(d.items)
    ref_row = topk_row("SASRec", "ref", runs / ref_tag, ref_users, ref_recs, n_items)
    noise_row = topk_row("SASRec s43", "noise", runs / noise_tag, ref_users, ref_recs, n_items)
    rows = []
    for (v, c, kind, ep), (conf, hist, rd) in done.items():
        if kind != "cand":
            continue
        var = ts["variants"][v]
        reward = rs["candidates"][c]
        s = summarize(c, reward, conf, hist, gamma, rs["q_bound_tol"], ref, rs["max_ndcg_drop"], prior[c]["var"],
                      every if var["double_q"] == "target" else None)
        qs = epoch_q(hist["monitor"]["records"])
        row = {"variant": v, "cand": c, "epochs_max": ep, "s": s, "qs": qs, "growth": last_growth(qs),
               "q_ref": prior[c]["q_mean"]}
        row["stops"] = bool(np.isfinite(row["growth"]) and row["growth"] < ts["max_last_growth"])
        if ep == rs["max_epochs"]:
            cand = topk_row(f"{c}·{v}", "cand", rd, ref_users, ref_recs, n_items)
            pl = topk_row(f"{c}·{v}′", "placebo", done[(v, c, "placebo", ep)][2], ref_users, ref_recs, n_items)
            row["attr"] = attribution([cand], {pl["label"]: pl}, noise_row, ref_row)[0]
            row["cand_row"], row["pl_row"] = cand, pl
        rows.append(row)

    # dispersión del ruido: varias semillas de SASRec y varias permutaciones del placebo (variante actual)
    seed_rows = {sd: topk_row(f"SASRec s{sd}", "noise", runs / t, ref_users, ref_recs, n_items)
                 for sd, t in seed_tags.items()}
    seed_delta = [r["delta"] for r in seed_rows.values()]
    seed_change = [1 - overlap(a["recs"], b["recs"])[0] for a, b in itertools.combinations(seed_rows.values(), 2)]
    disp = []
    for c in ts["candidates"]:
        cand = next((r["cand_row"] for r in rows if r["variant"] == "actual" and r["cand"] == c and "cand_row" in r),
                    None)
        if cand is None or not pl_tags:
            continue
        pls = [topk_row(f"{c}′{ps}", "placebo", runs / pl_tags[(c, ps)], ref_users, ref_recs, n_items)
               for ps in ts["placebo_seeds"]]
        nt = noise_test(cand["delta"], [x["delta"] for x in pls], seed_delta, ts["noise_sd_mult"])
        disp.append({"cand": c, "cand_delta": cand["delta"], "pl": [x["delta"] for x in pls],
                     "pl_change": [1 - overlap(cand["recs"], x["recs"])[0] for x in pls], **nt})

    sub = (f"SQN W={sel['window']} d={sel['d']} · γ {gamma:g} · {rs['n_users']:,} usuarios de train, "
           f"hasta {rs['max_epochs']} épocas · corte val")
    paths = [fig_q(rows, ts, sub)] if figs else []

    L = []
    w = L.append
    w("# Variantes del objetivo TD de SQN\n")
    w("_Generado por `src/report/sqn_td_variants.py`. Corte `val`; el corte `test` no se consulta. **Este reporte "
      "no elige la ruta**: marca qué variantes cumplen la lectura fijada en `config/data.yaml -> "
      "sequential.sqn.td_study` antes de ver los resultados._\n")
    w("## Pregunta\n")
    w("En [F6.4](sqn_stability.md) Q(s,a) medio sube un escalón en cada sincronización de la red target y no "
      "converge con ninguna recompensa, ni con el placebo. ¿Lo corrige el objetivo TD?\n")
    w("- **actual**: F6.2. La red target es una copia congelada que cada "
      f"{every} pasos vuelve a ser igual a la online. Justo después de copiar, la red que evalúa a\\* tiene el "
      "mismo error que la que lo eligió.")
    w("- **paper**: Double Q como en Xin et al. (2020, Algoritmo 1). Dos redes aprenden y una moneda decide en "
      "cada paso cuál aprende y elige a\\*; la otra lo evalúa. Nunca se copian. Recomienda la red `a`. Cada red "
      "recibe ~la mitad de las actualizaciones, por eso también se corre con el doble de épocas.")
    w("- **top-10**: la copia de F6.2, pero a\\* se busca solo entre los 10 ítems que la cabeza supervisada "
      "recomendaría en s_{t+1}, no entre ~56k (idea de discrete BCQ, Fujimoto et al. 2019).\n")
    w(f"Protocolo de F6.4: {rs['n_users']:,} usuarios, hasta {rs['max_epochs']} épocas (patience "
      f"{rs['patience']}), una semilla, validación en los mismos {seq['val_users']:,} usuarios. Candidatas "
      f"{', '.join(ts['candidates'])} de F6.4 y sus placebos. SASRec con el mismo protocolo: nDCG@10 "
      f"**{_f(ref, '{:.4f}')}**. Dispositivo `{resolve_device(seq['train']['device'])}`.\n")
    w("**Lectura fijada antes de ver resultados:**\n")
    w(f"1. **Q dejó de crecer**: Q(s,a) medio sube menos de {ts['max_last_growth']:.0%} en la última época.")
    w(f"2. **Estable**: además, Q p99 ≤ {rs['q_bound_tol']:g} × cota (r_max / (1 − γ)), como en F6.4.")
    w(f"3. **No degrada**: nDCG@10 ≥ {1 - rs['max_ndcg_drop']:.0%} del de SASRec.")
    w("4. **La recompensa mueve el Top-K**: el top-10 que cambia entre candidata y placebo supera al que cambia "
      "entre dos semillas de SASRec.\n")

    w("## Estabilidad de Q y calidad\n")
    t = pd.DataFrame([{
        "Variante": NAMES.get(r["variant"], r["variant"]) + ("" if r["epochs_max"] == rs["max_epochs"]
                                                              else f", {r['epochs_max']} épocas"),
        "Candidata": r["cand"], "nDCG@10": _f(r["s"]["ndcg"], "{:.4f}"),
        "vs SASRec": _f(r["s"]["ndcg"] / ref - 1 if ref else NAN, "{:+.1%}"), "Épocas": r["s"]["epochs"],
        "Q(s,a) medio por época": " → ".join(f"{q:.2f}" for q in r["qs"]),
        "sube en la última época": _f(r["growth"], "{:+.1%}"), "E[r]/(1−γ)": _f(r["q_ref"]),
        "Q p99 / cota": _f(r["s"]["q99_ratio"]), "gap online−evaluadora": _f(r["s"]["gap"], "{:.3f}"),
        "L_Q": _f(r["s"]["L_Q"], "{:.3f}"), "‖∇L_Q‖/‖∇L_s‖": _f(r["s"]["grad_ratio"]),
        "deja de crecer": "sí" if r["stops"] else "**no**", "estable": "sí" if r["s"]["stable"] else "**no**",
        "no degrada": "sí" if r["s"]["keeps"] else "**no**"} for r in rows]).set_index("Variante")
    w(_tbl(t, fmt="{}") + "\n")
    w("`E[r]/(1−γ)` es el Q medio que predice el análisis previo de F6.4 si a\\* valiera lo mismo que la acción "
      "tomada; un Q bien estimado puede quedar algo arriba (el max elige lo mejor), pero nunca sobre la cota. "
      "`gap online−evaluadora`: cuánto más vale a\\* para la red que lo eligió que para la que lo evalúa.\n")

    w("## ¿La recompensa mueve el Top-K?\n")
    att = [r for r in rows if "attr" in r]
    nz = att[0]["attr"]["change"][1] if att else NAN
    t = pd.DataFrame([{
        "Variante": NAMES.get(r["variant"], r["variant"]), "Candidata": r["cand"],
        "solapamiento con SASRec": f"{r['cand_row']['overlap']:.1%}",
        "top-10 que cambia vs placebo": f"{r['attr']['change'][0]:.1%}" + (" ✓" if r["attr"]["change"][2] else ""),
        "%ΔMedian: total": f"{r['attr']['split']['delta'][0]:+.1f}",
        "%ΔMedian: escala (placebo)": f"{r['attr']['split']['delta'][1]:+.1f}",
        "%ΔMedian: contenido": f"{r['attr']['split']['delta'][2]:+.1f}" + (" ✓" if r["attr"]["delta"][2] else ""),
        "nDCG@10 placebo": f"{r['pl_row']['ndcg']:.4f}"} for r in att]).set_index("Variante")
    w(_tbl(t, fmt="{}") + "\n")
    w(f"Ruido de semilla (SASRec semilla {rs['noise_seed']} vs base): cambia {nz:.1%} del top-10; %ΔMedian "
      f"{noise_row['delta'] - ref_row['delta']:+.1f} pp. Columnas de %ΔMedian en puntos porcentuales frente a "
      "SASRec: total = candidata − SASRec, escala = placebo − SASRec, contenido = candidata − placebo. `✓`: supera "
      "al ruido de semilla (un solo par de semillas, regla de F6.4.1). Una semilla por corrida: es una señal, no "
      "una prueba; la sección siguiente lo revisa con más semillas.\n")

    if disp:
        w("## ¿El desplazamiento de popularidad es ruido?\n")
        w(f"Con un solo par de semillas, el contenido de B y C movía %ΔMedian ~5 pp frente a un ruido de 2,7 pp. "
          f"Aquí el ruido se estima con {len(seed_rows)} semillas de SASRec y {len(ts['placebo_seeds'])} "
          "permutaciones del placebo de cada candidata (variante actual).\n")
        t = pd.DataFrame([{"SASRec semilla": sd, "nDCG@10": f"{r['ndcg']:.4f}", "%ΔMedian": f"{r['delta']:+.1f}",
                           "top-10 compartido con la base": f"{r['overlap']:.1%}"}
                          for sd, r in seed_rows.items()]).set_index("SASRec semilla")
        w(_tbl(t, fmt="{}") + "\n")
        w(f"Entre semillas de SASRec, %ΔMedian tiene desviación estándar **{np.std(seed_delta, ddof=1):.1f} pp** "
          f"(rango {min(seed_delta):+.1f} a {max(seed_delta):+.1f}), y dos semillas cambian en promedio "
          f"{np.mean(seed_change):.1%} del top-10 (rango {min(seed_change):.1%}–{max(seed_change):.1%}).\n")
        t = pd.DataFrame([{
            "Candidata": x["cand"], "%ΔMedian candidata": f"{x['cand_delta']:+.1f}",
            "%ΔMedian placebos": " / ".join(f"{v:+.1f}" for v in x["pl"]),
            "contenido (cand − media placebos)": f"{x['effect']:+.1f}",
            f"{ts['noise_sd_mult']:g} × sd semillas": f"{ts['noise_sd_mult'] * x['sd']:.1f}",
            "fuera del rango de placebos": "sí" if x["outside"] else "no",
            "top-10 que cambia vs placebos": " / ".join(f"{v:.0%}" for v in x["pl_change"]),
            "distinguible del ruido": "**sí**" if x["distinct"] else "no"} for x in disp]).set_index("Candidata")
        w(_tbl(t, fmt="{}") + "\n")
        w(f"Regla fijada antes de correr estas semillas: distinguible si |contenido| > {ts['noise_sd_mult']:g} × sd "
          "entre semillas de SASRec y la candidata queda fuera del rango de sus placebos. Los placebos usan la "
          "semilla de entrenamiento de la candidata, así que su dispersión solo mide la permutación.\n")
    w("## Para decidir\n")
    for v in ts["variants"]:
        for ep in sorted({r["epochs_max"] for r in rows if r["variant"] == v}):
            rv = [r for r in rows if r["variant"] == v and r["epochs_max"] == ep]
            ok = [r["cand"] for r in rv if r["stops"] and r["s"]["stable"] and r["s"]["keeps"]]
            moves = [r["cand"] for r in rv if "attr" in r and r["attr"]["change"][2]]
            name = NAMES.get(v, v) + ("" if ep == rs["max_epochs"] else f", {ep} épocas")
            line = f"- **{name}**: cumple las tres condiciones (deja de crecer, estable, no degrada) en " \
                   f"{', '.join(ok) or 'ninguna candidata'}"
            if any("attr" in r for r in rv):
                line += f"; el top-10 cambia frente al placebo más que entre semillas en {', '.join(moves) or 'ninguna'}"
            w(line + ".")
    if disp:
        dist = [x["cand"] for x in disp if x["distinct"]]
        w(f"- El desplazamiento de %ΔMedian por el contenido de la recompensa (variante actual) es distinguible del "
          f"ruido en {', '.join(dist) or 'ninguna candidata'}.")
    w("- La ruta la decide el equipo (F6.3). `paper` vuelve al Algoritmo 1 de Xin et al. (2020); `top-10` se "
      "aparta del paper y agrega un hiperparámetro (k). Ambas cambian el objetivo TD de F6.2: la que se adopte "
      "va en un ADR.\n")
    if paths:
        w("## Figuras\n")
        for pth in paths:
            w(f"![{pth.stem}](figures/{pth.name})\n")
    w("## Limitaciones\n")
    w("- Muestra chica, pocas épocas y una semilla, igual que F6.4: diferencias de nDCG@10 de pocos puntos son "
      "ruido.")
    w("- En `paper` se evalúa solo la red `a`; el paper no dice con cuál de las dos recomienda.")
    w("- `top-10` usa un k fijo; discrete BCQ usa un umbral relativo a la probabilidad del ítem más probable.")
    w("- Lo que se adopte debe reentrenarse con 10.000 usuarios y revisarse con las curvas de F6.4.\n")
    out = Path(out) if out else ROOT / cfg["paths"]["reports"] / "sqn_td_variants.md"
    out.write_text("\n".join(L))
    return out


def fig_q(rows, ts, sub, name="fig17_sqn_td_variantes"):
    cands = list(dict.fromkeys(r["cand"] for r in rows))
    fig, axes = new_fig(11.0, 4.0, ncols=len(cands))
    axes = np.atleast_1d(axes).ravel()
    color = {v: SERIES[i % len(SERIES)] for i, v in enumerate(ts["variants"])}
    for ax, c in zip(axes, cands):
        rc = [r for r in rows if r["cand"] == c]
        for r in rc:
            x, y = _series(r["s"]["records"], "q_sa_mean")
            extra = r["epochs_max"] > min(x["epochs_max"] for x in rc)
            ax.plot(x, y, color=color[r["variant"]], lw=1.1 if extra else 1.7, ls="--" if extra else "-",
                    alpha=0.7 if extra else 1.0,
                    label=NAMES.get(r["variant"], r["variant"]) + (f", {r['epochs_max']} épocas" if extra else ""))
        base = next(r for r in rc if r["variant"] == "actual") if any(r["variant"] == "actual" for r in rc) else rc[0]
        _epoch_lines(ax, base["s"]["records"])
        ax.axhline(base["s"]["bound"], color=NEUTRAL, lw=1.2, ls="--", label="cota r_max / (1 − γ)")
        ax.axhline(base["q_ref"], color=NEUTRAL, lw=1.0, ls=":", label="E[r] / (1 − γ)")
        ax.set_ylim(bottom=0)
        rw = base["s"]
        ax.set_title(f"{c}: descubrir {rw['discover']:g} · re-escucha {rw['relisten']:g}", color=TEXT, fontsize=9.5,
                     loc="left")
        ax.set_xlabel("paso de entrenamiento (punteado = fin de época)", color=TEXT2, fontsize=8.5)
        ax.set_ylabel("Q(s,a) medio", color=TEXT2, fontsize=8.5)
    axes[-1].legend(frameon=False, fontsize=7.5, labelcolor=TEXT, loc="lower right")   # esquina libre
    return finish(fig, name, "Q(s,a) medio con cada objetivo TD", sub)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variants", nargs="+", help="entrena solo estas variantes (sin reporte si no son todas)")
    ap.add_argument("--limit", type=int, help="recorta cada época (solo para pruebas; cambia el nombre de las corridas)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    a = ap.parse_args()
    partial_run = a.variants is not None and set(a.variants) != set(load_config()["sequential"]["sqn"]["td_study"]["variants"])
    print(run(variants=a.variants, limit=a.limit, out=a.out, figs=not a.no_figs,
              report=not (a.no_report or partial_run)))
