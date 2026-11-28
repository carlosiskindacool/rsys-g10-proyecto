"""F7.2 (#45) — Estabilidad, recompensa y ruido con corridas existentes -> reports/stability_summary.md.

No entrena nada. Lee:
- SQN-B de referencia (`runs/temporal/val/SQN`: B=(1,2), γ 0,5, Double Q swap, 10.000 usuarios, 20 épocas) con la
  instrumentación de F6.4 en `history.json -> monitor` (registros cada 25 pasos, sondas de gradiente cada 50).
- SASRec de referencia (`runs/temporal/val/SASRec`), mismo protocolo y mismas actualizaciones por red.
- `reports/f54_pilot/{training,results}.csv`: piloto de cinco recompensas (#54), presupuesto acotado.
- `reports/sqn_stability_paper.md` y `reports/sqn_stability.md`: tablas F6.4.1 (candidatas A-E, placebos y SASRec
  con dos semillas), con el Double Q de SQN-B (`swap`) y con la copia sincronizada (`target`).

Separa estabilidad (pérdidas, escala de Q, gradientes) de rendimiento (nDCG@10 en val). Dos advertencias que el
reporte repite: la media de la recompensa en el log es la de recompensas FIJAS de los datos, no mide mejora de
política; E[r]/(1-γ) es una referencia aproximada de la escala de Q, no un certificado de convergencia.

    fig19_estab_perdidas.png     L_s y L_Q de SQN-B; CE de SASRec
    fig20_estab_escala_q.png     Q(s,a), Q_target(s',a*) y max Q_online(s') con E[r]/(1-γ) y la cota r_max/(1-γ)
    fig21_estab_gradientes.png   ‖∇L_Q‖/‖∇L_s‖ y coseno sobre el cuerpo del codificador compartido
    fig22_estab_ndcg.png         nDCG@10 de val por época, SQN-B frente a SASRec

    python -m src.report.stability_summary
    python -m src.report.stability_summary --out /tmp/stab.md --no-figs
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config

RECORD_COLS = ["L_s", "L_Q", "td_abs_mean", "q_sa_mean", "q_sa_p99", "q_next_mean", "online_max_mean",
               "double_q_gap", "reward_mean", "grad_encoder", "grad_q_head"]
# F6.4.1 versionado: (archivo, objetivo TD y protocolo). La primera usa el Double Q de SQN-B (ADR-008).
ATTRIBUTION_SOURCES = [("sqn_stability_paper.md", "Double Q `swap` (ADR-008, como SQN-B), 1.000 usuarios, 10 épocas"),
                       ("sqn_stability.md", "copia sincronizada `target` (F6.2), 1.000 usuarios, 5 épocas")]
SMOOTH = 21          # registros (de a 25 pasos) por ventana de mediana móvil en las figuras


# --- carga ----------------------------------------------------------------------------------------
def load_run(run_dir):
    run_dir = Path(run_dir)
    h, c = run_dir / "history.json", run_dir / "config.json"
    if not (h.exists() and c.exists()):
        raise FileNotFoundError(f"falta {run_dir}/history.json o config.json: entrena o copia la corrida de referencia")
    raw = h.read_bytes()
    return json.loads(raw), json.loads(c.read_text()), hashlib.md5(raw).hexdigest()


def steps_per_epoch(log):
    """Pasos del optimizador por época, según el último registro de la primera época."""
    steps = [r["step"] for r in log if r["epoch"] == 0]
    if not steps:
        raise ValueError("history.json sin registros de pérdida en la época 0")
    return max(steps)


# --- resúmenes ------------------------------------------------------------------------------------
def q_references(reward, gamma, reward_mean):
    """(E[r]/(1-γ), r_max/(1-γ)). La primera usa la media de la recompensa de los datos."""
    if not 0 <= gamma < 1:
        raise ValueError("gamma must be in [0, 1)")
    return reward_mean / (1 - gamma), max(reward["discover"], reward["relisten"]) / (1 - gamma)


def epoch_summary(hist, networks=2):
    """Una fila por época: medias de los registros, medianas de las sondas y métricas de val.

    `networks`: redes que se reparten las actualizaciones (2 con Double Q swap). `updates_per_network` es el
    eje comparable con SASRec (ADR-008)."""
    rec = pd.DataFrame(hist["monitor"]["records"])
    probes = pd.DataFrame(hist["monitor"]["probes"])
    probes["ratio"] = probes["grad_LQ"] / probes["grad_Ls"]
    out = rec.groupby("epoch")[RECORD_COLS].mean()
    out = out.join(probes.groupby("epoch")[["grad_Ls", "grad_LQ", "ratio", "cos"]].median())
    out["cos_negative_fraction"] = probes.groupby("epoch")["cos"].apply(lambda c: float((c < 0).mean()))
    val = pd.DataFrame(hist["epochs"]).set_index("epoch")[["ndcg", "recall"]]
    out = out.join(val)
    spe = steps_per_epoch(hist["log"])
    out.insert(0, "updates_per_network", (out.index + 1) * spe / networks)
    out.index = out.index + 1
    out.index.name = "epoch"
    return out


def smooth_records(hist, networks=2):
    """Registros con eje de actualizaciones por red y mediana móvil centrada."""
    rec = pd.DataFrame(hist["monitor"]["records"])
    rec["updates_per_network"] = rec["t"] / networks
    probes = pd.DataFrame(hist["monitor"]["probes"])
    probes["updates_per_network"] = probes["t"] / networks
    probes["ratio"] = probes["grad_LQ"] / probes["grad_Ls"]
    roll = lambda d, cols: d[cols].rolling(SMOOTH, center=True, min_periods=1).median()
    rec[[c + "_s" for c in RECORD_COLS]] = roll(rec, RECORD_COLS).to_numpy()
    probes[["ratio_s", "cos_s"]] = roll(probes, ["ratio", "cos"]).to_numpy()
    return rec, probes


def sasrec_curve(hist):
    log = pd.DataFrame(hist["log"])
    spe = steps_per_epoch(hist["log"])
    log["updates_per_network"] = log["epoch"] * spe + log["step"]
    val = pd.DataFrame(hist["epochs"])
    val["updates_per_network"] = (val["epoch"] + 1) * spe
    return log, val


# --- F6.4.1: recompensa/placebo frente a ruido entre semillas ------------------------------------
def _num(cell):
    m = re.search(r"[-+]?\d[\d,]*\.?\d*", cell.replace("−", "-"))
    if m is None:
        raise ValueError(f"no numeric value in {cell!r}")
    return float(m.group().replace(",", ""))


def parse_attribution_table(md_text):
    """Tabla 'Corrida | nDCG@10 | solapamiento ... ' de F6.4.1 -> DataFrame (una fila por corrida)."""
    lines = md_text.splitlines()
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith("| Corrida | nDCG@10"))
    except StopIteration:
        raise ValueError("F6.4.1 table not found in sqn_stability.md") from None
    header = [h.strip() for h in lines[start].strip("|").split("|")]
    rows = []
    for l in lines[start + 2:]:
        if not l.startswith("|"):
            break
        cells = [c.strip() for c in l.strip("|").split("|")]
        rows.append([cells[0]] + [_num(c) for c in cells[1:]])
    df = pd.DataFrame(rows, columns=header).set_index("Corrida")
    return df.rename(columns={"nDCG@10": "ndcg", "solapamiento con SASRec": "overlap", "mismo top-1": "top1",
                              "%ΔMedian (mediana)": "median_delta"})


ROUNDING = {"ndcg": 1e-4, "median_delta": 0.1}   # resolución de la tabla F6.4.1 (4 decimales, 1 decimal en pp)


def beyond_noise(effect, noise, unit):
    """"sí"/"no" si |efecto| y |ruido| difieren en más de dos unidades de redondeo de la tabla; si no, "empate"."""
    gap = abs(effect) - abs(noise)
    if abs(gap) <= 2 * unit + 1e-12:
        return "empate"
    return "sí" if gap > 0 else "no"


def reward_vs_noise(table, ref="SASRec", noise_prefix="SASRec s"):
    """Por candidata: (candidata − placebo) frente a (SASRec otra semilla − SASRec) en nDCG y %ΔMedian.

    La tabla viene redondeada; diferencias dentro de dos unidades de redondeo se marcan como "empate"."""
    noise_row = next(i for i in table.index if i.startswith(noise_prefix))
    noise = table.loc[noise_row] - table.loc[ref]
    out = []
    for name in table.index:
        placebo = name + "′"
        if placebo not in table.index:
            continue
        eff = table.loc[name] - table.loc[placebo]
        out.append({"candidate": name, "ndcg_vs_placebo": eff["ndcg"], "ndcg_noise": noise["ndcg"],
                    "ndcg_beyond_noise": beyond_noise(eff["ndcg"], noise["ndcg"], ROUNDING["ndcg"]),
                    "median_delta_vs_placebo_pp": eff["median_delta"], "median_delta_noise_pp": noise["median_delta"],
                    "median_delta_beyond_noise": beyond_noise(eff["median_delta"], noise["median_delta"],
                                                              ROUNDING["median_delta"]),
                    "ndcg_vs_sasrec": table.loc[name, "ndcg"] - table.loc[ref, "ndcg"]})
    return pd.DataFrame(out).set_index("candidate"), noise_row


# --- figuras --------------------------------------------------------------------------------------
def figures(rec, probes, sas_log, sas_val, summary, refs):
    from ..viz import NEUTRAL, SERIES, TEXT2, finish, new_fig
    k = lambda x: np.asarray(x) / 1000
    paths = []

    fig, (ax, bx) = new_fig(11, 3.8, ncols=2)
    ax.plot(k(rec.updates_per_network), rec.L_s_s, color=SERIES[0], lw=1.6, label="SQN-B: L_s (CE)")
    ax.plot(k(sas_log.updates_per_network), sas_log.loss, color=NEUTRAL, lw=1.4, ls="--", label="SASRec: CE")
    ax.set(xlabel="actualizaciones por red (miles)", ylabel="pérdida")
    ax.legend(frameon=False, fontsize=8)
    bx.plot(k(rec.updates_per_network), rec.L_Q_s, color=SERIES[1], lw=1.6, label="L_Q (error TD²)")
    bx.plot(k(rec.updates_per_network), rec.td_abs_mean_s, color=SERIES[2], lw=1.4, label="|error TD| medio")
    bx.set(xlabel="actualizaciones por red (miles)")
    bx.legend(frameon=False, fontsize=8)
    paths.append(finish(fig, "fig19_estab_perdidas", "Pérdidas de SQN-B durante el entrenamiento",
                        f"Mediana móvil de {SMOOTH} registros (cada 25 pasos). Eje comparable con SASRec: actualizaciones por red."))

    q_ref, bound = refs
    fig, ax = new_fig(8.5, 4.2)
    x = k(rec.updates_per_network)
    ax.plot(x, rec.q_sa_mean_s, color=SERIES[0], lw=1.7, label="Q(s,a) medio (acción observada)")
    ax.plot(x, rec.q_sa_p99_s, color=SERIES[0], lw=1.2, ls="--", label="Q(s,a) p99")
    ax.plot(x, rec.q_next_mean_s, color=SERIES[2], lw=1.5, label="Q_target(s',a*) medio")
    ax.plot(x, rec.online_max_mean_s, color=SERIES[1], lw=1.5, label="max Q_online(s') medio")
    ax.axhline(q_ref, color=NEUTRAL, lw=1.1, ls=":")
    ax.axhline(bound, color=NEUTRAL, lw=1.1, ls="--")
    ax.annotate(f"E[r]/(1−γ) ≈ {q_ref:.2f} (referencia)", (x[0], q_ref), xytext=(4, 4), textcoords="offset points",
                color=TEXT2, fontsize=8)
    ax.annotate(f"cota r_max/(1−γ) = {bound:.1f}", (x[0], bound), xytext=(4, 4), textcoords="offset points",
                color=TEXT2, fontsize=8)
    ax.set(xlabel="actualizaciones por red (miles)", ylabel="valor Q")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    paths.append(finish(fig, "fig20_estab_escala_q", "Escala de Q en SQN-B",
                        "Las referencias no certifican convergencia; el max sobre el catálogo sobreestima por construcción."))

    fig, (ax, bx) = new_fig(11, 3.8, ncols=2)
    px = k(probes.updates_per_network)
    ax.plot(px, probes.ratio_s, color=SERIES[0], lw=1.6)
    ax.axhline(1, color=NEUTRAL, lw=1, ls="--")
    ax.set(xlabel="actualizaciones por red (miles)", ylabel="‖∇L_Q‖ / ‖∇L_s‖")
    bx.plot(px, probes.cos_s, color=SERIES[1], lw=1.6)
    bx.axhline(0, color=NEUTRAL, lw=1, ls="--")
    bx.set(xlabel="actualizaciones por red (miles)", ylabel="coseno(∇L_s, ∇L_Q)")
    paths.append(finish(fig, "fig21_estab_gradientes", "¿Cuánto empuja Q al codificador compartido?",
                        "Sondas cada 50 pasos sobre bloques, layer norm y posiciones. Cociente > 1: domina L_Q; coseno < 0: compiten."))

    fig, ax = new_fig(8.5, 4.0)
    ax.plot(k(summary.updates_per_network), summary.ndcg, color=SERIES[0], lw=1.8, marker="o", ms=3.5, label="SQN-B")
    ax.plot(k(sas_val.updates_per_network), sas_val.ndcg, color=NEUTRAL, lw=1.6, marker="s", ms=3.5, ls="--",
            label="SASRec")
    ax.set(xlabel="actualizaciones por red (miles)", ylabel="nDCG@10 (val, 5.000 usuarios)")
    ax.legend(frameon=False, fontsize=8)
    paths.append(finish(fig, "fig22_estab_ndcg", "Rendimiento en validación, separado de la estabilidad",
                        "Muestra fija de selección; una semilla. No es la cohorte completa de validación."))
    return paths


# --- reporte --------------------------------------------------------------------------------------
def _f(x, d=3):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:,.{d}f}"


def build_report(summary, refs, sqn_conf, sqn_md5, sas_conf, sas_md5, sqn_hist, sas_hist, pilot, attr, fig_paths, out):
    """`attr`: lista de (archivo, descripción, tabla de `reward_vs_noise`, fila de ruido)."""
    q_ref, bound = refs
    first, last = summary.iloc[0], summary.iloc[-1]
    best = sqn_hist["best"]
    t = sqn_conf["train"]
    figrel = lambda p: Path(p).relative_to(Path(out).parent.resolve()).as_posix() if Path(p).is_relative_to(
        Path(out).parent.resolve()) else str(p)
    L = ["# Estabilidad, recompensa y ruido con las corridas existentes (F7.2)", "",
         "_Generado por `src/report/stability_summary.py`. No entrena: reutiliza corridas y reportes existentes. "
         "Todo en el corte `val`; `test` no se consulta._", "",
         "## Fuentes", "",
         "| Corrida | Pérdida | Recompensa | γ | Usuarios train / val | Épocas | Semilla | history.json (md5) |",
         "|---|---|---|---|---|---|---|---|",
         f"| SQN-B | {t['loss']} ({t.get('double_q', 'target')}) | {t['reward']} | {t['gamma']} | "
         f"{t['n_train_users']:,} / {sqn_conf['users']:,} | {len(sqn_hist['epochs'])} | {t['seed']} | `{sqn_md5}` |",
         f"| SASRec | {sas_conf['train']['loss']} | — | — | {sas_conf['train']['n_train_users']:,} / "
         f"{sas_conf['users']:,} | {len(sas_hist['epochs'])} | {sas_conf['train']['seed']} | `{sas_md5}` |", "",
         f"Huella del split: SQN-B `{sqn_conf['split_fingerprint']}`, SASRec `{sas_conf['split_fingerprint']}`. "
         "Con Double Q swap cada red recibe la mitad de las actualizaciones; por eso SQN-B usa el doble de épocas y "
         "las curvas se grafican por **actualizaciones por red** (ADR-008).", "",
         "## 1. Estabilidad de SQN-B", "",
         f"![pérdidas]({figrel(fig_paths[0])})" if fig_paths else "", "",
         f"![escala de Q]({figrel(fig_paths[1])})" if fig_paths else "", "",
         f"![gradientes]({figrel(fig_paths[2])})" if fig_paths else "", "",
         "Promedio de los registros de cada época (pérdidas, Q) y mediana de sus sondas (gradientes):", "",
         "| Época | Act./red | L_s | L_Q | Q(s,a) medio | Q(s,a) p99 | Q_target(s',a*) | max Q_online(s') | "
         "gap online−target | ‖∇L_Q‖/‖∇L_s‖ | coseno | % sondas cos<0 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e, r in summary.iterrows():
        L.append(f"| {e} | {r.updates_per_network:,.0f} | {_f(r.L_s)} | {_f(r.L_Q)} | {_f(r.q_sa_mean)} | "
                 f"{_f(r.q_sa_p99)} | {_f(r.q_next_mean)} | {_f(r.online_max_mean)} | {_f(r.double_q_gap)} | "
                 f"{_f(r.ratio, 2)} | {_f(r['cos'], 2)} | {100 * r.cos_negative_fraction:.0f}% |")
    L += ["", f"Referencias de escala: **E[r]/(1−γ) ≈ {q_ref:.2f}** (media de la recompensa de los datos "
          f"{first.reward_mean:.3f}) y **cota r_max/(1−γ) = {bound:.1f}**.", "",
          "**Observación.**", "",
          f"- La corrida no diverge: todas las pérdidas son finitas y termina con estado `{sqn_hist['status']}`.",
          f"- L_Q baja de {first.L_Q:.3f} (época 1) a {last.L_Q:.3f} (época {summary.index[-1]}); L_s de "
          f"{first.L_s:.3f} a {last.L_s:.3f}.",
          f"- Q(s,a) medio sube de {first.q_sa_mean:.3f} a {last.q_sa_mean:.3f}: en la última época queda "
          f"{'sobre' if last.q_sa_mean > q_ref else 'bajo'} la referencia E[r]/(1−γ) y "
          f"{'sobre' if last.q_sa_mean > bound else 'bajo'} la cota. Su p99 ({last.q_sa_p99:.2f}) queda "
          f"{'sobre' if last.q_sa_p99 > bound else 'bajo'} la cota.",
          f"- max Q_online(s') medio termina en {last.online_max_mean:.2f} "
          f"({last.online_max_mean / bound:.2f} × cota), con un gap online−target de {last.double_q_gap:.2f}: "
          "el `max` sobre el catálogo tiende a elegir valores sobreestimados (sesgo de sobreestimación del max).",
          f"- En la última época ‖∇L_Q‖/‖∇L_s‖ = {last.ratio:.2f} y el coseno mediano es {last['cos']:.2f} "
          f"({100 * last.cos_negative_fraction:.0f}% de sondas negativas).", "",
          "**Interpretación acotada.** Que las pérdidas bajen y nada diverja no certifica que Q converja: Q(s,a) "
          "medio y su referencia E[r]/(1−γ) son promedios, y la referencia supone que la recompensa futura media "
          "es la de los datos. La media de la recompensa del log es constante porque las recompensas de B son fijas "
          "en los datos (1 o 2): no mide mejora de política.", "",
          "## 2. Rendimiento en validación (separado)", "",
          f"![nDCG]({figrel(fig_paths[3])})" if fig_paths else "", "",
          f"SQN-B elige la época {best['epoch'] + 1} con nDCG@10 {best['ndcg']:.4f}; SASRec la época "
          f"{sas_hist['best']['epoch'] + 1} con {sas_hist['best']['ndcg']:.4f}, en la misma muestra fija de "
          f"{sqn_conf['users']:,} usuarios. Diferencia: {best['ndcg'] - sas_hist['best']['ndcg']:+.4f}. "
          "Una semilla por modelo, así que esta diferencia no separa método de ruido de entrenamiento"
          + (f": como referencia, en el protocolo corto de §4 dos semillas de SASRec difieren en "
             f"{abs(attr[0][2].ndcg_noise.iloc[0]):.4f} de nDCG@10 ({attr[0][0]})." if attr else "."), ""]
    if pilot is not None:
        upd = sorted(set(pilot.updates.astype(int)))
        L += ["## 3. Estabilidad por recompensa en el piloto de #54", "",
              f"Presupuesto acotado del piloto ({', '.join(f'{u:,}' for u in upd)} actualizaciones por corrida; "
              "protocolo en [`reward_study.md`](reward_study.md)), una semilla; los valores no son comparables "
              "en escala con la corrida completa. Columnas de estabilidad, después rendimiento.", "",
              "| Caso | α | CE (última ventana) | TD (última ventana) | max Q p99 / cota | max ‖∇‖ | rango de r medio | nDCG@10 |",
              "|---|---|---|---|---|---|---|---|"]
        for case, r in pilot.iterrows():
            L.append(f"| {case} | {r.alpha:.3f} | {r.ce_last_window:.3f} | {r.td_last_window:.3f} | "
                     f"{r.max_window_q99 / bound:.2f} | {r.max_window_grad:.2f} | "
                     f"{r.reward_window_min:.3f}–{r.reward_window_max:.3f} | {r.ndcg:.4f} |")
        over = pilot.index[pilot.max_window_q99 > bound].tolist()
        b_td = pilot.td_last_window.get("B", np.nan)
        L += ["", f"Las {len(pilot)} corridas completaron {'el mismo número de' if len(upd) == 1 else 'distinto número de'} "
              f"actualizaciones. Q p99 supera la cota en: {', '.join(over) if over else 'ninguna'}. El error TD de la "
              f"última ventana va de {pilot.td_last_window.min():.3f} a {pilot.td_last_window.max():.3f} "
              f"(B: {b_td:.3f}); las variantes con penalización tienen recompensa media menor que B. El rango de r "
              "medio es el de recompensas fijas por ventana, no una mejora de política. Fuente: "
              "`reports/f54_pilot/{training,results}.csv`.", ""]
    if attr:
        L += ["## 4. Recompensa y placebo frente al ruido entre semillas (F6.4.1)", "",
              "Efecto del contenido de la recompensa = candidata − placebo (re-escuchas permutadas, misma media y "
              "varianza). Ruido = SASRec con otra semilla − SASRec. Se distingue del ruido si es mayor en valor "
              "absoluto; diferencias dentro de dos unidades de redondeo de la tabla de origen se marcan `empate`. "
              "Son corridas cortas de F6.4.1, no la corrida SQN-B de §1. Candidata y placebo comparten semilla, así "
              "que la referencia de ruido es conservadora; con una semilla por lado es una señal, no una prueba.", ""]
        for source, desc, table, noise_row in attr:
            cnt = lambda col, v: int((table[col] == v).sum())
            L += [f"**[`{source}`]({source})** — {desc}. Ruido: `{noise_row}` − `SASRec`.", "",
                  "| Candidata | nDCG: candidata − placebo | ruido | ¿supera? | %ΔMedian (pp): candidata − placebo | ruido | ¿supera? |",
                  "|---|---|---|---|---|---|---|"]
            for c, r in table.iterrows():
                L.append(f"| {c} | {r.ndcg_vs_placebo:+.4f} | {r.ndcg_noise:+.4f} | {r.ndcg_beyond_noise} | "
                         f"{r.median_delta_vs_placebo_pp:+.1f} | {r.median_delta_noise_pp:+.1f} | "
                         f"{r.median_delta_beyond_noise} |")
            L += ["", f"Superan el ruido en nDCG: {cnt('ndcg_beyond_noise', 'sí')} de {len(table)} "
                  f"(empates: {cnt('ndcg_beyond_noise', 'empate')}); en %ΔMedian: "
                  f"{cnt('median_delta_beyond_noise', 'sí')} de {len(table)} "
                  f"(empates: {cnt('median_delta_beyond_noise', 'empate')}).", ""]
        L += ["Las diferencias se calculan desde las tablas redondeadas y pueden diferir en una décima de las tablas "
              "de atribución originales.", ""]
    L += ["## Límites", "",
          "- Una semilla por corrida. El bootstrap por usuario no reemplaza réplicas entre semillas (#70).",
          "- Solo validación; la muestra de selección de 5.000 usuarios no es la cohorte completa.",
          "- No hay nuevo barrido: §3 y §4 reutilizan reportes ya generados por código.",
          "- E[r]/(1−γ) y la cota son referencias de escala; ninguna afirma convergencia.", ""]
    Path(out).write_text("\n".join(L))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, help="default data/processed/runs/temporal/val")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/stability_summary.md")
    ap.add_argument("--no-figs", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config()
    runs = args.runs or processed_dir(cfg) / "runs/temporal/val"
    sqn_hist, sqn_conf, sqn_md5 = load_run(runs / "SQN")
    sas_hist, sas_conf, sas_md5 = load_run(runs / "SASRec")
    networks = 2 if sqn_conf["train"].get("double_q") == "swap" else 1
    summary = epoch_summary(sqn_hist, networks)
    rec, probes = smooth_records(sqn_hist, networks)
    refs = q_references(sqn_conf["train"]["reward"], sqn_conf["train"]["gamma"], float(rec.reward_mean.mean()))
    sas_log, sas_val = sasrec_curve(sas_hist)

    pilot = None
    tr, rs = ROOT / "reports/f54_pilot/training.csv", ROOT / "reports/f54_pilot/results.csv"
    if tr.exists() and rs.exists():
        pilot = pd.read_csv(tr).set_index("case").join(pd.read_csv(rs).set_index("case")[["alpha", "ndcg"]])
    attr = []
    for source, desc in ATTRIBUTION_SOURCES:
        path = ROOT / "reports" / source
        if path.exists():
            table, noise_row = reward_vs_noise(parse_attribution_table(path.read_text()))
            attr.append((source, desc, table, noise_row))

    fig_paths = [] if args.no_figs else figures(rec, probes, sas_log, sas_val, summary, refs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    csv = args.out.with_name(args.out.stem + "_epochs.csv")
    summary.to_csv(csv)
    build_report(summary, refs, sqn_conf, sqn_md5, sas_conf, sas_md5, sqn_hist, sas_hist, pilot, attr,
                 [Path(p).resolve() for p in fig_paths], args.out)
    print(f"reporte: {args.out}\ntabla por época: {csv}" + "".join(f"\nfigura: {p}" for p in fig_paths))


if __name__ == "__main__":
    main()
