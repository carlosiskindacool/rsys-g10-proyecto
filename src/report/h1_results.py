"""Experimentos de H1 -> reports/h1_results.md + figuras.

Tres baselines bajo el mismo protocolo (all-unrated-items, k=10, sin ítems vistos en
train), evaluados simultáneamente en calidad (nDCG, Recall) y en sesgo de popularidad
(%ΔMedian como métrica principal, ARP@10 como secundaria).
"""
import json

import numpy as np
import pandas as pd

from ..data.config import ROOT, load_config
from ..data.loader import load_dataset
from ..data.split import split_dir
from ..eval.runner import aggregate, aggregate_by_group, evaluate
from ..models import ItemKNN, MostPopular, RandomRecommender
from ..viz import COLORS, GRID, NEUTRAL, SERIES, TEXT, TEXT2, finish, new_fig

ORDER = ["Random", "MostPopular", "ItemKNN"]


def build_models(d, seed, cfg):
    sd = split_dir(cfg, seed)
    return [RandomRecommender(seed=seed),
            MostPopular(),
            ItemKNN(topk=100, shrink=100.0, cache=sd / "itemknn_k100_s100.npz")]


def fig_accuracy_vs_bias(summary, k=10, name="fig3_accuracy_vs_bias"):
    """El resultado central: calidad contra sesgo, un punto por modelo."""
    fig, ax = new_fig(7.6, 4.4)
    xs = [summary.loc[m, f"nDCG@{k}"] for m in ORDER]
    ys = [summary.loc[m, "Median %ΔMedian"] for m in ORDER]
    xmax, ymin, ymax = max(xs), min(ys), max(ys)
    pad = 0.07 * xmax
    ax.set_xlim(-pad, xmax + pad)
    ax.set_ylim(ymin - 0.18 * (ymax - ymin), ymax + 0.18 * (ymax - ymin))

    ax.axhline(0, color=NEUTRAL, lw=1.2, ls="--", zorder=2)
    ax.annotate("0 % = recomienda tan popular como el historial del usuario",
                xy=(xmax + pad, 0), xytext=(-4, -12), textcoords="offset points",
                ha="right", va="top", color=TEXT2, fontsize=8)
    for m, x, y in zip(ORDER, xs, ys):
        ax.plot([x], [y], marker="o", ms=11, color=COLORS[m], mec="#fcfcfb", mew=1.8, zorder=5)
        # la etiqueta se va hacia dentro del gráfico para no salirse por el borde
        derecha = x > 0.55 * xmax
        ax.annotate(f"{m}\nnDCG {x:.4f} · ΔMed {y:+,.0f}%", xy=(x, y),
                    xytext=(-12 if derecha else 12, 12), textcoords="offset points",
                    ha="right" if derecha else "left", color=TEXT, fontsize=9, zorder=6)
    ax.set_xlabel(f"nDCG@{k}  (calidad →)", color=TEXT2, fontsize=9)
    ax.set_ylabel("Mediana de %ΔMedian  (sesgo hacia lo popular ↑)", color=TEXT2, fontsize=9)
    return finish(fig, name, "Calidad frente a sesgo de popularidad",
                  "cada punto es un modelo · abajo-derecha sería lo deseable: acertar sin inflar popularidad")


def fig_delta_por_grupo(bygroup, name="fig4_delta_por_grupo"):
    """%ΔMedian por tercil de mainstreaminess. Barras agrupadas + etiquetas directas."""
    groups = ["niche", "middle", "mainstream"]
    fig, ax = new_fig(7.6, 4.2)
    width, x = 0.26, np.arange(len(groups))
    for j, m in enumerate(ORDER):
        v = [bygroup[m].loc[g, "Median %ΔMedian"] for g in groups]
        pos = x + (j - 1) * (width + 0.02)          # 2 px de aire entre barras contiguas
        ax.bar(pos, v, width, color=COLORS[m], label=m, zorder=3)
        for p, val in zip(pos, v):
            ax.annotate(f"{val:+,.0f}%", xy=(p, val), xytext=(0, 4 if val >= 0 else -12),
                        textcoords="offset points", ha="center", color=TEXT, fontsize=8)
    ax.axhline(0, color=NEUTRAL, lw=1.0)
    ax.set_xticks(x); ax.set_xticklabels(groups, color=TEXT2)
    ax.set_ylabel("Mediana de %ΔMedian", color=TEXT2, fontsize=9)
    ax.set_xlabel("tercil de mainstreaminess del usuario (solo train)", color=TEXT2, fontsize=9)
    leg = ax.legend(frameon=False, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9)
    for t in leg.get_texts():
        t.set_color(TEXT2)
    ax.margins(y=0.20)
    return finish(fig, name, "Desplazamiento de popularidad por tipo de usuario",
                  "valores altos = el modelo empuja al usuario hacia ítems más populares que su perfil")


# Formato por tipo de columna: mezclar decimales y miles en la misma tabla se lee mal.
_FMT = (("nDCG", "{:.4f}"), ("Recall", "{:.5f}"), ("%ΔMedian", "{:+,.1f}%"),
        ("ARP", "{:,.0f}"), ("usuarios", "{:,.0f}"), ("indefinido", "{:,.0f}"))


def _cell(col, v):
    for key, fmt in _FMT:
        if key in col:
            return fmt.format(v)
    return f"{v:,.4f}"


def _tbl(df, fmt=None):
    """`fmt` fuerza un formato único (útil cuando las columnas son modelos, no métricas)."""
    head = "| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    cell = (lambda c, v: fmt.format(v)) if fmt else _cell
    rows = [f"| {i} | " + " | ".join(cell(c, v) for c, v in zip(df.columns, r)) + " |"
            for i, r in df.iterrows()]
    return "\n".join([head, sep] + rows)


def run(cfg=None, seed=42, k=10, extra_knn=True, reuse=True):
    cfg = cfg or load_config()
    d = load_dataset(seed, cfg)
    sd = split_dir(cfg, seed)
    models = build_models(d, seed, cfg)
    if extra_knn:
        models.append(ItemKNN(topk=50, shrink=100.0, cache=sd / "itemknn_k50_s100.npz"))

    per_user, rows, bygroup, labels = {}, {}, {}, {}
    for m in models:
        name = m.name if not (isinstance(m, ItemKNN) and m.topk != 100) else f"ItemKNN(k={m.topk})"
        labels[name] = getattr(m, "label", m.name)
        cache = sd / f"eval_k{k}_{name.replace('(', '_').replace(')', '').replace('=', '')}.parquet"
        if reuse and cache.exists():
            pu = pd.read_parquet(cache)
            print(f"{name}: evaluación reutilizada de {cache.name}", flush=True)
        else:
            m.fit(d)
            pu, _ = evaluate(m, d, k=k, batch=1000, verbose=True, suite="legacy")
            pu.to_parquet(cache, index=False)
        per_user[name] = pu
        rows[name] = aggregate(pu, k)
        bygroup[name] = aggregate_by_group(pu, k)
        print(f"{name}: {rows[name]}", flush=True)

    summary = pd.DataFrame(rows).T
    summary.index.name = "Modelo"
    (sd / "h1_summary.json").write_text(json.dumps(
        {m: {kk: float(v) for kk, v in r.items()} for m, r in rows.items()}, indent=2))

    main = summary.loc[ORDER, [f"nDCG@{k}", f"Recall@{k}", "Median %ΔMedian", f"ARP@{k}"]]
    f3 = fig_accuracy_vs_bias(summary, k)
    f4 = fig_delta_por_grupo({m: bygroup[m] for m in ORDER})

    L = []; w = L.append
    w("# Resultados iniciales H1 — baselines y popularity bias\n")
    w(f"_Generado por `src/report/h1_results.py` (seed={seed}, k={k}). "
      "Todas las cifras provienen del código ejecutado._\n")

    w("## Protocolo\n")
    w(f"- Dataset: **{cfg['dataset']['title']}**. Split 80/20 por usuario, seed {seed}.")
    w(f"- Popularidad `P(i)` = `{cfg['popularity']['base_metric']}` del ítem **en train**.")
    w(f"- Ranking sobre todo el catálogo ({len(d.items):,} ítems) menos lo visto en train "
      "(*all-unrated-items*, sin muestreo de negativos).")
    w("- Sobre la magnitud de los nDCG: el test es un 20% **aleatorio de los ítems del propio "
      "usuario**, así que un modelo colaborativo que aprende su perfil los recupera con facilidad y "
      "los valores salen altos. Son comparables entre sí bajo este protocolo, no con cifras de otros "
      "trabajos.")
    w(f"- {len(d.eval_user_idx):,} usuarios evaluados; relevancia binaria sobre sus ítems de test.")
    w(f"- Configuración de ItemKNN: {labels.get('ItemKNN')}, similitud coseno con shrinkage, "
      "catálogo completo (sin filtrar ítems por popularidad).\n")

    w("## Resultado central\n")
    w(_tbl(main))
    w("")
    w(f"![Calidad frente a sesgo]({f3.relative_to(ROOT / cfg['paths']['reports'])})\n")

    w("### Distribución de %ΔMedian entre usuarios\n")
    w("La mediana es la cifra principal; el resto describe la forma de la distribución.\n")
    w(_tbl(summary.loc[ORDER, ["Median %ΔMedian", "Mean %ΔMedian", "p25 %ΔMedian",
                               "p75 %ΔMedian", "ΔMedian indefinido"]]))
    und = int(summary.loc[ORDER, "ΔMedian indefinido"].max())
    w(f"\nUsuarios con `history_median = 0` (ΔMedian indefinido): **{und}**. "
      + ("Ninguno: por construcción todo ítem del historial de train tiene al menos una escucha en "
         "train, así que su popularidad nunca es 0." if und == 0 else
         "Se excluyen de la agregación y se cuentan aquí explícitamente.") + "\n")

    if extra_knn and "ItemKNN(k=50)" in summary.index:
        w("### Sensibilidad al número de vecinos\n")
        w(_tbl(summary.loc[["ItemKNN", "ItemKNN(k=50)"],
                           [f"nDCG@{k}", f"Recall@{k}", "Median %ΔMedian", f"ARP@{k}"]]))
        w("\nNo se hizo búsqueda de hiperparámetros: son dos configuraciones razonables para ver si la "
          "conclusión depende de `k`.\n")

    w("## Sesgo por tipo de usuario (niche / middle / mainstream)\n")
    w("Terciles de `mainstreaminess` construidos **solo con train**. Test no interviene en la "
      "segmentación.\n")
    for metric in (f"nDCG@{k}", "Median %ΔMedian"):
        w(f"**{metric}**\n")
        t = pd.DataFrame({m: bygroup[m][metric] for m in ORDER}).loc[["niche", "middle", "mainstream"]]
        t.index.name = "Grupo"
        w(_tbl(t, fmt="{:+,.1f}%" if "%Δ" in metric else "{:.4f}"))
        w("")
    w(f"![%ΔMedian por grupo]({f4.relative_to(ROOT / cfg['paths']['reports'])})\n")

    # ------------------------------------------------- interpretación (derivada de las cifras)
    w("## Interpretación (RESULTADOS OBSERVADOS)\n")
    S = summary.loc[ORDER]
    orden = S.sort_values(f"nDCG@{k}")                       # de peor a mejor calidad
    nd, bias = orden[f"nDCG@{k}"].to_numpy(), orden["Median %ΔMedian"].to_numpy()
    monotono = bool(np.all(np.diff(bias) > 0))
    mejor = orden.index[-1]
    # ¿algún modelo domina a otro en ambos ejes (más calidad Y menos sesgo)?
    dom = [(a, b) for a in ORDER for b in ORDER
           if a != b and S.loc[a, f"nDCG@{k}"] > S.loc[b, f"nDCG@{k}"]
           and S.loc[a, "Median %ΔMedian"] < S.loc[b, "Median %ΔMedian"]]

    w("**RQ1 — ¿cuánto sesgo tiene cada modelo?** Los tres se separan con claridad: "
      + ", ".join(f"{m} **{S.loc[m, 'Median %ΔMedian']:+,.0f}%**" for m in ORDER) + ". "
      "Random queda por debajo de cero porque muestrea uniformemente un catálogo dominado por la "
      "cola: un ítem al azar es bastante menos popular que lo que la gente realmente escucha. "
      f"MostPopular, en el otro extremo, ofrece ítems con una popularidad mediana "
      f"{1 + S.loc['MostPopular', 'Median %ΔMedian']/100:,.0f} veces la del perfil del usuario — es el "
      "sanity check esperado del pipeline, y aparece sin haberlo forzado.\n")

    rq2 = "**RQ2 — ¿qué relación hay entre calidad y sesgo?** "
    if monotono:
        w(rq2 + "En los tres puntos medidos el sesgo crece de forma monótona con la calidad ("
          + " → ".join(f"{m}: {S.loc[m, f'nDCG@{k}']:.4f} / {S.loc[m, 'Median %ΔMedian']:+,.0f}%"
                       for m in orden.index) + "), lo que es compatible con un compromiso entre ambos.\n")
    else:
        w(rq2 + "**No**, al menos no como un compromiso simple. Ordenados por calidad: "
          + " → ".join(f"{m} ({S.loc[m, f'nDCG@{k}']:.4f}, {S.loc[m, 'Median %ΔMedian']:+,.0f}%)"
                       for m in orden.index)
          + ". El sesgo **no** crece de forma monótona con la calidad.\n")
    if dom:
        a, b = dom[0]
        w(f"El caso decisivo es {a} frente a {b}: {a} obtiene "
          f"{S.loc[a, f'nDCG@{k}']/S.loc[b, f'nDCG@{k}']:.0f}× el nDCG de {b} **y además** un "
          f"desplazamiento de popularidad {S.loc[b, 'Median %ΔMedian']/max(S.loc[a, 'Median %ΔMedian'], 1e-9):.0f}× "
          f"menor ({S.loc[a, 'Median %ΔMedian']:+,.0f}% contra {S.loc[b, 'Median %ΔMedian']:+,.0f}%). "
          f"Es decir, **{a} domina a {b} en los dos ejes a la vez**: en este dataset recomendar bien no "
          "exige recomendar lo más popular, y la intuición de que acertar obliga a inflar la popularidad "
          "no se sostiene como regla general.\n")
    pos = [m for m in ORDER if S.loc[m, "Median %ΔMedian"] > 0]
    w(f"Dicho eso, el sesgo no desaparece: {' y '.join(pos)} recomiendan por encima del perfil del "
      f"usuario, y el único modelo que queda por debajo de 0% es el que no tiene prácticamente ninguna "
      f"calidad (Random, nDCG {S.loc['Random', f'nDCG@{k}']:.5f}). La lectura razonable es que el "
      "compromiso existe cerca del extremo de sesgo nulo, pero la frontera entre esos extremos no es una "
      "recta: hay margen para mejorar el sesgo sin pagar calidad. **Son tres puntos, no una curva.**\n")

    if extra_knn and "ItemKNN(k=50)" in summary.index:
        a, b = summary.loc["ItemKNN"], summary.loc["ItemKNN(k=50)"]
        w(f"La misma idea reaparece dentro de ItemKNN: bajar de 100 a 50 vecinos cambia el nDCG de "
          f"{a[f'nDCG@{k}']:.4f} a {b[f'nDCG@{k}']:.4f} y el desplazamiento de "
          f"{a['Median %ΔMedian']:+,.0f}% a {b['Median %ΔMedian']:+,.0f}%. No se hizo búsqueda de "
          "hiperparámetros, así que esto es una observación, no una conclusión sobre el valor óptimo.\n")

    G = ("niche", "middle", "mainstream")
    gp = bygroup["MostPopular"]["Median %ΔMedian"]
    gk = bygroup["ItemKNN"]["Median %ΔMedian"]
    w("**RQ2b — ¿afecta igual a todos los usuarios?** No, y el contraste entre modelos es lo "
      "interesante.\n")
    w("- **MostPopular castiga a los usuarios de nicho mucho más que al resto**: "
      + ", ".join(f"{g} {gp[g]:+,.0f}%" for g in G)
      + f". El desplazamiento cae de forma monótona al subir la mainstreaminess, y el grupo *niche* "
      f"recibe un empuje {gp['niche']/max(gp['mainstream'], 1e-9):.1f} veces mayor que el *mainstream*. "
      "Es exactamente el patrón que motiva estudiar el sesgo por subgrupo y no solo en agregado: "
      "quien ya escucha lo popular casi no nota el modelo, quien no lo escucha es arrancado de su perfil.")
    w("- **ItemKNN reparte el desplazamiento de forma mucho más pareja**: "
      + ", ".join(f"{g} {gk[g]:+,.0f}%" for g in G)
      + f" (rango de {gk.max()-gk.min():,.0f} puntos, frente a {gp.max()-gp.min():,.0f} en MostPopular). "
      f"Curiosamente el grupo menos desplazado es *{gk.idxmin()}*.")
    w("\nRecordar que %ΔMedian es relativo al perfil de cada usuario: un valor mayor significa que el "
      "modelo lo aleja más de lo que ya escucha, no simplemente que recibe ítems populares. Los grupos "
      "son terciles de esta población, construidos solo con train.\n")

    w("## Qué NO muestran estos resultados (HIPÓTESIS / TRABAJO FUTURO)\n")
    w("- No se ha probado ninguna mitigación: no hay re-ranking, ni regularización, ni RL.")
    w("- Tres baselines no determinan la frontera calidad–sesgo alcanzable.")
    w("- Los nDCG absolutos dependen del protocolo (catálogo completo, 20% aleatorio como test) y no "
      "son comparables con cifras de otros papers bajo otros protocolos.")
    w("- El split es aleatorio por usuario, no temporal: estos números no dicen nada sobre desempeño "
      "secuencial.\n")

    path = ROOT / cfg["paths"]["reports"] / "h1_results.md"
    path.write_text("\n".join(L) + "\n")
    return path, summary, bygroup
