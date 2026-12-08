"""F16 (#71): consolidate the final validation results for the paper (reports/entrega_3).

    python -m src.report.paper_results
    python -m src.report.paper_results --decimal .     # English decimal point in the LaTeX outputs

Reads only versioned report files; it does not train, infer or re-score any list. Every number comes
from the CSV/Markdown that the experiment scripts already generated:

    reports/final_metrics_val.md                 Random, MostPopular, ItemKNN, GRU-CE (4 decimals)
    reports/f54_full, reports/f64_full           SQN-Bias clipped / symmetric at 15 % (gamma = 0.5)
    reports/f120                                 SQN-Bias clipped, gamma = 0
    reports/f121                                 SASRec, SQN-B, WeightedCE (+ its re-ranking frontier)
    reports/sac_comparison                       SAC-B, SAC-Bias (+ SAC-Bias re-ranking frontier)
    reports/sac_b_full_comparison_paired.csv     SAC-B - SQN-B
    reports/reranking_frontier_*.csv             SASRec / SQN-B re-ranking frontier

SASRec and SQN-B appear in several sources: the script checks that they agree before writing anything.
The quality gate (relative nDCG@10 drop <= 5 % against SASRec, global and in each tercile) is recomputed
from the consolidated values with the definition of ADR-010.

Outputs (reports/entrega_3/generado/):
    resultados_principales.csv / tabla_principal.tex     one row per model, global
    resultados_grupos.csv / tabla_grupos.tex             |delta_u| and nDCG per tercile
    resultados_quintiles.csv                             group x history quintile (where available)
    comparaciones_pareadas.csv / tabla_ablaciones.tex    paired bootstrap differences with 95 % CI
    cifras.tex                                           \\newcommand macros for numbers quoted in the text
    README.md                                            sources, checks and known gaps
"""
import argparse
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUT = REPORTS / "entrega_3" / "generado"
GROUPS = ["niche", "middle", "mainstream"]
SCOPES = ["all"] + GROUPS
TOLERANCE = 0.05            # ADR-010: relative nDCG@10 drop against SASRec
ABS, SIGNED = "Median abs %ΔMedian", "Median %ΔMedian"
COLS = {"nDCG@10": "ndcg", "Recall@10": "recall", ABS: "abs_delta", SIGNED: "delta"}

# key, label, family, source, model name inside the source, lambda (re-ranking only)
MODELS = [
    ("random", "Random", "Referencias", "md", "Random", None),
    ("mostpop", "MostPopular", "Referencias", "md", "MostPopular", None),
    ("itemknn", "ItemKNN", "Referencias", "md", "ItemKNN", None),
    ("gru", "GRU-CE", "Referencias", "md", "GRU_CE", None),
    ("sasrec", "SASRec", "Referencias", "f121", "SASRec", None),
    ("sqnb", "SQN-B", "SQN y recompensas", "f121", "SQN-B", None),
    ("clip", "SQN-Bias recortada 15\\,\\%", "SQN y recompensas", "f54_full", "relative_clipped_15pct", None),
    ("sym", "SQN-Bias simétrica 15\\,\\%", "SQN y recompensas", "f64_full", "symmetric_ratio_15pct", None),
    ("gamma0", "SQN-Bias recortada, $\\gamma=0$", "SQN y recompensas", "f120", "γ = 0", None),
    ("wce", "WeightedCE (recortada)", "Controles de canal", "f121", "WeightedCE", None),
    ("sacb", "SAC-B", "Controles de canal", "sac", "SAC-B", None),
    ("sacbias", "SAC-Bias (recortada)", "Controles de canal", "sac", "SAC-Bias", None),
    ("rr_sasrec", "SASRec", "Con reordenamiento", "rr", ("reranking_frontier", "SASRec"), None),
    ("rr_wce", "WeightedCE", "Con reordenamiento", "rr", ("f121/reranking_frontier", "WeightedCE"), None),
    ("rr_sqnb", "SQN-B", "Con reordenamiento", "rr", ("reranking_frontier", "SQN"), None),
    ("rr_sacbias", "SAC-Bias", "Con reordenamiento", "rr", ("sac_comparison/reranking_frontier", "SAC_Bias"), None),
]


# --------------------------------------------------------------------------- readers

def _md_tables(path):
    """Parse every Markdown table under a '## ' heading into {heading: DataFrame}."""
    tables, heading, rows = {}, None, []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if line.startswith("## "):
            heading = line[3:].strip()
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows:
            tables.setdefault(heading, pd.DataFrame(rows[2:], columns=rows[0]))
            rows = []
    return tables


def read_final_metrics(path=REPORTS / "final_metrics_val.md"):
    """Baselines from the final suite report: per-scope estimates and global paired comparisons."""
    t = _md_tables(path)
    md_cols = {"nDCG@10 ↑": "ndcg", "Recall@10 ↑": "recall", "Mediana abs Δ (%) ↓": "abs_delta",
               "Mediana Δ (%) [objetivo 0]": "delta", "usuarios": "users"}
    frames = []
    for heading in ("Global", "Por grupo de usuario", "Por grupo × quintil fijo de historial"):
        d = t[heading].rename(columns=md_cols)
        d = d[["model", "stratum"] + list(md_cols.values())]
        frames.append(d)
    est = pd.concat(frames, ignore_index=True)
    for c in md_cols.values():
        est[c] = est[c].astype(float)
    paired = t["Comparaciones pareadas globales (candidato − referencia)"]
    for c in ("estimate", "lo", "hi"):
        paired[c] = paired[c].astype(float)
    return est.rename(columns={"stratum": "scope"}), paired


def read_metrics_csv(path):
    d = pd.read_csv(path).rename(columns=COLS)
    d = d.rename(columns={"scope": "scope", "usuarios": "users"})
    return d[["model", "scope", "ndcg", "recall", "abs_delta", "delta", "users"]]


def read_rerank(prefix):
    """Selected lambda and its per-scope metrics for one re-ranked model."""
    sel = pd.read_csv(REPORTS / f"{prefix}_selection.csv")
    scopes = pd.read_csv(REPORTS / f"{prefix}_scopes.csv").rename(columns=COLS)
    return sel, scopes


# --------------------------------------------------------------------------- consolidation

def load_estimates():
    """Long table: key, scope (all / group / group/Qk), ndcg, recall, abs_delta, delta, users, lam."""
    md, _ = read_final_metrics()
    sources = {"f54_full": read_metrics_csv(REPORTS / "f54_full/metrics.csv"),
               "f64_full": read_metrics_csv(REPORTS / "f64_full/metrics.csv"),
               "f120": read_metrics_csv(REPORTS / "f120/metrics.csv"),
               "f121": read_metrics_csv(REPORTS / "f121/metrics.csv"),
               "sac": pd.read_csv(REPORTS / "sac_comparison/metrics.csv").rename(columns=COLS)
                         .rename(columns={"usuarios": "users"})}
    rows = []
    for key, label, family, src, name, _ in MODELS:
        if src == "md":
            d = md[md.model == name].assign(lam=math.nan)
        elif src == "rr":
            prefix, model = name
            sel, scopes = read_rerank(prefix)
            lam = float(sel.loc[sel.model == model, "lambda"].iloc[0])
            d = scopes[(scopes.model == model) & (scopes["lambda"] == lam)]
            d = d.rename(columns={"stratum": "scope_name", "usuarios": "users"})
            d = d.drop(columns="scope").rename(columns={"scope_name": "scope"}).assign(lam=lam)
        else:
            d = sources[src]
            d = d[d.model == name].assign(lam=math.nan)
        if d.empty:
            raise ValueError(f"{key}: model {name!r} not found in source {src}")
        d = d[["scope", "ndcg", "recall", "abs_delta", "delta", "users", "lam"]].copy()
        d.insert(0, "family", family)
        d.insert(0, "label", label)
        d.insert(0, "key", key)
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def check_shared_references(tol_ndcg=1e-4, tol_delta=0.01):
    """SASRec and SQN-B must be the same lists in every source that reports them."""
    copies = {
        "SASRec": [("final_metrics_val.md", read_final_metrics()[0], "SASRec"),
                   ("f54_full", read_metrics_csv(REPORTS / "f54_full/metrics.csv"), "SASRec"),
                   ("f64_full", read_metrics_csv(REPORTS / "f64_full/metrics.csv"), "SASRec"),
                   ("f120", read_metrics_csv(REPORTS / "f120/metrics.csv"), "SASRec"),
                   ("f121", read_metrics_csv(REPORTS / "f121/metrics.csv"), "SASRec"),
                   ("sac_comparison", pd.read_csv(REPORTS / "sac_comparison/metrics.csv").rename(columns=COLS),
                    "SASRec")],
        "SQN-B": [("final_metrics_val.md", read_final_metrics()[0], "SQN"),
                  ("f54_full", read_metrics_csv(REPORTS / "f54_full/metrics.csv"), "SQN"),
                  ("f64_full", read_metrics_csv(REPORTS / "f64_full/metrics.csv"), "SQN"),
                  ("f120", read_metrics_csv(REPORTS / "f120/metrics.csv"), "SQN-B"),
                  ("f121", read_metrics_csv(REPORTS / "f121/metrics.csv"), "SQN-B"),
                  ("sac_comparison", pd.read_csv(REPORTS / "sac_comparison/metrics.csv").rename(columns=COLS),
                   "SQN-B")],
    }
    report = []
    for ref, sources in copies.items():
        values = {}
        for src, frame, name in sources:
            row = frame[(frame.model == name) & (frame.scope == "all")]
            values[src] = (float(row.ndcg.iloc[0]), float(row.abs_delta.iloc[0]))
        nd = [v[0] for v in values.values()]
        ad = [v[1] for v in values.values()]
        ok = max(nd) - min(nd) <= tol_ndcg and max(ad) - min(ad) <= tol_delta
        report.append(dict(reference=ref, sources=len(values), ndcg_spread=max(nd) - min(nd),
                           abs_delta_spread=max(ad) - min(ad), ok=ok))
        if not ok:
            raise ValueError(f"{ref} differs between sources: {values}")
    return pd.DataFrame(report)


def quality(est):
    """Relative nDCG@10 drop against SASRec (training lists), global and per tercile (ADR-010)."""
    ref = est[est.key == "sasrec"].set_index("scope").ndcg
    q = est[est.scope.isin(SCOPES)].copy()
    q["drop"] = (q.scope.map(ref) - q.ndcg) / q.scope.map(ref)
    passes = q.groupby("key")["drop"].apply(lambda s: bool((s <= TOLERANCE).all()) and len(s) == len(SCOPES))
    worst = q.groupby("key")["drop"].max()
    return q, passes, worst


def load_paired():
    """Paired bootstrap differences (candidate − reference) with 95 % percentile CI."""
    keep = ["ndcg", "recall", "abs_delta_median", "delta_median"]
    rows = []

    def add(comparison, frame, scope_col="scope", kind="Entrenamiento"):
        f = frame[frame.metric.isin(keep)]
        for r in f.itertuples(index=False):
            rows.append(dict(kind=kind, comparison=comparison, scope=getattr(r, scope_col), metric=r.metric,
                             estimate=r.estimate, lo=r.lo, hi=r.hi, excludes_zero=not (r.lo <= 0 <= r.hi)))

    _, md = read_final_metrics()
    for cand, label in (("SQN", "SQN-B − SASRec"), ("GRU_CE", "GRU-CE − SASRec")):
        f = md[(md.reference == "SASRec") & (md.candidate == cand)].assign(scope="all")
        add(label, f)
    add("SQN-Bias recortada − SQN-B", pd.read_csv(REPORTS / "f54_full/paired.csv"))
    add("SQN-Bias simétrica − SQN-B", pd.read_csv(REPORTS / "f64_full/paired.csv"))
    f120 = pd.read_csv(REPORTS / "f120/paired.csv")
    add("SQN-Bias γ=0 − SQN-B", f120[f120.comparison == "γ = 0 − SQN-B"])
    add("SQN-Bias γ=0 − SQN-Bias recortada", f120[f120.comparison == "γ = 0 − γ = 0,5"])
    f121 = pd.read_csv(REPORTS / "f121/paired.csv")
    add("WeightedCE − SASRec", f121[f121.reference == "SASRec"])
    add("WeightedCE − SQN-B", f121[f121.reference == "SQN-B"])
    add("WeightedCE − SQN-Bias recortada", f121[f121.reference == "SQN recortada 15%"])
    sac = pd.read_csv(REPORTS / "sac_comparison/paired.csv")
    add("SAC-Bias − SASRec", sac[sac.reference == "SASRec"])
    add("SAC-Bias − SQN-B", sac[sac.reference == "SQN-B"])
    sacb = pd.read_csv(REPORTS / "sac_b_full_comparison_paired.csv")
    add("SAC-B − SQN-B", sacb[sacb.scope_kind.isin(["global", "group"])])
    for prefix, model, label in (("reranking_frontier", "SASRec", "SASRec"),
                                 ("reranking_frontier", "SQN", "SQN-B"),
                                 ("f121/reranking_frontier", "WeightedCE", "WeightedCE"),
                                 ("sac_comparison/reranking_frontier", "SAC_Bias", "SAC-Bias")):
        p = pd.read_csv(REPORTS / f"{prefix}_paired.csv")
        p = p[p.model == model]
        own = p[p.reference.str.contains("λ=0")]
        ref = p[p.reference == "SASRec (SASRec_eval)"]
        add(f"{label} + reordenamiento − {label} (mismo pool)", own, "stratum", "Reordenamiento")
        if not ref.empty and model != "SASRec":   # SASRec's own pool base is the reference itself
            add(f"{label} + reordenamiento − SASRec", ref, "stratum", "Reordenamiento")
    # gamma = 0 against gamma = 0.5 after the same re-ranking, each at its own ADR-010 lambda (F10.6).
    add("SQN-Bias γ=0 + reordenamiento − SQN-Bias recortada + reordenamiento",
        f120[f120.comparison.str.endswith(", con re-ranking")], kind="Reordenamiento")
    out = pd.DataFrame(rows)
    out["unit"] = out.metric.map({"ndcg": "abs", "recall": "abs", "abs_delta_median": "pp", "delta_median": "pp"})
    return out


# --------------------------------------------------------------------------- formatting

def fmt(x, digits, dec=",", sign=False):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "---"
    s = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    s = s.replace("-", "$-$") if sign or x < 0 else s
    return s.replace(".", "{,}" if dec == "," else ".")


def plain(label):
    """LaTeX label -> Markdown text."""
    return (label.replace(r"\,\%", " %").replace(r"$\gamma=0$", "γ = 0").replace("$", "")
            .replace("\\", ""))


def ci(r, digits, dec):
    return f"{fmt(r.estimate, digits, dec, True)} [{fmt(r.lo, digits, dec)}; {fmt(r.hi, digits, dec)}]"


def main_table(est, passes, dec):
    g = est[est.scope == "all"].copy()
    ref = float(g.loc[g.key == "sasrec", "ndcg"].iloc[0])
    g["drop_pct"] = 100 * (ref - g.ndcg) / ref
    g["passes_5pct"] = g.key.map(passes)
    lines = [r"\begin{tabular}{lrrrrrc}", r"\toprule",
             r"Modelo & nDCG@10 $\uparrow$ & Recall@10 $\uparrow$ & $|\Delta_u|$ $\downarrow$ & "
             r"$\Delta_u$ & Caída nDCG & 5\,\% \\", r"\midrule"]
    family = None
    for r in g.itertuples(index=False):
        if r.family != family:
            if family is not None:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{7}}{{l}}{{\textit{{{r.family}}}}} \\")
            family = r.family
        name = r.label + (f" ($\\lambda={fmt(r.lam, 2, dec)}$)" if math.isfinite(r.lam) else "")
        lines.append(" & ".join([
            name, fmt(r.ndcg, 4, dec), fmt(r.recall, 4, dec), fmt(r.abs_delta, 1, dec) + r"\,\%",
            fmt(r.delta, 1, dec, True) + r"\,\%",
            "---" if r.key == "sasrec" else fmt(r.drop_pct, 1, dec) + r"\,\%",
            r"\checkmark" if r.passes_5pct else r"$\times$"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return g, "\n".join(lines)


def groups_table(est, dec):
    # pivot_table(dropna=False) would take the Cartesian product of the index levels;
    # a sentinel keeps the rows without lambda while pivoting only the observed combinations.
    sub = est[est.scope.isin(SCOPES)].assign(lam=lambda d: d.lam.fillna(-1.0))
    g = sub.pivot_table(index=["key", "label", "family", "lam"], columns="scope",
                        values=["abs_delta", "ndcg"]).reset_index()
    g[("lam", "")] = g[("lam", "")].where(g[("lam", "")] >= 0)
    order = {k: i for i, (k, *_rest) in enumerate(MODELS)}
    g = g.sort_values(by="key", key=lambda s: s.map(order))
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Modelo & Global & Niche & Middle & Mainstream \\", r"\midrule"]
    family = None
    for _, r in g.iterrows():
        if r[("family", "")] in ("Referencias",) and r[("key", "")] in ("random", "mostpop"):
            continue
        if r[("family", "")] != family:
            if family is not None:
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{r[('family', '')]}}}}} \\")
            family = r[("family", "")]
        lam = r[("lam", "")]
        name = r[("label", "")] + (f" ($\\lambda={fmt(lam, 2, dec)}$)" if math.isfinite(lam) else "")
        lines.append(" & ".join([name] + [fmt(r[("abs_delta", s)], 1, dec) for s in SCOPES]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    flat = g.copy()
    flat.columns = ["_".join(c for c in col if c) for col in flat.columns]
    return flat, "\n".join(lines)


ABLATION_ROWS = [
    ("SQN-B − SASRec", "agrega $Q$ con $B$"),
    ("SQN-Bias simétrica − SQN-B", "costo simétrico, $\\gamma=0{,}5$"),
    ("SQN-Bias recortada − SQN-B", "costo recortado, $\\gamma=0{,}5$"),
    ("SQN-Bias γ=0 − SQN-B", "costo recortado, $\\gamma=0$"),
    ("SQN-Bias γ=0 − SQN-Bias recortada", "solo $\\gamma$: 0 frente a 0{,}5"),
    ("SAC-Bias − SASRec", "$Q$ pondera la pérdida"),
    ("WeightedCE − SASRec", "$r$ pondera la pérdida"),
    ("WeightedCE − SQN-Bias recortada", "misma $r$: pérdida frente a $Q$"),
    ("SASRec + reordenamiento − SASRec (mismo pool)", "reordenar el Top-10"),
    ("SQN-B + reordenamiento − SASRec", "reordenar el Top-10"),
    ("WeightedCE + reordenamiento − SASRec", "reordenar el Top-10"),
    ("SAC-Bias + reordenamiento − SASRec", "reordenar el Top-10"),
    ("SQN-Bias γ=0 + reordenamiento − SQN-Bias recortada + reordenamiento", "solo $\\gamma$, ambos reordenados"),
]


def ablation_table(paired, dec):
    lines = [r"\begin{tabular}{llrr}", r"\toprule",
             r"Comparación & Qué cambia & $\Delta|\Delta_u|$ (pp) & $\Delta$nDCG@10 \\", r"\midrule"]
    for comp, what in ABLATION_ROWS:
        p = paired[(paired.comparison == comp) & (paired.scope == "all")].set_index("metric")
        if p.empty:
            continue
        if comp.startswith("SASRec + reord"):
            lines.append(r"\midrule")
        name = comp.replace(" (mismo pool)", "").replace("γ", "$\\gamma$").replace("−", "$-$")
        lines.append(" & ".join([name, what, ci(p.loc["abs_delta_median"], 2, dec),
                                 ci(p.loc["ndcg"], 4, dec)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def macros(est, paired, passes, dec):
    """\\newcommand definitions so the paper text never types a result by hand."""
    def name(*parts):
        return "res" + "".join(re.sub(r"[^A-Za-z]", "", p.title()) for p in parts)
    out = ["% Generado por python -m src.report.paper_results. No editar a mano."]
    g = est[est.scope.isin(SCOPES)]
    for r in g.itertuples(index=False):
        scope = "Global" if r.scope == "all" else r.scope
        out.append(rf"\newcommand{{\{name(r.key, scope, 'Ndcg')}}}{{{fmt(r.ndcg, 4, dec)}}}")
        out.append(rf"\newcommand{{\{name(r.key, scope, 'AbsDelta')}}}{{{fmt(r.abs_delta, 1, dec)}\,\%}}")
        out.append(rf"\newcommand{{\{name(r.key, scope, 'Delta')}}}{{{fmt(r.delta, 1, dec, True)}\,\%}}")
    for i, (comp, _) in enumerate(ABLATION_ROWS):
        p = paired[(paired.comparison == comp) & (paired.scope == "all") & (paired.metric == "abs_delta_median")]
        if not p.empty:
            out.append(rf"\newcommand{{\{name('cmp', chr(65 + i), 'AbsDelta')}}}{{{ci(p.iloc[0], 2, dec)}}}"
                       f"  % {comp}")
    return "\n".join(out) + "\n"


GAPS = """## Vacíos conocidos (no los inventa este script)

- Solo validation, una semilla (42). Los IC son bootstrap pareado por usuario: no miden variación entre
  entrenamientos.
- γ = 0 frente a γ = 0,5 (SQN-Bias recortada) se pareó con y sin reordenamiento (reports/f120/README.md);
  tras reordenar, cada uno usa el λ que eligió su propia frontera (ambos λ = 0,1).
- SAC-B y SAC-Bias no tienen cortes por quintil de historial; SAC-B no tiene IC frente a SASRec.
- Sin reordenamiento evaluado para SQN-Bias simétrica ni GRU-CE. SQN-Bias recortada con γ = 0 y γ = 0,5
  reordenados solo entran como comparación pareada entre sí, no en la tabla principal.
- Las diferencias de |Δ_u| son diferencias de medianas, mediana(B) − mediana(A), no medianas de diferencias.
- Cada modelo reordenado se compara con su propia base del mismo pool Top-100 y con las listas originales de
  SASRec (SASRec_eval); el pool de cada modelo es distinto.
"""


def run(out=OUT, dec=","):
    out.mkdir(parents=True, exist_ok=True)
    checks = check_shared_references()
    est = load_estimates()
    q, passes, worst = quality(est)
    paired = load_paired()

    main, main_tex = main_table(est, passes, dec)
    groups, groups_tex = groups_table(est, dec)
    quint = est[est.scope.str.contains("/Q", regex=False)]

    main.assign(worst_drop_pct=main.key.map(worst) * 100).to_csv(out / "resultados_principales.csv", index=False)
    groups.to_csv(out / "resultados_grupos.csv", index=False)
    quint.to_csv(out / "resultados_quintiles.csv", index=False)
    paired.to_csv(out / "comparaciones_pareadas.csv", index=False)
    (out / "tabla_principal.tex").write_text(main_tex + "\n", encoding="utf-8")
    (out / "tabla_grupos.tex").write_text(groups_tex + "\n", encoding="utf-8")
    (out / "tabla_ablaciones.tex").write_text(ablation_table(paired, dec) + "\n", encoding="utf-8")
    (out / "cifras.tex").write_text(macros(est, paired, passes, dec), encoding="utf-8")

    no_quint = sorted(set(est.label[est.scope == "all"]) - set(quint.label))
    readme = [
        "# Resultados consolidados del paper (F16)",
        "",
        "Generado por `python -m src.report.paper_results`. Solo lee reportes versionados; no entrena, no",
        "infiere y no vuelve a puntuar listas. Validation, 115.779 usuarios, Top-10, semilla 42.",
        "",
        "## Verificación de referencias compartidas",
        "",
        "SASRec y SQN-B aparecen en varios reportes; deben ser las mismas listas.",
        "",
        "| Referencia | Fuentes | Dispersión nDCG | Dispersión mediana abs Δ (pp) | OK |",
        "|---|---|---|---|---|",
    ]
    readme += [f"| {r.reference} | {r.sources} | {r.ndcg_spread:.2e} | {r.abs_delta_spread:.4f} | {r.ok} |"
               for r in checks.itertuples(index=False)]
    readme += ["", "## Tabla principal (global)", "",
               "| Modelo | Familia | λ | nDCG@10 | Recall@10 | Mediana abs Δ (%) | Mediana Δ (%) | "
               "Caída nDCG (%) | Peor caída por tercil (%) | Cumple 5 % |",
               "|---|---|---|---|---|---|---|---|---|---|"]
    for r in main.itertuples(index=False):
        lam = "" if not math.isfinite(r.lam) else f"{r.lam:g}"
        readme.append(f"| {plain(r.label)} | {r.family} | {lam} | "
                      f"{r.ndcg:.4f} | {r.recall:.4f} | {r.abs_delta:.2f} | {r.delta:+.2f} | "
                      f"{r.drop_pct:.2f} | {100 * worst[r.key]:.2f} | {'sí' if passes[r.key] else 'no'} |")
    readme += ["", "## Comparaciones pareadas globales (candidato − referencia, IC 95 %)", "",
               "| Comparación | Δ mediana abs Δ (pp) | Δ nDCG@10 |", "|---|---|---|"]
    for comp in paired.comparison.unique():
        p = paired[(paired.comparison == comp) & (paired.scope == "all")].set_index("metric")
        if {"abs_delta_median", "ndcg"} <= set(p.index):
            a, n = p.loc["abs_delta_median"], p.loc["ndcg"]
            readme.append(f"| {comp} | {a.estimate:+.2f} [{a.lo:.2f}, {a.hi:.2f}] | "
                          f"{n.estimate:+.4f} [{n.lo:.4f}, {n.hi:.4f}] |")
    readme += ["", f"Sin cortes por quintil de historial: {', '.join(no_quint) or 'ninguno'}.", "", GAPS]
    (out / "README.md").write_text("\n".join(r.replace("\\,\\%", " %") for r in readme), encoding="utf-8")
    return dict(main=main, groups=groups, paired=paired, checks=checks, passes=passes)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT), help="output directory (default: %(default)s)")
    ap.add_argument("--decimal", choices=[",", "."], default=",",
                    help="decimal mark in the LaTeX outputs (default: %(default)s, Spanish)")
    a = ap.parse_args(argv)
    res = run(Path(a.out), a.decimal)
    print(res["checks"].to_string(index=False))
    print(f"\n{len(res['main'])} modelos, {len(res['paired'])} filas pareadas -> {a.out}")


if __name__ == "__main__":
    sys.exit(main())
