"""F12.2 (#123): quality–mismatch frontier of the median re-ranking -> reports/reranking.md.

    python -m src.rerank.run --model SASRec --config config/rerank_frontier.yaml
    python -m src.rerank.run --model SQN --config config/rerank_frontier.yaml
    python -m src.report.reranking_frontier

Reads the saved frontier runs (no inference, no training) and rescores every list with the
final suite (ADR-010) on the complete validation cohort. Applies the fixed quality criterion
against the original full-cohort SASRec lists (nDCG relative drop <= 5%, global and per user
group) and the ADR-010 selection rule per model. Validation only: test is never read.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.final import ABS_LABEL, GROUPS, REGIONS, FinalScorer, aggregate_final, quality_gate, scope_frames
from ..eval.final_statistics import CORE, bootstrap_final
from ..eval.persist import load_topk
from ..rerank.run import lambda_grid, sha256

CUT = "val"
SCOPES = ("all", *GROUPS)
# Reference palette slots 1-2 (validated adjacent pair); marker shape is the secondary encoding.
STYLE = {0: {"color": "#257de0", "marker": "o"}, 1: {"color": "#f47230", "marker": "s"}}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def select_lambda(points):
    """ADR-010 selection for one model's validation points.

    `points` has columns lambda, passes_all, abs_delta, ndcg. Among points passing the four
    quality constraints, minimum global median |delta_u|; ties -> higher global nDCG -> smaller
    lambda (lower complexity). Returns lambda=None when no point passes: that is reported, the
    tolerance is never relaxed.
    """
    if points.empty:
        raise ValueError("no frontier points")
    ok = points[points.passes_all.astype(bool) & np.isfinite(points.abs_delta) & np.isfinite(points.ndcg)]
    top = float(points["lambda"].max())
    if ok.empty:
        return {"lambda": None, "n_passing": 0, "upper_edge": False}
    best = ok.sort_values(["abs_delta", "ndcg", "lambda"], ascending=[True, False, True], kind="mergesort").iloc[0]
    lam = float(best["lambda"])
    return {"lambda": lam, "n_passing": int(len(ok)), "upper_edge": bool(lam == top and top > 0)}


def _rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _rerank_params(settings):
    return {key: value for key, value in settings.items() if key != "frontier"}


def _same_cohort(users, cohort, where):
    if not np.array_equal(np.asarray(users), cohort):
        raise ValueError(f"{where} does not cover the fixed validation cohort")


def _replaced(recs, base):
    """Items of each list absent from the canonical base list of the same user."""
    return recs.shape[1] - (recs[:, :, None] == base[:, None, :]).any(axis=2).sum(axis=1)


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return "sí" if v else "no"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}" if np.isfinite(v) else "—"
    return str(v).replace("|", "\\|")


def _table(frame):
    return "\n".join(["| " + " | ".join(_fmt(col) for col in frame.columns) + " |", "|" + "---|" * len(frame.columns)] +
                     ["| " + " | ".join(_fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)])


def _lam(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:g}"


def run(config=None, runs_dir=None, n_boot=None, report_dir=None, cfg=None, data=None):
    config = Path(config) if config else ROOT / "config/rerank_frontier.yaml"
    settings = yaml.safe_load(config.read_text())
    lambdas, mode = lambda_grid(settings)
    if mode != "frontier":
        raise ValueError("frontier report requires a config declaring `lambdas`")
    front = settings["frontier"]
    cfg = cfg or load_config()
    data = data if data is not None else load_temporal_dataset(CUT, cfg)
    if getattr(data, "cut", CUT) != CUT:
        raise ValueError("the frontier is selected on validation only")
    k, n = int(settings["k"]), int(settings["n_candidates"])
    final = cfg["evaluation"]["final"]
    max_drop = float(final["max_relative_ndcg_drop"])
    seed, alpha = final["bootstrap"]["seed"], final["bootstrap"]["alpha"]
    n_boot = int(final["bootstrap"]["n_boot"] if n_boot is None else n_boot)
    runs_dir = Path(runs_dir) if runs_dir else processed_dir(cfg) / "runs" / "rerank_frontier" / CUT
    reports = Path(report_dir) if report_dir else ROOT / cfg["paths"]["reports"]
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    config_sha = sha256(config)
    cohort = np.sort(np.asarray(data.eval_user_idx, dtype=np.int64))
    scorer = FinalScorer(data)

    ref_dir = processed_dir(cfg) / "runs" / "temporal" / CUT / front["reference_run"]
    ref_conf = json.loads((ref_dir / "config.json").read_text())
    if ref_conf.get("split_fingerprint") != data.split_fingerprint or ref_conf.get("k") != k:
        raise ValueError("reference run split/K differs from the frontier")
    ref_users, ref_recs = load_topk(ref_dir)
    _same_cohort(ref_users, cohort, "reference run")
    ref = scorer.score(ref_recs, ref_users, k)
    ref_name = f"SASRec ({front['reference_run']})"
    sources = {"reference": {"run": str(ref_dir.relative_to(ROOT)) if ref_dir.is_relative_to(ROOT) else str(ref_dir),
                             "topk_sha256": sha256(ref_dir / "topk.parquet"),
                             "config_sha256": sha256(ref_dir / "config.json")}}

    estimates, gates, points, frames, costs = [], [], [], {}, []
    for kind, key, sub in scope_frames(ref):
        estimates.append({"model": ref_name, "lambda": np.nan, "scope": kind, "stratum": key, **aggregate_final(sub, k)})
    for model in front["models"]:
        d = runs_dir / model
        rs = json.loads((d / "rerank_settings.json").read_text())
        # Every re-ranking parameter (grid, N, normalization, tie rules) must match; only the
        # report-side `frontier` block may grow, e.g. to add future models.
        if _rerank_params(rs["settings"]) != _rerank_params(settings):
            raise ValueError(f"{model}: run used different re-ranking settings; rerun it, do not mix grids")
        meta = json.loads((d / "candidate_config.json").read_text())
        if (meta["split_fingerprint"] != data.split_fingerprint or meta["cut"] != CUT
                or meta["k"] != k or meta["n_candidates"] != n):
            raise ValueError(f"{model}: candidate snapshot does not match the frontier contract")
        if sha256(d / "candidates.parquet") != meta["candidates_sha256"]:
            raise ValueError(f"{model}: candidate snapshot hash mismatch")
        base_users, base_recs = load_topk(d / "base")
        _same_cohort(base_users, cohort, f"{model} base")
        bench = pd.read_csv(d / "benchmark.csv")
        sources[model] = {"run": _rel(d), "run_config_sha256": rs["config_sha256"], "checkpoint": meta["checkpoint"], "checkpoint_sha256": meta["checkpoint_sha256"],
                          "candidates_sha256": meta["candidates_sha256"], "device": meta["device"],
                          "platform": meta["platform"], "generation_seconds": meta["generation_seconds"]}
        for lam in lambdas:
            sub_dir = d / f"lambda_{lam:g}"
            users, recs = load_topk(sub_dir)
            _same_cohort(users, cohort, f"{model} lambda {lam:g}")
            frame = scorer.score(recs, users, k)
            saved = pd.read_parquet(sub_dir / "per_user.parquet").set_index("user_idx").reindex(users)
            for col in ("ndcg", "recall", "delta_median"):
                if not np.allclose(saved[col], frame[col], rtol=1e-10, atol=1e-12, equal_nan=True):
                    raise ValueError(f"{model} lambda {lam:g}: rescored {col} differs from the saved run")
            replaced = _replaced(recs, base_recs)
            frame["replaced"] = replaced
            frames[model, lam] = frame
            status = pd.read_parquet(sub_dir / "optimizer_details.parquet").status.value_counts()
            for kind, key, sub in scope_frames(frame):
                estimates.append({"model": model, "lambda": lam, "scope": kind, "stratum": key,
                                  "pct_changed_lists": 100 * float((sub.replaced > 0).mean()) if len(sub) else np.nan,
                                  "mean_replaced": float(sub.replaced.mean()) if len(sub) else np.nan,
                                  **aggregate_final(sub, k)})
            gate = quality_gate(ref, frame, max_drop)
            gate.insert(0, "lambda", lam); gate.insert(0, "model", model)
            gates.append(gate)
            g = aggregate_final(frame, k)
            drops = gate.set_index("group").relative_drop
            timing = bench[(bench.phase == "frontier_rerank") & np.isclose(bench["lambda"], lam)]
            points.append({"model": model, "lambda": lam, "ndcg": g[f"nDCG@{k}"], "recall": g[f"Recall@{k}"],
                           "abs_delta": g[ABS_LABEL], "delta_median": g["Median %ΔMedian"],
                           "delta_p25": g["p25 %ΔMedian"], "delta_p75": g["p75 %ΔMedian"],
                           "pct_changed_lists": 100 * float((replaced > 0).mean()),
                           "mean_replaced": float(replaced.mean()),
                           **{f"drop_{grp}": float(drops[grp]) for grp in SCOPES},
                           "passes_all": bool(gate.passes.all()),
                           "invalid_history_median": int(status.get("invalid_history_median", 0)),
                           "rerank_seconds": float(timing.seconds.iloc[0]) if len(timing) else np.nan})
        costs.append({"model": model, "N": n, "users": len(cohort), "generation_s": meta["generation_seconds"],
                      "rerank_s_total": float(bench[bench.phase == "frontier_rerank"].seconds.sum()),
                      "ms_per_user_lambda>0": float(bench[(bench.phase == "frontier_rerank") & (bench["lambda"] > 0)].ms_per_user.mean()),
                      "device": meta["device"]})
    points = pd.DataFrame(points)
    estimates = pd.DataFrame(estimates)
    gates = pd.concat(gates, ignore_index=True)

    selection, paired = [], []
    for model in front["models"]:
        pick = select_lambda(points[points.model == model])
        row = points[(points.model == model) & np.isclose(points["lambda"], pick["lambda"] if pick["lambda"] is not None else -1)]
        selection.append({"model": model, **pick,
                          "abs_delta": float(row.abs_delta.iloc[0]) if len(row) else np.nan,
                          "ndcg": float(row.ndcg.iloc[0]) if len(row) else np.nan,
                          "drop_all": float(row.drop_all.iloc[0]) if len(row) else np.nan})
        if pick["lambda"] is None:
            continue
        chosen = frames[model, pick["lambda"]]
        for ref_label, a in [(f"{model} λ=0 (misma base del pool)", frames[model, 0.0]), (ref_name, ref)]:
            a_parts = {(kind, key): sub for kind, key, sub in scope_frames(a)}
            for kind, key, sub in scope_frames(chosen):
                if kind == "group_history":
                    continue
                pair = bootstrap_final(a_parts[kind, key], sub, n_boot=n_boot, seed=seed, alpha=alpha,
                                       metrics=None if kind == "global" else CORE)
                pair.insert(0, "stratum", key); pair.insert(0, "reference", ref_label)
                pair.insert(0, "lambda", pick["lambda"]); pair.insert(0, "model", model)
                paired.append(pair)
            print(f"{model}: paired bootstrap vs {ref_label} ({n_boot} draws)", flush=True)
    selection = pd.DataFrame(selection)
    paired = pd.concat(paired, ignore_index=True) if paired else pd.DataFrame()

    # λ=0 of the SASRec pool vs the original reference lists (tie-break differences only).
    tie = {}
    if ("SASRec", 0.0) in frames:
        same = (np.sort(load_topk(runs_dir / "SASRec" / "lambda_0")[1], axis=1) == np.sort(ref_recs, axis=1)).all(axis=1)
        tie = {"users_with_different_set": int((~same).sum()), "users": len(cohort)}

    figure = _figure(points, estimates, ref, front["models"], selection, max_drop, k, reports / "figures" / "reranking_frontier.png")
    points.to_csv(reports / "reranking_frontier_points.csv", index=False)
    estimates.to_csv(reports / "reranking_frontier_scopes.csv", index=False)
    gates.to_csv(reports / "reranking_frontier_quality.csv", index=False)
    paired.to_csv(reports / "reranking_frontier_paired.csv", index=False)
    selection.to_csv(reports / "reranking_frontier_selection.csv", index=False)
    manifest = {"task": "F12.2 #123", "cut": CUT, "k": k, "n_candidates": n, "lambdas": lambdas,
                "users": len(cohort), "cohort_sha256": hashlib.sha256(cohort.astype("<i8").tobytes()).hexdigest(),
                "split_fingerprint": data.split_fingerprint, "config": _rel(config),
                "config_sha256": config_sha, "quality": {"reference": front["reference_run"], "max_relative_ndcg_drop": max_drop},
                "bootstrap": {"n_boot": n_boot, "seed": seed, "alpha": alpha}, "sources": sources,
                "lambda0_vs_reference": tie, "selection": "validation only; test never read"}
    (reports / "reranking_frontier.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n")
    report = _render(reports, manifest, points, estimates, gates, selection, paired, costs, figure, ref_name, front["models"])
    print(f"-> {report}", flush=True)
    return {"report": report, "points": points, "selection": selection, "estimates": estimates, "paired": paired}


def _figure(points, estimates, ref, models, selection, max_drop, k, path):
    groups = estimates[estimates.scope.isin(["global", "group"])]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5), sharex=False)
    titles = {"all": "Global", "niche": "Usuarios niche", "middle": "Usuarios middle", "mainstream": "Usuarios mainstream"}
    chosen = {r.model: r["lambda"] for _, r in selection.iterrows() if r["lambda"] is not None and np.isfinite(r["lambda"])}
    for ax, scope in zip(axes.ravel(), SCOPES):
        rows = groups[groups.stratum == scope]
        refrow = rows[rows["lambda"].isna()].iloc[0]
        ref_ndcg, ref_abs = refrow[f"nDCG@{k}"], refrow[ABS_LABEL]
        ax.axhline((1 - max_drop) * ref_ndcg, color=INK2, lw=1, ls="--", zorder=1)
        ax.annotate(f"−{max_drop:.0%} nDCG SASRec", (1, (1 - max_drop) * ref_ndcg), xycoords=("axes fraction", "data"),
                    xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8, color=INK2)
        for i, model in enumerate(models):
            r = rows[rows.model == model].sort_values("lambda")
            st = STYLE[i % len(STYLE)]
            ax.plot(r[ABS_LABEL], r[f"nDCG@{k}"], color=st["color"], lw=2, marker=st["marker"], ms=6,
                    mec="white", mew=1.5, label=f"{model} + re-ranking", zorder=3)
            if scope == "all":  # grid endpoints once, offset per model to avoid collisions
                for lam, dy in ((r["lambda"].min(), -14 if i == 0 else 8), (r["lambda"].max(), -4 if i == 0 else 6)):
                    p = r[np.isclose(r["lambda"], lam)].iloc[0]
                    ax.annotate(f"λ={lam:g}", (p[ABS_LABEL], p[f"nDCG@{k}"]), xytext=(8, dy),
                                textcoords="offset points", fontsize=7.5, color=INK2)
            if model in chosen:
                p = r[np.isclose(r["lambda"], chosen[model])].iloc[0]
                # The chosen value lives in the legend: the rings sit too close to the axis for direct labels.
                ax.scatter([p[ABS_LABEL]], [p[f"nDCG@{k}"]], s=190, facecolors="none", edgecolors=st["color"], lw=2, zorder=4,
                           label=f"{model}: λ elegido = {chosen[model]:g}" if scope == "all" else None)
        ax.scatter([ref_abs], [ref_ndcg], marker="*", s=150, color=INK, zorder=5, label="SASRec sin re-ranking (referencia)")
        ax.set_title(titles[scope], fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Mediana de |Δ_u| (%)  ← menor es mejor", fontsize=9, color=INK2)
        ax.set_ylabel(f"nDCG@{k}  ↑", fontsize=9, color=INK2)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Frontera calidad–desajuste del re-ranking por mediana (validation)", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=150); plt.close(fig)
    return path


def _render(reports, manifest, points, estimates, gates, selection, paired, costs, figure, ref_name, models):
    k, lambdas = manifest["k"], manifest["lambdas"]
    q = manifest["quality"]
    L = ["# Frontera calidad–desajuste del re-ranking por mediana (F12.2)\n",
         "Generado por `python -m src.report.reranking_frontier` a partir de las corridas de "
         f"`python -m src.rerank.run --config {manifest['config']}`. Solo validation: "
         f"{manifest['users']:,} usuarios, catálogo completo menos lo escuchado antes del corte, Top-{k}. "
         "Popularidad, perfiles, grupos y quintiles se calculan solo con train. Test no se leyó.\n",
         "## Diseño fijado antes de los resultados\n",
         f"- Objetivo por usuario, exacto dentro del pool: suma q − λ·|mediana(P(lista)) − m_u| / m_u. "
         f"q es el softmax de los logits supervisados **condicional al pool Top-{manifest['n_candidates']}**; "
         "no es una probabilidad calibrada. Las listas no pueden incluir ítems fuera del pool.",
         f"- Grilla fija en la configuración: λ ∈ {{{', '.join(f'{x:g}' for x in lambdas)}}}. λ=0 reproduce la base "
         "canónica del pool (verificado al correr). Como q depende de cada modelo, un mismo λ no tiene el mismo efecto en SASRec y SQN.",
         f"- Calidad competitiva (ADR-010): caída relativa de nDCG@{k} ≤ {q['max_relative_ndcg_drop']:.0%} frente a "
         f"{ref_name}, global y en niche, middle y mainstream. Es un criterio práctico, no una prueba de no inferioridad.",
         "- Selección por modelo: entre los λ que cumplen las cuatro restricciones, menor mediana global de |Δ_u|; "
         "en empate, mayor nDCG global y luego menor λ. Si ningún λ cumple, se declara y no se relaja el umbral.\n",
         "## Selección\n"]
    sel = selection.copy()
    sel_view = pd.DataFrame({"modelo": sel.model, "λ elegido": [_lam(x) for x in sel["lambda"]],
                             "λ que cumplen": sel.n_passing, "en el borde superior": sel.upper_edge,
                             "Mediana |Δ| (%) ↓": sel.abs_delta, f"nDCG@{k} ↑": sel.ndcg,
                             "Caída relativa global": sel.drop_all})
    L.append(_table(sel_view) + "\n")
    for _, r in sel.iterrows():
        if r["lambda"] is None or not np.isfinite(r["lambda"]):
            L.append(f"- **{r.model}:** ningún λ de la grilla cumple las cuatro restricciones; no hay punto seleccionado.")
        elif r.upper_edge:
            L.append(f"- **{r.model}:** el punto elegido es el mayor λ de la grilla; la restricción de calidad no se activa "
                     "dentro de ella. Ver la columna de listas cambiadas para el grado de saturación.")
        else:
            L.append(f"- **{r.model}:** λ={r['lambda']:g} cumple las cuatro restricciones con la menor mediana global de |Δ_u| entre {r.n_passing} λ admisibles.")
    L += ["", f"![Frontera]({figure.relative_to(reports).as_posix()})\n",
          "Cada curva recorre la grilla de λ de un modelo. La estrella es la referencia de calidad; la línea punteada, "
          "el umbral de caída relativa; el anillo, el λ elegido.\n",
          "## Frontera global\n"]
    for model in models:
        p = points[points.model == model]
        view = pd.DataFrame({"λ": [f"{x:g}" for x in p["lambda"]], f"nDCG@{k} ↑": p.ndcg, f"Recall@{k} ↑": p.recall,
                             "Mediana |Δ| (%) ↓": p.abs_delta, "Mediana Δ (%) [ref. 0]": p.delta_median,
                             "p25 Δ (%)": p.delta_p25, "p75 Δ (%)": p.delta_p75,
                             "% listas cambiadas": p.pct_changed_lists, "Ítems reemplazados (media)": p.mean_replaced,
                             "Caída relativa global": p.drop_all, "Cumple las 4": p.passes_all})
        L += [f"### {model} + re-ranking\n", _table(view) + "\n"]
    ref_rows = estimates[estimates.model == ref_name]
    rg = ref_rows[ref_rows.scope.isin(["global", "group"])]
    L += [f"Referencia {ref_name}: " + "; ".join(f"{r.stratum} nDCG {r[f'nDCG@{k}']:.4f}, mediana |Δ| {r[ABS_LABEL]:.4f}%"
                                                for _, r in rg.iterrows()) + ".\n",
          "## Por grupo de usuario\n",
          "Mismos λ en cada grupo; la caída relativa se mide contra SASRec del mismo grupo. "
          "Grupo × quintil de historial está en `reranking_frontier_scopes.csv`.\n"]
    grp = estimates[(estimates.scope == "group") & estimates.model.isin(models)]
    gg = gates[gates.group != "all"].rename(columns={"group": "stratum"})
    grp = grp.merge(gg[["model", "lambda", "stratum", "relative_drop", "passes"]], on=["model", "lambda", "stratum"])
    for model in models:
        g = grp[grp.model == model].sort_values(["stratum", "lambda"])
        view = pd.DataFrame({"grupo": g.stratum, "λ": [f"{x:g}" for x in g["lambda"]], f"nDCG@{k} ↑": g[f"nDCG@{k}"],
                             "Mediana |Δ| (%) ↓": g[ABS_LABEL], "Mediana Δ (%) [ref. 0]": g["Median %ΔMedian"],
                             "% listas cambiadas": g.pct_changed_lists, "Caída relativa": g.relative_drop, "Cumple": g.passes})
        L += [f"### {model} + re-ranking\n", _table(view) + "\n"]
    if not paired.empty:
        def pview(rows):
            return _table(pd.DataFrame({"modelo": rows.model, "λ": [f"{x:g}" for x in rows["lambda"]], "ámbito": rows.stratum,
                                        "medida": rows.metric, "diferencia": rows.estimate, "IC bajo": rows.lo,
                                        "IC alto": rows.hi, "usuarios": rows.eligible_users}))
        own = paired[paired.reference.str.contains("λ=0") &
                     (((paired.stratum == "all") & paired.metric.isin(list(CORE))) |
                      paired.metric.isin(["ndcg", "abs_delta_median"]))]
        vs_ref = paired[(paired.reference == ref_name) & (paired.stratum == "all") & paired.metric.isin(list(CORE))]
        L += ["## Comparaciones pareadas del punto elegido\n",
              "Diferencia elegido − referencia, IC bootstrap por usuario. Mide variación entre usuarios, no entre "
              "semillas ni entrenamientos. Las diferencias de medianas son mediana(B) − mediana(A); |Δ| y Δ en pp.\n",
              "### Frente a la base del mismo pool (λ=0): efecto del re-ranking\n", pview(own) + "\n",
              f"### Frente a {ref_name}: referencia de calidad, global\n", pview(vs_ref) + "\n",
              "`reranking_frontier_paired.csv` incluye todas las medidas, regiones y grupos.\n"]
    reg = estimates[(estimates.scope == "global") & estimates.model.isin(models)]
    keep = {(r.model, 0.0) for _, r in selection.iterrows()} | {(r.model, r["lambda"]) for _, r in selection.iterrows()
                                                             if r["lambda"] is not None and np.isfinite(r["lambda"])}
    rows = []
    for _, r in reg.iterrows():
        if (r.model, r["lambda"]) in keep:
            for g in REGIONS:
                rows.append({"modelo": r.model, "λ": f"{r['lambda']:g}", "región": g, f"nDCG@{k} ↑": r[f"nDCG@{k} {g}"],
                             f"Recall micro@{k} ↑": r[f"Recall micro@{k} {g}"], "usuarios con relevantes": r[f"eligible_{g}"]})
    L += ["## Calidad por región de ítems (λ=0 y λ elegido)\n",
          "Head/middle/tail son regiones de ítems por masa de reproducciones de train; se usan para leer calidad "
          "observada, no como cuotas ni objetivo.\n", _table(pd.DataFrame(rows)) + "\n",
          "## Pool, costo y casos límite\n",
          _table(pd.DataFrame(costs).rename(columns={"model": "modelo", "users": "usuarios", "generation_s": "generación de candidatos (s)",
                                                      "rerank_s_total": "re-ranking, toda la grilla (s)",
                                                      "ms_per_user_lambda>0": "ms por usuario (λ>0)", "device": "dispositivo"})) + "\n"]
    inval = points.groupby("model").invalid_history_median.max()
    L.append("Perfiles con mediana de historial inválida (conservan la base, Δ indefinido): "
             + ", ".join(f"{m} {int(v)}" for m, v in inval.items()) + ".")
    tie = manifest["lambda0_vs_reference"]
    if tie:
        L.append(f"La base del pool SASRec (λ=0) y la lista original {ref_name} difieren en el conjunto Top-{k} para "
                 f"{tie['users_with_different_set']:,} de {tie['users']:,} usuarios (desempate determinista del pool).")
    L += ["", "## Alcance\n",
          "- La optimalidad cubre el objetivo aditivo dentro del pool declarado; no es optimalidad de nDCG ni del catálogo.",
          "- Una semilla por modelo base; los intervalos bootstrap no sustituyen réplicas de entrenamiento (F15).",
          "- La mediana de la lista puede coincidir con la del historial aun con extremos distintos; |Δ_u| resume solo ese desajuste central.",
          "- El re-ranking es un control de selección de lista, no RL ni la intervención central (SQN-Bias).\n",
          "## Artefactos\n",
          "`reports/reranking_frontier_{points,scopes,quality,paired,selection}.csv`, `reports/reranking_frontier.json` "
          "(hashes de checkpoints, candidatos, referencia, configuración y cohorte) y la figura. Listas, métricas por "
          f"usuario y detalles del optimizador permanecen en `{_rel(Path(manifest['sources'][models[0]]['run']).parent)}`.\n"]
    out = reports / "reranking.md"
    out.write_text("\n".join(L).rstrip() + "\n")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path)
    p.add_argument("--runs-dir", type=Path)
    p.add_argument("--n-boot", type=int, help="quick check only; the final value comes from config/data.yaml")
    p.add_argument("--report-dir", type=Path)
    a = p.parse_args()
    run(config=a.config, runs_dir=a.runs_dir, n_boot=a.n_boot, report_dir=a.report_dir)


if __name__ == "__main__":
    main()
