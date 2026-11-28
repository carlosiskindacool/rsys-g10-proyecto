"""Rescore saved temporal lists with ADR-010; no model fitting or test-based selection.

    python -m src.report.final_metrics --cut val
    python -m src.report.final_metrics --cut test

Discovers complete-cohort runs, including future models, and records omitted pilots.
Writes separate final-suite artifacts; preserves the original run and historical report.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..eval.final import ABS_LABEL, REGIONS, FinalScorer, aggregate_final, quality_gate, scope_frames
from ..eval.final_statistics import CORE, bootstrap_final
from ..eval.persist import load_topk


def _hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def discover_runs(base):
    return [p.parent for p in sorted(Path(base).glob("*/topk.parquet")) if (p.parent / "config.json").exists()]


def _table(frame):
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.4f}" if np.isfinite(v) else "—"
        return str(v).replace("|", "\\|").replace("\n", " ")
    labels = {ABS_LABEL: "Mediana abs Δ (%) ↓", "Median %ΔMedian": "Mediana Δ (%) [objetivo 0]",
              "p25 %ΔMedian": "p25 Δ (%)", "p75 %ΔMedian": "p75 Δ (%)",
              "relative_drop": "Caída relativa (fracción)",
              "reference_ndcg": "nDCG referencia ↑", "candidate_ndcg": "nDCG candidato ↑"}
    cols = [labels.get(c, c + " ↑" if c.startswith(("nDCG@", "Recall@")) else c) for c in frame.columns]
    return "\n".join(["| " + " | ".join(map(fmt, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)])


def _compatibility(source, scored):
    """The existing accuracy and signed delta must be unchanged by the new suite."""
    p = source / "per_user.parquet"
    if not p.exists():
        return {"checked": False, "reason": "no previous per-user metrics"}
    old = pd.read_parquet(p)
    if old.user_idx.duplicated().any() or set(old.user_idx) != set(scored.user_idx):
        raise ValueError(f"previous metric cohort differs in {source}")
    a, b = old.set_index("user_idx").sort_index(), scored.set_index("user_idx").sort_index()
    checked = []
    for c in ("ndcg", "recall", "delta_median"):
        if c in a:
            if not np.allclose(a[c], b[c], rtol=1e-10, atol=1e-12, equal_nan=True):
                raise ValueError(f"historical metric changed: {source.name}/{c}")
            checked.append(c)
    return {"checked": True, "columns": checked}


def run(cfg=None, cut="val", n_boot=None, models=None, data=None, output_dir=None, report_dir=None):
    cfg = cfg or load_config()
    data = data if data is not None else load_temporal_dataset(cut, cfg)
    if getattr(data, "cut", cut) != cut:
        raise ValueError("dataset cut does not match the requested evaluation")
    settings = cfg["evaluation"]["final"]
    k = int(cfg["evaluation"]["k"])
    n_boot = int(settings["bootstrap"]["n_boot"] if n_boot is None else n_boot)
    seed, alpha = settings["bootstrap"]["seed"], settings["bootstrap"]["alpha"]
    users = np.sort(np.asarray(data.eval_user_idx))
    if not len(users) or len(np.unique(users)) != len(users):
        raise ValueError("evaluation cohort must be nonempty and unique")
    base = processed_dir(cfg) / "runs" / "temporal" / cut
    out = Path(output_dir) if output_dir else processed_dir(cfg) / "runs" / "final_metrics" / cut
    reports = Path(report_dir) if report_dir else ROOT / cfg["paths"]["reports"]
    out.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    scorer = FinalScorer(data)
    frames, omitted, sources = {}, [], {}
    requested = set(models) if models is not None else None
    available = discover_runs(base)
    if requested is not None:
        missing = requested - {p.name for p in available}
        if missing:
            raise ValueError(f"requested saved runs not found: {sorted(missing)}")
    for source in available:
        if requested is not None and source.name not in requested:
            continue
        conf = json.loads((source / "config.json").read_text())
        got_users, recs = load_topk(source)
        if not np.array_equal(got_users, users):
            if requested is not None:
                raise ValueError(f"requested run {source.name} does not cover the fixed evaluation cohort")
            omitted.append({"run": source.name, "users": len(got_users), "reason": "different cohort; pilot omitted"})
            continue
        if conf.get("cut") != cut or conf.get("k") != k or recs.shape[1] != k:
            raise ValueError(f"cut/k mismatch: {source}")
        if conf.get("split_fingerprint") != data.split_fingerprint:
            raise ValueError(f"train/split fingerprint mismatch: {source}")
        # The _eval suffix identifies full evaluation folders, not a model variant.
        name = source.name[:-5] if source.name.endswith("_eval") and source.name[:-5] == conf.get("model") else source.name
        if name in frames:
            raise ValueError(f"ambiguous complete-cohort runs for {name}; specify --models")
        frame = scorer.score(recs, got_users, k)
        compatibility = _compatibility(source, frame)
        dest = out / name
        dest.mkdir(exist_ok=True)
        frame.to_parquet(dest / "per_user.parquet", index=False)
        sources[name] = {"path": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
                         "topk_sha256": _hash(source / "topk.parquet"),
                         "config_sha256": _hash(source / "config.json"),
                         "compatibility": compatibility, "source_config": conf}
        frames[name] = frame
        print(f"{cut}/{name}: rescored {len(frame):,} users; historical metrics checked", flush=True)
    if not frames:
        raise ValueError("no complete-cohort saved runs available")

    estimates, intervals, comparisons, checks = [], [], [], []
    scopes = {model: list(scope_frames(frame)) for model, frame in frames.items()}
    reference = settings["reference_model"]
    for model, parts in scopes.items():
        for kind, key, sub in parts:
            estimates.append({"model": model, "scope": kind, "stratum": key, **aggregate_final(sub, k)})
            ci = bootstrap_final(sub, n_boot=n_boot, seed=seed, alpha=alpha)
            ci.insert(0, "stratum", key); ci.insert(0, "scope", kind); ci.insert(0, "model", model)
            intervals.append(ci)
        print(f"{cut}/{model}: bootstrap finished ({n_boot} draws; global, groups and train strata)", flush=True)
        if reference in frames:
            gate = quality_gate(frames[reference], frames[model], settings["max_relative_ndcg_drop"])
            gate.insert(0, "model", model)
            checks.append(gate)
            if model != reference:
                a_parts = {(kind, key): sub for kind, key, sub in scopes[reference]}
                for kind, key, sub in parts:
                    pair = bootstrap_final(a_parts[kind, key], sub, n_boot=n_boot, seed=seed, alpha=alpha,
                                           metrics=None if kind == "global" else CORE)
                    pair.insert(0, "stratum", key); pair.insert(0, "scope", kind)
                    pair.insert(0, "candidate", model); pair.insert(0, "reference", reference)
                    comparisons.append(pair)
    estimates = pd.DataFrame(estimates)
    intervals = pd.concat(intervals, ignore_index=True)
    comparisons = pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()
    checks = pd.concat(checks, ignore_index=True) if checks else pd.DataFrame()
    estimates.to_csv(out / "estimates.csv", index=False)
    intervals.to_csv(out / "intervals.csv", index=False)
    comparisons.to_csv(out / "paired_comparisons.csv", index=False)
    checks.to_csv(out / "quality_checks.csv", index=False)
    manifest = {"suite": "ADR-010", "cut": cut, "k": k, "users": len(users),
                "cohort_sha256": hashlib.sha256(users.astype("<i8").tobytes()).hexdigest(),
                "split_fingerprint": data.split_fingerprint, "settings": settings,
                "bootstrap": {"n_boot": n_boot, "seed": seed, "alpha": alpha},
                "sources": sources, "omitted": omitted,
                "selection": "validation only; test is descriptive and cannot select configurations"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str) + "\n")

    report = render_report(out, reports)
    return {"report": report, "output": out, "estimates": estimates, "intervals": intervals,
            "comparisons": comparisons, "quality_checks": checks, "manifest": manifest}



def render_report(out, reports):
    """Render persisted numeric artifacts without rescoring or repeating the bootstrap."""
    out, reports = Path(out), Path(reports)
    manifest = json.loads((out / "manifest.json").read_text())
    cut, k, n_users = manifest["cut"], manifest["k"], manifest["users"]
    settings, omitted = manifest["settings"], manifest["omitted"]
    n_boot, seed = manifest["bootstrap"]["n_boot"], manifest["bootstrap"]["seed"]
    reference = settings["reference_model"]
    estimates, intervals = pd.read_csv(out / "estimates.csv"), pd.read_csv(out / "intervals.csv")
    def optional(name):
        p = out / name
        return pd.read_csv(p) if p.stat().st_size > 1 else pd.DataFrame()
    comparisons, checks = optional("paired_comparisons.csv"), optional("quality_checks.csv")
    lines = [f"# Suite final de evaluación — {cut}\n",
             f"Generado por `python -m src.report.final_metrics --cut {cut} --n-boot {n_boot}`. "
             f"{n_users:,} usuarios comunes; {n_boot} remuestreos por usuario, seed {seed}. "
             "Popularidad, perfiles y quintiles solo con train.\n",
             "## Definiciones y lectura\n",
             "Para cada usuario, Δ = 100 × (mediana de popularidad recomendada − mediana del historial) / "
             "mediana del historial. Historial: ítems distintos de train; P(i): reproducciones totales de train. "
             "La magnitud principal es mediana(|Δ|) ↓, tomando valor absoluto antes de agregar. "
             "La mediana y p25/p75 con signo tienen referencia 0: positivo significa más popular que el historial.\n",
             "nDCG/Recall ↑ miden relevancia observada. nDCG regional conserva posiciones del Top-10 completo y "
             "normaliza con los relevantes de esa región; excluye usuarios sin relevantes allí. Recall micro "
             "regional es suma de aciertos / suma de relevantes, recalculada como cociente en cada bootstrap. "
             "Head/middle/tail son regiones de ítems; niche/middle/mainstream son grupos de usuarios.\n",
             "Δ está en porcentaje respecto al historial; diferencias entre porcentajes se expresan en puntos "
             "porcentuales (pp). nDCG/Recall están en [0,1]. Los intervalos son percentiles bootstrap sobre "
             "usuarios, con réplicas indefinidas contadas; no miden variación entre semillas de entrenamiento. "
             "Definiciones completas: [ADR-010](../docs/decisions/ADR-010-reenfoque-cierre.md).\n"]
    core_cols = ["model", "stratum", "usuarios", "quality_eligible", "delta_eligible", f"nDCG@{k}",
                 f"Recall@{k}", ABS_LABEL, "Median %ΔMedian", "p25 %ΔMedian", "p75 %ΔMedian"]
    for kind, title in [("global", "Global"), ("group", "Por grupo de usuario"),
                        ("group_history", "Por grupo × quintil fijo de historial")]:
        table = estimates[estimates.scope == kind][core_cols].copy()
        for metric, label in [("ndcg", "IC nDCG"), ("abs_delta_median", "IC magnitud Δ")]:
            lookup = intervals[(intervals.scope == kind) & (intervals.metric == metric)].set_index(["model", "stratum"])
            table[label] = [f"[{lookup.loc[(m,s),'lo']:.4f}, {lookup.loc[(m,s),'hi']:.4f}]" for m,s in zip(table.model,table.stratum)]
        lines += [f"## {title}\n", _table(table) + "\n"]
    regional = []
    for _, row in estimates[estimates.scope == "global"].iterrows():
        for g in REGIONS:
            if f"nDCG@{k} {g}" in row:
                regional.append({"model": row.model, "region": g, "nDCG ↑": row[f"nDCG@{k} {g}"],
                                 "Recall micro ↑": row[f"Recall micro@{k} {g}"],
                                 "eligible_users": row[f"eligible_{g}"], "relevants": row[f"relevant_{g}"]})
    lines += ["## Calidad por región de ítems\n", _table(pd.DataFrame(regional)) + "\n",
              "Los CSV contienen también cortes regionales por grupo/quintil, sus intervalos y soporte de unseen.\n"]
    if not checks.empty:
        lines += ["## Restricción de calidad\n",
                  f"Caída relativa de nDCG ≤ {settings['max_relative_ndcg_drop']:.0%} frente a {reference}, "
                  "global y en cada grupo. Una referencia cero o un grupo sin elegibles produce restricción "
                  "indefinida, no aprobación. Estos controles se usan para elegir solo en validation; "
                  "en test se informan descriptivamente.\n", _table(checks) + "\n"]
    else:
        lines += [f"Referencia {reference} ausente: no se aplicó selección ni restricción de calidad.\n"]
    if not comparisons.empty:
        cols = ["reference", "candidate", "metric", "estimate", "lo", "hi", "eligible_users", "n_boot_valid"]
        lines += ["## Comparaciones pareadas globales (candidato − referencia)\n",
                  _table(comparisons[comparisons.scope == "global"][cols]) + "\n",
                  "Las diferencias de medianas son mediana(B) − mediana(A); no mediana de diferencias. "
                  "Los CSV incluyen comparaciones pareadas de las medidas centrales por grupo y quintil.\n"]
    if omitted:
        lines += ["## Corridas omitidas por cohorte distinta\n", _table(pd.DataFrame(omitted)) + "\n"]
    lines += ["## Artefactos reproducibles\n",
              f"Directorio: `{out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}`. `manifest.json` identifica listas/configuraciones mediante SHA-256, "
              "cohorte, split y parámetros. `estimates.csv`, `intervals.csv`, `paired_comparisons.csv` y "
              "`quality_checks.csv` contienen los valores completos. Las listas originales permanecen en "
              "su directorio de origen; no se entrenó ningún modelo.\n"]
    report = reports / f"final_metrics_{cut}.md"
    report.write_text("\n".join(lines).rstrip() + "\n")
    print(f"-> {report}", flush=True)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut", choices=["val", "test"], default="val")
    parser.add_argument("--n-boot", type=int)
    parser.add_argument("--models", nargs="+", help="saved directory names; no implicit cohort intersection")
    args = parser.parse_args()
    run(cut=args.cut, n_boot=args.n_boot, models=args.models)


if __name__ == "__main__":
    main()
