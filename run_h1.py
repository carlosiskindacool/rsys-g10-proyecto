#!/usr/bin/env python
"""Pipeline completo de H1. Reproducible con `python run_h1.py` (seed 42 por defecto).

    datos -> split -> popularidad(train) -> Random / MostPopular / ItemKNN
          -> nDCG@10, Recall@10, %ΔMedian, ARP@10 -> tablas, figuras y reportes

Salidas:
    reports/data_analysis.md    auditoría del dataset y análisis descriptivo
    reports/h1_results.md       resultados de los tres baselines
    reports/rl_feasibility.md   factibilidad de la extensión secuencial (SQN)
    reports/h1_draft.md         borrador editable del informe H1
    reports/figures/*.png
"""
import argparse
import time

from src.data.audit import run as audit
from src.data.build import build_global
from src.data.config import load_config
from src.data.download import download_raw
from src.data.sequences import run as rl_feasibility
from src.data.split import build_split
from src.report.h1_draft import run as draft
from src.report.h1_results import run as results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=None, help="seed del split (default: config)")
    ap.add_argument("--k", type=int, default=None, help="largo de la lista (default: config)")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-rl", action="store_true", help="omitir el barrido de 253M eventos")
    a = ap.parse_args()
    cfg = load_config()
    seed = cfg["split"]["seed"] if a.seed is None else a.seed
    k = cfg["evaluation"]["k"] if a.k is None else a.k

    def step(label, fn, *args, **kw):
        t = time.time()
        print(f"\n=== {label} ===", flush=True)
        out = fn(*args, **kw)
        print(f"--- {label}: {time.time()-t:.0f}s", flush=True)
        return out

    if not a.skip_download:
        step("descarga y verificación md5", download_raw, cfg)
    step("tablas globales", build_global, cfg)
    step("split 80/20", build_split, cfg, seed)
    step("auditoría + EDA", audit, cfg, seed)
    _, summary, bygroup = step("baselines y evaluación", results, cfg, seed, k)
    if not a.skip_rl:
        step("factibilidad SQN", rl_feasibility, cfg, seed)
    step("borrador H1", draft, cfg, seed, k)
    print("\nReportes en reports/ · figuras en reports/figures/")
    print(summary.to_string())


if __name__ == "__main__":
    main()
