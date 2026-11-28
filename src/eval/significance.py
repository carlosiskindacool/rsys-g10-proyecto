"""F4.4 — Intervalos de confianza y test pareado por usuario para comparar dos modelos.

Los dos modelos se evalúan sobre los MISMOS usuarios, así que se comparan usuario a usuario: eso elimina la
variación entre usuarios (a uno le va bien con cualquier modelo, a otro mal) y deja solo la diferencia
entre modelos.

Bootstrap pareado. Se remuestrean usuarios con reposición, n_boot veces, y en cada remuestreo se calcula el
estadístico de B menos el de A sobre la MISMA muestra de usuarios. El IC es el percentil (α/2, 1 − α/2).

    stat="mean"    nDCG, Recall, ARP, APLT: se reportan como media entre usuarios, así que el estadístico es
                   la diferencia de medias, que es igual a la media de las diferencias por usuario.
    stat="median"  %ΔMedian: se reporta como MEDIANA entre usuarios (Entrega 1). La mediana de las
                   diferencias no es la diferencia de las medianas, así que el estadístico es
                   median(B) − median(A), recalculado en cada remuestreo sobre los mismos usuarios.

Test de Wilcoxon de rangos con signo sobre las diferencias por usuario (scipy). No asume normalidad.
Descarta los usuarios con diferencia exactamente 0 (zero_method="wilcox"), que en nDCG son muchos: los
usuarios sin aciertos en ninguno de los dos modelos. Se reporta cuántos quedan.

El bootstrap mide la variación entre USUARIOS, no entre entrenamientos: dos semillas del mismo modelo
también difieren. Para eso está F15 (varias semillas).
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon as _wilcoxon

# Estadístico con que se reporta cada métrica por usuario (columnas de `evaluate`).
STATS = {"abs_delta_median": "median", "ndcg": "mean", "recall": "mean", "arp": "mean", "aplt": "mean", "delta_median": "median"}
LABELS = {"abs_delta_median": "Median abs %ΔMedian", "ndcg": "nDCG@10", "recall": "Recall@10", "arp": "ARP@10", "aplt": "APLT@10",
          "delta_median": "Median %ΔMedian"}
N_BOOT = 1000


def paired_values(a, b, col):
    """(x_a, x_b) alineados por user_idx. Solo usuarios presentes en los dos y sin NaN en `col`."""
    m = a[["user_idx", col]].merge(b[["user_idx", col]], on="user_idx", suffixes=("_a", "_b"))
    m = m.dropna(subset=[f"{col}_a", f"{col}_b"])
    return m[f"{col}_a"].to_numpy(np.float64), m[f"{col}_b"].to_numpy(np.float64)


def _stat(x, stat):
    if stat == "mean":
        return x.mean(axis=-1)
    if stat == "median":
        return np.median(x, axis=-1)
    raise ValueError(f"stat debe ser 'mean' o 'median', no {stat!r}")


def paired_bootstrap(xa, xb, stat="mean", n_boot=N_BOOT, seed=0, alpha=0.05, chunk=50):
    """Diferencia stat(B) − stat(A) con IC por bootstrap pareado sobre usuarios.

    `xa`, `xb`: valores por usuario alineados (mismo orden de usuarios). Remuestrea en bloques de `chunk`
    para no materializar n_boot × n índices a la vez.
    """
    xa, xb = np.asarray(xa, np.float64), np.asarray(xb, np.float64)
    if xa.shape != xb.shape or xa.ndim != 1:
        raise ValueError("xa y xb deben ser vectores del mismo largo (los mismos usuarios)")
    n = len(xa)
    if n == 0:
        raise ValueError("no hay usuarios en común")
    est = float(_stat(xb, stat) - _stat(xa, stat))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - s), n))
        boots[s:s + len(idx)] = _stat(xb[idx], stat) - _stat(xa[idx], stat)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"stat": stat, "estimate": est, "lo": float(lo), "hi": float(hi), "n": n,
            "excludes_zero": bool(lo > 0 or hi < 0), "n_boot": n_boot, "seed": seed, "alpha": alpha}


def wilcoxon_test(xa, xb):
    """Wilcoxon de rangos con signo sobre B − A. p = 1 si todas las diferencias son 0."""
    d = np.asarray(xb, np.float64) - np.asarray(xa, np.float64)
    n_nonzero = int(np.count_nonzero(d))
    if n_nonzero == 0:
        return {"p_value": 1.0, "n_nonzero": 0}
    return {"p_value": float(_wilcoxon(d, zero_method="wilcox").pvalue), "n_nonzero": n_nonzero}


def compare(a, b, cols=None, n_boot=N_BOOT, seed=0, alpha=0.05):
    """Tabla B − A, una fila por métrica: estimación, IC, si excluye 0 y p de Wilcoxon.

    `a`, `b`: métricas por usuario (salida de `evaluate` o `per_user.parquet`). `cols` por defecto: las de
    STATS presentes en los dos.
    """
    cols = cols or [c for c in STATS if c in a.columns and c in b.columns]
    rows = {}
    for c in cols:
        xa, xb = paired_values(a, b, c)
        r = paired_bootstrap(xa, xb, STATS[c], n_boot, seed, alpha)
        r.update(wilcoxon_test(xa, xb))
        r["base_a"], r["base_b"] = float(_stat(xa, STATS[c])), float(_stat(xb, STATS[c]))
        rows[LABELS.get(c, c)] = r
    return pd.DataFrame(rows).T
