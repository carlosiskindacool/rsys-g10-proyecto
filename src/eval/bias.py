"""Métricas de popularity bias.

Principal — %ΔMedian, siguiendo la lógica de Lesota et al. (2021): comparar la
popularidad de lo que el usuario YA escucha con la de lo que el modelo le ofrece.

    history_median(u)      = mediana de popularity(i) sobre el historial de TRAIN de u
    recommended_median(u)  = mediana de popularity(i) sobre su lista recomendada
    ΔMedian(u)             = 100 · (recommended_median(u) − history_median(u)) / history_median(u)

    > 0  el modelo recomienda más popular que el perfil del usuario
    ≈ 0  recomienda en línea con su perfil
    < 0  recomienda menos popular

Suite final ADR-010: mediana del valor ABSOLUTO por usuario como magnitud principal,
acompañada por mediana/p25/p75 con signo. El signo tiene referencia cero.
ARP se conserva como utilidad histórica para reproducir entregas, fuera de la suite final.
"""
import numpy as np


def history_median(hist_items, pop):
    return np.array([np.median(pop[h]) if len(h) else np.nan for h in hist_items])


def delta_median(hist_med, rec_med):
    """ΔMedian(u) en %. NaN donde history_median = 0 (no se oculta: se cuenta aparte)."""
    out = np.full(len(hist_med), np.nan, dtype=np.float64)
    ok = (hist_med > 0) & np.isfinite(hist_med) & np.isfinite(rec_med)
    out[ok] = 100.0 * (rec_med[ok] - hist_med[ok]) / hist_med[ok]
    return out


def arp(recs, pop):
    """ARP@k: popularidad media de los k ítems recomendados, por usuario."""
    return pop[recs].mean(axis=1)


def summarize(delta):
    """Resumen de la distribución de ΔMedian entre usuarios."""
    d = delta[~np.isnan(delta)]
    return {"median": float(np.median(d)), "mean": float(d.mean()),
            "p25": float(np.percentile(d, 25)), "p75": float(np.percentile(d, 75)),
            "n": int(len(d)), "n_undefined": int(np.isnan(delta).sum())}
