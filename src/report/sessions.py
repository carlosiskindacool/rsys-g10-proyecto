"""F1.4 — ¿Conviene cortar las trayectorias en sesiones? Evidencia para ADR-003.

Mide, sobre una muestra de usuarios de las secuencias temporales (F1.1), los huecos entre escuchas,
cómo quedarían las sesiones con un corte por inactividad y cuánto abarca una ventana de contexto.
Escribe reports/sessions.md.

    python -m src.report.sessions
"""
import numpy as np
import pandas as pd

from ..data.config import ROOT, load_config
from ..data.temporal import load_sequences, sequences_dir


def session_stats(ev, gap_s=1800):
    """Agrega columnas `gap` y `sess` (sesión por usuario con corte `gap_s`) y devuelve una fila por sesión.

    `ev` debe venir ordenado por (user_idx, ts), como lo entrega `load_sequences`.
    """
    ev = ev.copy()
    ev["gap"] = ev.groupby("user_idx").ts.diff()
    ev["sess"] = (ev.gap.isna() | (ev.gap > gap_s)).groupby(ev.user_idx).cumsum()
    s = ev.groupby(["user_idx", "sess"]).agg(n=("ts", "size"), first=("is_first_listen", "sum"),
                                              start=("ts", "min"), end=("ts", "max"))
    s["dur"] = s.end - s.start
    return ev, s.reset_index()


def window_span(ev, w):
    """Para usuarios con al menos `w` eventos: sesiones, días e ítems nuevos en sus últimos `w` eventos."""
    last = ev.groupby("user_idx").tail(w)
    span = last.groupby("user_idx").agg(n=("ts", "size"), sess=("sess", "nunique"),
                                        days=("ts", lambda t: (t.max() - t.min()) / 86400),
                                        nuevos=("is_first_listen", "sum"))
    return span[span.n == w]


def run(cfg=None, n_users=5000, seed=0, gap_min=30, windows=(50, 200)):
    cfg = cfg or load_config()
    users = pd.read_parquet(sequences_dir(cfg) / "users.parquet").user_idx.to_numpy()
    sample = np.random.default_rng(seed).choice(users, size=min(n_users, len(users)), replace=False)
    ev, s = session_stats(load_sequences(cfg, users=sample), gap_min * 60)
    g = ev.gap.dropna().to_numpy() / 60
    f = ev[ev.is_first_listen]
    fg = f.groupby("user_idx").ts.diff().dropna().to_numpy() / 60
    pct = lambda a, q: ", ".join(f"{v:,.1f}" for v in np.percentile(a, q))

    L = []; w = L.append
    w("# ¿Sesiones o trayectorias continuas? (F1.4)\n")
    w(f"_Generado por `src/report/sessions.py` sobre {len(sample):,} usuarios al azar (seed {seed}) de "
      f"`data/processed/sequences/`: {len(ev):,} eventos. Insumo de "
      "[ADR-003](../docs/decisions/ADR-003-sesiones.md)._\n")
    w("## Huecos entre escuchas consecutivas\n")
    w(f"Percentiles 10/25/50/75/90/99, en minutos: {pct(g, [10, 25, 50, 75, 90, 99])}.\n")
    w("| Hueco | % de los huecos |\n|---|---|")
    for thr, lab in [(30, "> 30 min"), (60, "> 1 h"), (360, "> 6 h"), (1440, "> 1 día"), (10080, "> 1 semana")]:
        w(f"| {lab} | {np.mean(g > thr):.1%} |")
    w("")
    w(f"## Sesiones con corte de {gap_min} minutos de inactividad\n")
    per_user = s.groupby("user_idx").size()
    w("| Medida | Valor |\n|---|---|")
    w(f"| Sesiones por usuario (mediana) | {per_user.median():,.0f} |")
    w(f"| Escuchas por sesión, p25/p50/p75/p90 | {pct(s.n, [25, 50, 75, 90])} |")
    w(f"| Sesiones con una sola escucha | {np.mean(s.n == 1):.1%} |")
    w(f"| Duración de sesión en minutos, p50/p90 | {pct(s.dur / 60, [50, 90])} |")
    w(f"| Descubrimientos por sesión, p50/p75/p90 | {pct(s['first'], [50, 75, 90])} |")
    w(f"| Sesiones sin ningún descubrimiento | {np.mean(s['first'] == 0):.1%} |")
    w("")
    w("## Huecos entre descubrimientos consecutivos (puntos de decisión del RL, ADR-002)\n")
    w(f"Percentiles 50/75/90, en minutos: {pct(fg, [50, 75, 90])}. "
      f"Separados por más de {gap_min} min: {np.mean(fg > gap_min):.1%}; por más de 1 día: {np.mean(fg > 1440):.1%}.\n")
    w("## Qué abarca una ventana de contexto\n")
    w("| Ventana (últimos eventos) | Sesiones (mediana) | Días (mediana) | Ítems nuevos (mediana) |\n|---|---|---|---|")
    for win in windows:
        sp = window_span(ev, win)
        w(f"| {win} | {sp.sess.median():,.0f} | {sp.days.median():,.1f} | {sp.nuevos.median():,.0f} |")
    w("")
    out = ROOT / cfg["paths"]["reports"] / "sessions.md"
    out.write_text("\n".join(L))
    return out


if __name__ == "__main__":
    print(run())
