"""Fase 9 — ¿permiten los datos construir secuencias para un modelo tipo SQN?

Xin et al. (2020) entrenan sobre secuencias x1 -> x2 -> ... -> xt, donde el estado es
el historial previo y el siguiente ítem es la acción observada. Esto exige poder
ORDENAR las interacciones de cada usuario sin ambigüedad.

Este módulo recorre `userid_trackid_timestamp.tsv.bz2` en streaming (≈253M filas, nunca
se carga entero) y escribe reports/rl_feasibility.md. NO implementa SQN.
"""
import json

import numpy as np
import pandas as pd

from ..viz import SERIES, ccdf, finish, new_fig
from .build import processed_dir
from .config import ROOT, load_config
from .raw import iter_events

T = dict(min_users_seq10=10_000, max_tie_rate=0.05, min_median_len=20)


def scan_events(cfg=None, cache=True, chunksize=5_000_000, verbose=True):
    """Un barrido del archivo de eventos. Devuelve (resumen, stats por usuario)."""
    cfg = cfg or load_config()
    pdir = processed_dir(cfg)
    js, pq = pdir / "event_scan.json", pdir / "user_events.parquet"
    if cache and js.exists() and pq.exists():
        return json.loads(js.read_text()), pd.read_parquet(pq)

    rows = miss = ties = out_of_order = 0
    tmin, tmax = None, None
    per_user = []
    last_u, last_ts = None, None
    tracks = set()
    for n, ch in enumerate(iter_events(cfg, chunksize=chunksize)):
        rows += len(ch)
        ts = ch.timestamp
        miss += int(ts.isna().sum() + (ts == "").sum())
        lo, hi = ts.min(), ts.max()
        tmin = lo if tmin is None else min(tmin, lo)
        tmax = hi if tmax is None else max(tmax, hi)
        tracks.update(ch.track_id.unique().tolist())

        # empates y orden: comparación con la fila anterior, cruzando el borde del bloque
        pu = ch.user_id.shift(1)
        pt = ts.shift(1)
        if last_u is not None:
            pu.iloc[0], pt.iloc[0] = last_u, last_ts
        same_user = ch.user_id.eq(pu)
        ties += int((same_user & ts.eq(pt)).sum())
        # el archivo viene en orden descendente por usuario; cualquier salto hacia adelante rompe
        out_of_order += int((same_user & ts.gt(pt)).sum())
        last_u, last_ts = ch.user_id.iloc[-1], ts.iloc[-1]

        g = ch.groupby("user_id").agg(n_events=("timestamp", "size"),
                                      first_ts=("timestamp", "min"),
                                      last_ts=("timestamp", "max"))
        per_user.append(g.reset_index())
        if verbose:
            print(f"  eventos: {rows:,} filas ({n+1} bloques)", flush=True)

    pu = pd.concat(per_user).groupby("user_id").agg(
        n_events=("n_events", "sum"), first_ts=("first_ts", "min"), last_ts=("last_ts", "max")
    ).reset_index()
    res = {"rows": rows, "users": int(len(pu)), "tracks": len(tracks), "missing_ts": miss,
           "tied_ts_within_user": ties, "out_of_order": out_of_order,
           "ts_min": str(tmin), "ts_max": str(tmax)}
    pdir.mkdir(parents=True, exist_ok=True)
    js.write_text(json.dumps(res, indent=2))
    pu.to_parquet(pq, index=False)
    return res, pu


def fig_sequence_lengths(n_events, name="fig5_largo_de_secuencia"):
    fig, ax = new_fig(7.2, 3.9)
    ccdf(ax, n_events, SERIES[0], (10, 100, 1_000, 10_000))
    ax.set_xlabel("escuchas registradas por usuario (escala log)", color="#52514e", fontsize=9)
    ax.set_ylabel("% de usuarios con al menos esa cantidad", color="#52514e", fontsize=9)
    return finish(fig, name, "Largo de secuencia por usuario",
                  "eventos individuales con timestamp · insumo de un modelo secuencial")


def run(cfg=None, seed=42):
    cfg = cfg or load_config()
    res, pu = scan_events(cfg)
    ne = pu.n_events.to_numpy()
    tie_rate = res["tied_ts_within_user"] / res["rows"]

    L = []; w = L.append
    w("# Factibilidad de la extensión con Reinforcement Learning (SQN)\n")
    w("_Generado por `src/data/sequences.py`. **No se implementa SQN en H1**: este reporte solo "
      "determina si los datos lo permitirían._\n")

    w("## 1. Qué necesita el método\n")
    w("Xin et al. (2020), *Self-Supervised Reinforcement Learning for Recommender Systems*, entrenan "
      "sobre secuencias de interacción por usuario\n")
    w("```\nx1 -> x2 -> ... -> xt -> x_{t+1}\n```\n")
    w("donde el estado se construye con el historial previo y el siguiente ítem observado hace de "
      "acción. Requisitos concretos: (i) un orden temporal por usuario, (ii) secuencias suficientemente "
      "largas, (iii) poder separar train/test de forma temporal.\n")

    w("## 2. Qué hay en los datos\n")
    w("| Medida | Valor |\n|---|---|")
    w(f"| Eventos con timestamp | {res['rows']:,} |")
    w(f"| Usuarios con eventos | {res['users']:,} |")
    w(f"| Tracks distintos | {res['tracks']:,} |")
    w(f"| Timestamps faltantes o vacíos | {res['missing_ts']:,} |")
    w(f"| Rango temporal | {res['ts_min']} — {res['ts_max']} |")
    w(f"| Eventos con timestamp repetido dentro del mismo usuario | {res['tied_ts_within_user']:,} ({tie_rate:.3%}) |")
    w(f"| Eventos fuera del orden del archivo | {res['out_of_order']:,} ({res['out_of_order']/res['rows']:.2%}) |")
    w("")
    w("Granularidad del timestamp: segundos (`YYYY-MM-DD HH:MM:SS`). El archivo viene **agrupado por "
      "usuario** y mayoritariamente ordenado por tiempo descendente, pero no del todo: "
      f"{res['out_of_order']:,} eventos ({res['out_of_order']/res['rows']:.2%}) rompen ese orden. "
      "Es decir, **no basta con invertir el bloque**: hay que ordenar explícitamente dentro de cada "
      "usuario. Como los bloques son pequeños (mediana de "
      f"{np.median(ne):,.0f} eventos), el costo es despreciable y no hace falta un sort global de "
      f"{res['rows']/1e6:.0f}M filas.\n")
    anom = int((pd.to_datetime(pu.first_ts).dt.year < 2000).sum())
    if anom:
        w(f"**Anomalía detectada:** el timestamp mínimo del archivo es `{res['ts_min']}`, es decir el "
          f"epoch de Unix. Afecta a **{anom} {'usuario' if anom == 1 else 'usuarios'}** de {res['users']:,}. El percentil 1 de la "
          "primera escucha es de 2006, así que es un valor centinela aislado, no un problema "
          "sistemático; aun así hay que filtrarlo antes de construir secuencias. **NEEDS DECISION**: "
          "descartar esos eventos o descartar al usuario completo.\n")

    w("## 3. Largo de secuencia\n")
    q = lambda a: dict(mean=a.mean(), p25=np.percentile(a, 25), median=np.median(a),
                       p75=np.percentile(a, 75), p90=np.percentile(a, 90), max=a.max())
    s = q(ne)
    w("| media | p25 | mediana | p75 | p90 | máx |\n|---|---|---|---|---|---|")
    w("| " + " | ".join(f"{s[k]:,.0f}" for k in ("mean", "p25", "median", "p75", "p90", "max")) + " |\n")
    w("| Umbral | Usuarios con ≥ k eventos | % |\n|---|---|---|")
    for k in (5, 10, 20, 50, 100):
        n = int((ne >= k).sum())
        w(f"| {k} | {n:,} | {n/len(ne):.1%} |")
    w("")
    f = fig_sequence_lengths(ne)
    w(f"![Largo de secuencia]({f.relative_to(ROOT / cfg['paths']['reports'])})\n")

    w("## 4. Split temporal\n")
    span = pd.to_datetime(pu.last_ts) - pd.to_datetime(pu.first_ts)
    days = span.dt.total_seconds() / 86400
    w(f"- Ventana de actividad por usuario: mediana {days.median():,.0f} días, "
      f"p25 {days.quantile(.25):,.0f}, p75 {days.quantile(.75):,.0f}, máx {days.max():,.0f}.")
    w(f"- Usuarios con ventana ≥ 30 días: {(days >= 30).mean():.1%}; ≥ 365 días: {(days >= 365).mean():.1%}.")
    w("- Es viable tanto un corte temporal global (una fecha de corte común) como *leave-last-n* por "
      "usuario, que es el protocolo habitual en la literatura secuencial.\n")

    ok_len = np.median(ne) >= T["min_median_len"]
    ok_users = int((ne >= 10).sum()) >= T["min_users_seq10"]
    ok_order = tie_rate <= T["max_tie_rate"] and res["missing_ts"] == 0
    verdict = "GO" if (ok_len and ok_users and ok_order) else "GO CON LIMITACIONES"
    w("## 5. Veredicto\n")
    w(f"Umbrales propios de este reporte (no del paper): {T}\n")
    w("| Requisito | Estado |\n|---|---|")
    w(f"| Timestamps presentes y completos | {'sí' if res['missing_ts']==0 else 'NO'} ({res['missing_ts']:,} faltantes) |")
    w(f"| Orden sin ambigüedad | empates en {tie_rate:.3%} de los eventos |")
    w(f"| Secuencias suficientemente largas | mediana {np.median(ne):,.0f} eventos |")
    w(f"| Masa de usuarios con ≥10 eventos | {int((ne>=10).sum()):,} ({(ne>=10).mean():.1%}) |")
    w(f"| Split temporal posible | sí |")
    w(f"\n## **SQN FEASIBILITY: {verdict}**\n")
    w(f"Justificación cuantitativa: hay {res['rows']:,} eventos ordenables de {res['users']:,} usuarios, "
      f"con una mediana de {np.median(ne):,.0f} eventos por usuario y {int((ne>=10).sum()):,} usuarios "
      f"({(ne>=10).mean():.1%}) por encima de 10 eventos. Los timestamps están completos "
      f"({res['missing_ts']:,} faltantes) y la tasa de empates exactos dentro de un usuario es "
      f"{tie_rate:.3%}.\n")

    w("### Limitaciones del propio dato\n")
    w("1. **Empates de timestamp**: cuando dos eventos del mismo usuario comparten segundo, el orden "
      "entre ellos es arbitrario. Hay que fijar una regla de desempate determinista y declararla.")
    w("2. **Sin sesiones explícitas**: no hay `session_id`. Si el modelo las necesita, habría que "
      "inferirlas por hueco temporal (p. ej. 30 min de inactividad), que es una decisión del equipo, "
      "no un dato. **NEEDS DECISION.**")
    w(f"3. **Escala**: {res['rows']/1e6:.0f}M eventos no caben en memoria. Entrenar SQN exigirá "
      "submuestrear usuarios o truncar secuencias (lo habitual: las últimas N interacciones por usuario).")
    w("4. Last.fm registra scrobbles, no recomendaciones aceptadas: la 'acción' que observa el agente "
      "es consumo del usuario, no una respuesta a una política de recomendación. Es la misma "
      "limitación de offline RL que asume Xin et al. al entrenar sobre logs.\n")

    w("## 6. Cambio pendiente para el Midterm: pasar a split temporal\n")
    w("Esta es la tarea de infraestructura que hay que resolver **antes** de entrenar SQN. Queda "
      "documentada aquí para no descubrirla a mitad del Midterm.\n")
    w("**Qué pasa hoy.** El split de H1 es aleatorio dentro de cada usuario: un 80% de sus ítems va a "
      "train y un 20% a test, elegidos al azar. Para Random, MostPopular e ItemKNN es correcto, porque "
      "ninguno distingue el antes del después. Para un modelo secuencial es fuga de información: al "
      "predecir una interacción de 2016 el modelo ya habría visto lo que el usuario escuchó en 2020.\n")
    w("```\nSPLIT ALEATORIO (H1)         SPLIT TEMPORAL (Midterm)\n"
      " 15  16  17  18  19  20       15  16  17  18  19  20\n"
      " TR  TE  TR  TE  TR  TR       TR  TR  TR  TR  TR  TE\n```\n")
    w("**Consecuencia sobre las comparaciones.** El split aleatorio es bastante más fácil: los ítems de "
      "test están rodeados de ítems de train de la misma época y del mismo momento de gusto del "
      "usuario. Poner el nDCG de SQN (temporal) al lado del nDCG de ItemKNN de H1 (aleatorio) no "
      "compara modelos, compara protocolos. **Hay que reevaluar los tres baselines bajo el split "
      "temporal** antes de comparar nada con SQN.\n")
    w("Hay un segundo motivo propio de este proyecto: la popularidad también depende del tiempo. Hoy "
      "`P(i)` se calcula sobre train, pero train contiene escuchas posteriores a los ítems de test, de "
      "modo que la medida incorpora información del futuro. Es aceptable y estándar para H1 con "
      "modelos no secuenciales; el split temporal además la vuelve causalmente limpia.\n")
    w("**Qué hay que construir.** La tabla de interacciones actual es `(user_idx, item_idx, "
      "play_count)` y **no tiene tiempo**: proviene del archivo de counts. Los timestamps viven en el "
      f"archivo de {res['rows']/1e6:.0f}M eventos. Falta un barrido en streaming de ese archivo que "
      "derive, por cada par (usuario, track), su primera y última escucha. Es una sola pasada de ~12 "
      "minutos, se guarda una vez en `data/processed/` y a partir de ahí el split temporal (corte "
      "global por fecha, o *leave-last-n* por usuario) es inmediato. `src/data/split.py` ya está "
      "parametrizado por configuración, así que es agregar un modo, no reescribir la capa de datos.\n")
    w("**Decisión tomada para H1:** se mantiene el split aleatorio 80/20, que es lo que pide la "
      "entrega. El barrido de timestamps y el split temporal quedan como **primera tarea del "
      "Midterm**.\n")

    path = ROOT / cfg["paths"]["reports"] / "rl_feasibility.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    return path
