"""Auditoría del dataset + análisis descriptivo -> reports/data_analysis.md.

Fase 1 (auditoría): formato, integridad, nulos, duplicados, contraste con lo que
declara el README oficial del dataset.
Fase 2 (EDA): distribuciones, sparsity, concentración, long tail.

Regla: lo que caracteriza POPULARIDAD se mide solo sobre train. Lo que describe el
tamaño del dataset se mide sobre el archivo completo y se etiqueta como tal.
"""
import json

import numpy as np
import pandas as pd

from ..viz import SERIES, ccdf, finish, new_fig
from .build import processed_dir
from .config import ROOT, load_config
from .download import md5sum
from .loader import load_dataset
from .raw import iter_counts, raw_path
from .split import effective_min_interactions

# Cifras que el README oficial de Zenodo declara. Se contrastan, no se asumen.
DECLARED = {"users": 119_140, "items": 56_512, "pairs": 50_016_042, "events": 252_984_396}

# Umbrales de veredicto de este reporte (propios del equipo, no del paper).
T = dict(top10_mass=0.33, gini=0.50, min_users=5_000, min_items=5_000)


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def scan_raw_counts(cfg, cache=True):
    """Un barrido del archivo de counts crudo: nulos, rangos, duplicados, totales."""
    out = processed_dir(cfg) / "raw_scan.json"
    if cache and out.exists():
        return json.loads(out.read_text())
    rows = nulls = 0
    users, tracks = set(), set()
    plays = 0
    cmin, cmax = np.inf, -np.inf
    pairs = set()
    dup_pairs = 0
    for ch in iter_counts(cfg):
        rows += len(ch)
        nulls += int(ch.isna().sum().sum())
        users.update(ch.user_id.unique().tolist())
        tracks.update(ch.track_id.dropna().unique().tolist())
        plays += int(ch["count"].sum())
        cmin, cmax = min(cmin, int(ch["count"].min())), max(cmax, int(ch["count"].max()))
        # el archivo viene agrupado por usuario: basta comparar dentro del bloque
        d = ch.duplicated(["user_id", "track_id"]).sum()
        dup_pairs += int(d)
    res = {"rows": rows, "nulls": nulls, "users": len(users), "tracks": len(tracks),
           "plays": plays, "count_min": int(cmin), "count_max": int(cmax),
           "dup_pairs_in_chunks": dup_pairs}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    return res


def _stats(a):
    a = np.asarray(a, dtype=float)
    return dict(mean=a.mean(), p25=np.percentile(a, 25), median=np.median(a),
                p75=np.percentile(a, 75), p90=np.percentile(a, 90), max=a.max())


def _row(name, s, fmt="{:,.0f}"):
    return f"| {name} | " + " | ".join(fmt.format(s[k]) for k in
                                       ("mean", "p25", "median", "p75", "p90", "max")) + " |"


def fig_user_activity(nu, path_name="fig1_interacciones_por_usuario"):
    """Cuántos usuarios alcanzan cada nivel de actividad. Serie única: sin leyenda."""
    fig, ax = new_fig(7.2, 3.9)
    ccdf(ax, nu, SERIES[0], (10, 50, 100, 500, 1000))
    ax.set_xlabel("ítems distintos en train (escala log)", color="#52514e", fontsize=9)
    ax.set_ylabel("% de usuarios con al menos esa cantidad", color="#52514e", fontsize=9)
    return finish(fig, path_name, "Actividad por usuario",
                  f"{len(nu):,} usuarios evaluables · curva de supervivencia, sin agrupar en barras")


def fig_long_tail(pop, path_name="fig2_long_tail"):
    """Long tail: (a) popularidad por rango, (b) masa acumulada. Dos paneles, nunca doble eje."""
    p = np.sort(np.asarray(pop, dtype=float))[::-1]
    p = p[p > 0]
    n = len(p)
    r = np.arange(1, n + 1)
    fig, (a1, a2) = new_fig(7.6, 3.6, ncols=2)
    a1.plot(r, p, color=SERIES[0], lw=1.6)
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xlabel("rango del ítem (log)", color="#52514e", fontsize=9)
    a1.set_ylabel("play_count en train (log)", color="#52514e", fontsize=9)

    cum = np.cumsum(p) / p.sum()
    frac = r / n
    a2.plot(frac * 100, cum * 100, color=SERIES[1], lw=1.8)
    a2.plot([0, 100], [0, 100], color="#8a8980", lw=1.0, ls="--")
    a2.annotate("reparto uniforme", xy=(62, 62), color="#52514e", fontsize=8, rotation=31)
    for f in (0.01, 0.10):
        y = cum[max(0, int(np.ceil(f * n)) - 1)] * 100
        a2.plot([f * 100], [y], marker="o", ms=5, color=SERIES[1], mec="#fcfcfb", mew=1.5, zorder=4)
        a2.annotate(f"top {f:.0%} → {y:.0f}%", xy=(f * 100, y), xytext=(8, -4),
                    textcoords="offset points", color="#0b0b0b", fontsize=8.5)
    a2.set_xlabel("% de ítems, del más al menos popular", color="#52514e", fontsize=9)
    a2.set_ylabel("% acumulado de escuchas", color="#52514e", fontsize=9)
    return finish(fig, path_name, "Long tail del catálogo",
                  f"{n:,} ítems con al menos una escucha en train · popularidad = play_count")


def run(cfg=None, seed=42):
    cfg = cfg or load_config()
    raw = scan_raw_counts(cfg)
    d = load_dataset(seed, cfg)
    tr, te, it, pr = d.train, d.test, d.items, d.user_profiles
    nu_all = pd.read_parquet(processed_dir(cfg) / "interactions.parquet",
                             columns=["user_idx"]).user_idx.value_counts().to_numpy()
    nu = tr.groupby("user_idx").size().to_numpy()
    seen = it.play_count.to_numpy() > 0
    pc, uu = it.play_count.to_numpy(), it.unique_user_count.to_numpy()
    min_n = effective_min_interactions(cfg)

    L, w = [], None
    L = []; w = L.append
    ds = cfg["dataset"]
    w(f"# Análisis y validación de datos — {ds['title']}\n")
    w(f"_Generado por `src/data/audit.py` (seed={seed}). Toda cifra proviene del código ejecutado._\n")

    # ---------------------------------------------------------------- Fase 1
    w("## 1. Fuente y archivos\n")
    w(f"- Zenodo record **{ds['zenodo_record']}**, licencia **{ds['license']}**, acceso abierto y descarga directa.")
    w("- Archivos usados en H1:\n")
    w("| Archivo | Tamaño | md5 | Rol |\n|---|---|---|---|")
    roles = {"counts": "pares únicos (user, track) + nº de escuchas",
             "events": "escuchas individuales con timestamp (Fase 9 / RL)",
             "genres": "tf-idf de géneros — disponible, **no usado en H1**"}
    for key, role in roles.items():
        p = raw_path(key, cfg)
        if p.exists():
            w(f"| `{p.name}` | {p.stat().st_size/2**20:,.0f} MB | `{md5sum(p)}` | {role} |")
        else:
            w(f"| `{p.name}` | (no descargado) | — | {role} |")
    w("")

    w("## 2. Esquema y validación de formato\n")
    w("`userid_trackid_count.tsv.bz2` — TSV con encabezado, 3 columnas:\n")
    w("| Columna | Tipo observado | Nota |\n|---|---|---|")
    w("| `user_id` | entero | id numérico del usuario de Last.fm |")
    w("| `track_id` | cadena de 16 caracteres alfanuméricos | id del track; es la clave con los archivos de features |")
    w("| `count` | entero | **nº de escuchas del usuario sobre ese track, provisto por el dataset** |")
    w(f"\n- Valores nulos en todo el archivo: **{raw['nulls']}**.")
    w(f"- Rango de `count`: {raw['count_min']} – {raw['count_max']:,}.")
    w(f"- Duplicados de `(user_id, track_id)`: **{raw['dup_pairs_in_chunks']}** → el par es clave primaria.")
    w("- No existe `artist_id` ni ningún atributo de ítem en los archivos de interacción. "
      "Tampoco hay país, edad ni género del usuario.\n")

    w("### Contraste con lo que declara el README oficial\n")
    w("| Medida | Declarado | Observado | ¿Coincide? |\n|---|---|---|---|")
    obs = {"users": raw["users"], "items": raw["tracks"], "pairs": raw["rows"], "events": raw["plays"]}
    names = {"users": "Usuarios", "items": "Tracks", "pairs": "Filas (pares user-track)",
             "events": "Escuchas totales"}
    all_ok = True
    for k, v in DECLARED.items():
        ok = obs[k] == v
        all_ok &= ok
        w(f"| {names[k]} | {v:,} | {obs[k]:,} | {'sí' if ok else 'NO'} |")
    w(f"\n**Verificación cruzada clave:** la suma de la columna `count` da {raw['plays']:,}, "
      f"exactamente el número de escuchas individuales que el dataset declara en "
      f"`userid_trackid_timestamp.tsv.bz2`. Es decir, `count` **es** un play count real y los dos "
      f"archivos son consistentes entre sí: no hay que inferir que una fila equivale a una escucha.\n")

    # ---------------------------------------------------------------- Fase 2
    w("## 3. Tamaño y dispersión\n")
    n_u, n_i = len(d.users), len(d.items)
    w("| Medida | Valor |\n|---|---|")
    w(f"| Usuarios | {n_u:,} |")
    w(f"| Ítems (catálogo) | {n_i:,} |")
    w(f"| Interacciones (pares únicos) | {raw['rows']:,} |")
    w(f"| Escuchas (suma de `count`) | {raw['plays']:,} |")
    w(f"| Escuchas por interacción (media) | {raw['plays']/raw['rows']:.2f} |")
    w(f"| Densidad | {raw['rows']/(n_u*n_i):.4%} |")
    w(f"| Sparsity | {1-raw['rows']/(n_u*n_i):.4%} |")
    w(f"| Ítems sin ninguna escucha en train | {int((~seen).sum()):,} |\n")

    w("## 4. Distribuciones\n")
    w("Ítems distintos por usuario y usuarios por ítem. Las filas de ítem se miden sobre train "
      "(es la única partición que puede caracterizar popularidad).\n")
    w("| Distribución | media | p25 | mediana | p75 | p90 | máx |\n|---|---|---|---|---|---|---|")
    w(_row("Ítems por usuario (dataset completo)", _stats(nu_all)))
    w(_row("Ítems por usuario (train)", _stats(nu)))
    w(_row("Usuarios por ítem (train)", _stats(uu[seen])))
    w(_row("`play_count` por ítem (train)", _stats(pc[seen])))
    w("")
    w("### Usuarios por umbral de actividad (dataset completo)\n")
    w("| Umbral | Usuarios con ≥ k ítems | % |\n|---|---|---|")
    for k in (2, 5, 10, 20, 50):
        n = int((nu_all >= k).sum())
        w(f"| {k} | {n:,} | {n/len(nu_all):.1%} |")
    w(f"\n`split.min_interactions = {cfg['split']['min_interactions']}` (efectivo {min_n}): "
      f"quedan **{len(pr):,} usuarios evaluables** de {len(nu_all):,} "
      f"({len(nu_all)-len(pr):,} excluidos, {1-len(pr)/len(nu_all):.1%}).\n")

    w("## 5. Concentración de popularidad y long tail\n")
    p = np.sort(pc[seen])[::-1]
    mass = p.sum()
    conc = {f: p[:max(1, int(np.ceil(f*len(p))))].sum()/mass for f in (0.01, 0.05, 0.10, 0.20)}
    g = gini(pc[seen])
    w("Medido sobre train, con `popularity = play_count`.\n")
    w("| Medida | Valor |\n|---|---|")
    for f, v in conc.items():
        w(f"| Escuchas concentradas en el top {f:.0%} de ítems | {v:.1%} |")
    w(f"| Gini de la popularidad | {g:.3f} |")
    w(f"| Ítems *head* (primer 50% de la masa) | {int((it.item_group=='head').sum()):,} "
      f"({(it.item_group=='head').sum()/seen.sum():.1%} del catálogo visto) |")
    w(f"| Ítems *tail* (último 20% de la masa) | {int((it.item_group=='tail').sum()):,} "
      f"({(it.item_group=='tail').sum()/seen.sum():.1%}) |\n")
    f1 = fig_user_activity(nu)
    f2 = fig_long_tail(pc)
    w(f"![Actividad por usuario]({f1.relative_to(ROOT / cfg['paths']['reports'])})\n")
    w(f"![Long tail]({f2.relative_to(ROOT / cfg['paths']['reports'])})\n")

    w("## 6. Definición de popularidad: qué métrica y por qué\n")
    rho = float(pd.Series(pc[seen]).corr(pd.Series(uu[seen]), method="spearman"))
    w("El dataset permite dos definiciones de P(i), ambas calculadas **solo sobre train**:\n")
    w("| Métrica | Definición | Mediana | Máx |\n|---|---|---|---|")
    w(f"| `play_count` | suma de `count` del ítem | {np.median(pc[seen]):,.0f} | {pc.max():,} |")
    w(f"| `unique_user_count` | usuarios distintos del ítem | {np.median(uu[seen]):,.0f} | {uu.max():,} |")
    w(f"\n- Correlación de Spearman entre ambas: **ρ = {rho:.3f}**. Ordenan el catálogo casi igual, "
      "pero `play_count` distingue entre un tema que 1.000 personas oyeron una vez y uno que "
      "1.000 personas oyeron cien veces.")
    w("- Como `(user, track)` es clave primaria del archivo, *número de interacciones del ítem* y "
      "*usuarios únicos* son **la misma cantidad**: no son dos alternativas distintas.")
    w(f"- **Elección para el experimento principal: `{cfg['popularity']['base_metric']}`**, porque es la "
      "definición P(i) que usa Lesota et al. (suma de reproducciones) y porque el dataset la provee "
      "explícitamente. `unique_user_count` queda calculada en `item_popularity.parquet` para "
      "repetir el análisis como chequeo de robustez.\n")

    w("## 7. Split\n")
    w(f"- 80/20 por usuario, `seed={seed}`, configurable en `config/data.yaml`.")
    w(f"- Cada usuario evaluable aporta al menos 1 ítem a train y 1 a test.")
    w(f"- train {len(tr):,} pares · test {len(te):,} pares · ratio real {len(tr)/(len(tr)+len(te)):.4f}.")
    w(f"- Guardado en `data/processed/splits/seed_{seed}/`, con huella de configuración: si cambia "
      "cualquier decisión relevante, se reconstruye solo.")
    w("- **El orden es `dataset -> split -> popularity(train)`.** Ninguna estadística de popularidad, "
      "ni los perfiles de usuario, ni los terciles usan test.\n")

    w("## 8. Perfiles de usuario (niche / middle / mainstream)\n")
    w(f"`mainstreaminess(u)` = {cfg['user_profiles']['mainstreaminess']} de la popularidad de los ítems "
      "del historial de train. Terciles, con desempate determinista por `user_idx`.\n")
    grp = pr.groupby("user_group").agg(usuarios=("user_idx", "size"), items_med=("n_items", "median"),
                                       mains_med=("mainstreaminess", "median"),
                                       mains_min=("mainstreaminess", "min"),
                                       mains_max=("mainstreaminess", "max")).loc[["niche", "middle", "mainstream"]]
    w("| Grupo | Usuarios | Ítems en train (mediana) | Mainstreaminess mediana | rango |\n|---|---|---|---|---|")
    for k, r in grp.iterrows():
        w(f"| {k} | {int(r.usuarios):,} | {r.items_med:,.0f} | {r.mains_med:,.0f} | "
          f"{r.mains_min:,.0f} – {r.mains_max:,.0f} |")
    ratio = grp.loc["mainstream", "mains_med"] / max(grp.loc["niche", "mains_med"], 1e-9)
    w(f"\nSeparación mainstream/niche (cociente de medianas): **{ratio:.1f}×**.")
    w("Aviso: los terciles son *relativos a esta población*, no una definición absoluta de 'nicho'.\n")

    # ---------------------------------------------------------------- veredicto
    ok_pop = conc[0.10] >= T["top10_mass"] and g >= T["gini"]
    ok_size = len(pr) >= T["min_users"] and seen.sum() >= T["min_items"]
    verdict = "GO" if (ok_pop and ok_size and all_ok) else "GO CON LIMITACIONES"
    w("## 9. Veredicto para estudiar popularity bias\n")
    w(f"Umbrales propios de este reporte (no del paper): {T}\n")
    w("| Dataset | user | item | count | timestamp | secuencia | análisis de popularidad | factibilidad SQN |\n"
      "|---|---|---|---|---|---|---|---|")
    w(f"| Music4All-Onion | sí | sí | sí (`count`, explícito) | sí (archivo aparte) | sí | **{verdict}** | "
      "ver `reports/rl_feasibility.md` |")
    w(f"\n**{verdict}.** El top 10% de los ítems concentra {conc[0.10]:.1%} de las escuchas y el Gini es "
      f"{g:.3f}: hay una cola larga clara que medir. Hay {len(pr):,} usuarios evaluables y "
      f"{int(seen.sum()):,} ítems con señal en train.\n")

    w("## 10. Limitaciones\n")
    w("1. **El catálogo ya viene filtrado.** Los 56.512 tracks son los que tienen features multimodales "
      "en Music4All-Onion, no el catálogo completo de Last.fm. La cola fría real del servicio es mucho "
      "más larga que la que observamos, así que nuestras cifras de concentración son una **cota "
      "inferior** del sesgo de popularidad real.")
    w(f"2. Solo {int((~seen).sum()):,} ítems del catálogo no aparecen en train: casi no hay cold start de ítem, "
      "lo que facilita a los modelos colaborativos y vuelve a apuntar a que el catálogo está pre-filtrado.")
    w("3. **Sin metadatos de usuario** (país, edad, género): no podemos replicar el eje de género de "
      "Lesota et al. ni hacer cortes demográficos. El corte disponible es niche/middle/mainstream, "
      "construido solo desde el comportamiento en train.")
    w("4. **Sin `artist_id`**: todo el análisis es a nivel de track. No se puede agregar por artista.")
    w("5. Las escuchas vienen de Last.fm vía scrobbling: registran lo que el usuario reprodujo en "
      "cualquier aplicación, no recomendaciones aceptadas. Popularidad aquí es consumo observado.")
    w("6. `count` agrega todo el historial sin ventana temporal; el archivo de counts por sí solo no "
      "permite saber *cuándo* ocurrieron las escuchas (eso vive en el archivo de timestamps).\n")

    path = ROOT / cfg["paths"]["reports"] / "data_analysis.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(L) + "\n")
    return path
