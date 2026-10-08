"""Paso 1: validar antes de construir. Escribe reports/data_quality.md."""
import pandas as pd

from .config import ROOT, load_config
from .countries import UNMAPPED, normalize_country
from .raw import SOURCES, read_interactions, read_metadata, read_user_country


def _table2(d, ucu, meta_iso, key, cfg):
    """Devuelve {(pais, 'label'|'local'): [act, ori, mb]} en % usando streams (filas)."""
    dd = d.assign(uc=d.user_id.map(ucu))
    out = {}
    for c in cfg["countries"]["user_countries"]:
        x = dd[dd.uc == c]
        lab_p, loc_p = [], []
        for s in ("active", "origin", "musicbrainz"):
            lab = x[key].map(meta_iso[s]).fillna(cfg["countries"]["unknown_label"])
            ok = lab.ne(cfg["countries"]["unknown_label"]) & lab.ne(UNMAPPED)
            lab_p.append(100 * ok.mean())
            loc_p.append(100 * (lab[ok] == c).mean() if ok.any() else float("nan"))
        out[(c, "label")], out[(c, "local")] = lab_p, loc_p
    return out


def _fmt_t2(res, paper, tol):
    rows, all_ok = [], True
    for c in ("FR", "DE", "BR"):
        for kind in ("label", "local"):
            got, ref = res[(c, kind)], paper[kind][c]
            cells = []
            for g, r in zip(got, ref):
                ok = g == g and abs(g - r) <= tol
                all_ok &= ok
                cells.append(f"{g:.1f} ({r}) {'✓' if ok else '✗'}" if g == g else f"n/a ({r}) ✗")
            rows.append(f"| {c} | {'streams con etiqueta' if kind == 'label' else 'local entre etiquetados'} | " + " | ".join(cells) + " |")
    return rows, all_ok


def run_validation(cfg=None):
    cfg = cfg or load_config()
    L = []
    w = L.append
    d = read_interactions(cfg)
    uc = read_user_country(cfg)
    raw_cols = list(pd.read_csv(ROOT / cfg["paths"]["raw"] / cfg["raw_files"]["interactions"], nrows=0).columns)
    nums = {c: bool(d[c].str.fullmatch(r"\d+").all()) for c in d}
    w("# Calidad de datos — Deezer (Zenodo 13309698)\n")
    w("_Generado por `src/data/validate.py`; todas las cifras se miden, nada se asume._\n")
    w("## a) Formato de DEEZER_GLOBAL.inter\n")
    w(f"- Encabezado crudo: `{raw_cols}` (estilo RecBole: sufijo `:token`; se renombra a `user_id,item_id,artist_id`).")
    w("- Separador: coma. Sin timestamp ni conteos (**no hay orden temporal**: el split solo puede ser aleatorio por usuario).")
    w(f"- Tipos: todas las columnas son enteros no negativos en texto ({nums}); se leen como `str` y se conservan los IDs originales.")
    w(f"- Valores vacíos: {int((d == '').sum().sum())}.\n")

    n_users, n_items, n_art = d.user_id.nunique(), d.item_id.nunique(), d.artist_id.nunique()
    exact = int(d.duplicated().sum())
    ui = int(d.duplicated(["user_id", "item_id"]).sum())
    uia = d.drop_duplicates()
    ui_after_exact = int(uia.duplicated(["user_id", "item_id"]).sum())
    multi_art = d.groupby("item_id").artist_id.nunique()
    multi_item = d.groupby("artist_id").item_id.nunique()
    w("## b) Tamaño e integridad\n")
    w("| Medida | Observado | Esperado |\n|---|---|---|")
    w(f"| Filas (streams) | {len(d):,} | ~4 M |")
    w(f"| Usuarios únicos en .inter | {n_users:,} | 30.000 |")
    w(f"| Filas en user_country.csv | {len(uc):,} | 30.000 |")
    w(f"| Ítems únicos | {n_items:,} | ~565.000 |")
    w(f"| Artistas únicos | {n_art:,} | — |")
    w(f"| Duplicados exactos (user,item,artist) | {exact:,} ({exact/len(d):.1%}) | — |")
    w(f"| Duplicados (user_id,item_id) | {ui:,} ({ui/len(d):.1%}) | — |")
    w(f"| Pares (user,item) repetidos con artist_id distinto | {ui_after_exact:,} | — |")
    w(f"| Ítems con >1 artist_id | {int((multi_art > 1).sum()):,} ({(multi_art > 1).mean():.1%}) | — |")
    w(f"| Artistas con >1 item_id | {int((multi_item > 1).sum()):,} | — |\n")
    w("Interpretación: las filas repetidas son re-escuchas (streams), no errores; el 4 M son *streams*, los pares únicos son "
      f"{len(d) - ui:,}. La Tabla 2 del paper se reproduce contando streams (filas), por eso `interactions` conserva `n_streams`.")
    w("El mapeo ítem→artista **no es funcional** (ítems con hasta "
      f"{int(multi_art.max())} artistas): `artist_id` no se usa como clave de nada en esta capa. **needs decision** si algún integrante necesita artistas.\n")

    # usuarios y países
    conf = uc[uc.user_id.duplicated(keep=False)]
    conf_ids = set(conf.user_id)
    w("### Usuarios\n")
    w(f"- user_country.csv: {len(uc):,} filas, {uc.user_id.nunique():,} user_id únicos; reparto por fila: {uc.country.value_counts().to_dict()}.")
    w(f"- **{len(conf_ids)} user_id aparecen con más de un país** (colisión de ids entre los tres sub-datasets): {sorted(conf_ids, key=int)}.")
    w(f"  Suman {int(d.user_id.isin(conf_ids).sum()):,} streams. No es posible saber a qué país pertenece cada stream. "
      f"Config actual `users.country_conflict={cfg['users']['country_conflict']}` (**needs decision**).")
    w(f"- user_id en .inter ausentes de user_country: {len(set(d.user_id) - set(uc.user_id))}; "
      f"en user_country sin interacciones: {len(set(uc.user_id) - set(d.user_id))}.")
    w(f"- Por tanto 30.000 usuarios *no* se cumple como usuarios únicos: hay {n_users:,}; tras excluir conflictos: {n_users - len(conf_ids):,}.\n")

    # c) join
    items, arts = set(d.item_id), set(d.artist_id)
    w("## c) Clave de join de los metadatos\n")
    w("| Fuente | filas | ids únicos | ids ≤ max(artist_id) | cobertura de ítems (clave item_id) | cobertura de artistas (clave artist_id) | streams cubiertos item_id | streams cubiertos artist_id |\n|---|---|---|---|---|---|---|---|")
    max_art = max(map(int, arts))
    meta, meta_iso, unmapped = {}, {}, {}
    for s in SOURCES:
        m = read_metadata(s, cfg)
        meta[s] = m
        ids = set(m.item_id)
        small = sum(int(i) <= max_art for i in ids) / len(ids)
        w(f"| {s} | {len(m):,} | {len(ids):,} | {small:.1%} | {len(items & ids)/len(items):.1%} | {len(arts & ids)/len(arts):.1%} | "
          f"{d.item_id.isin(ids).mean():.1%} | {d.artist_id.isin(ids).mean():.1%} |")
    ids0 = set(meta["origin"].item_id)
    w(f"\n- Las tres fuentes comparten exactamente el mismo conjunto de ids: {all(set(meta[s].item_id) == ids0 for s in SOURCES)}; "
      f"todos son item_id existentes en .inter: {ids0 <= items}; el id máximo es {max(map(int, ids0)):,} (los artist_id llegan solo a {max_art:,}).")
    w("- La cobertura por `artist_id` es un artefacto numérico (los artist_id caen dentro del rango de los item_id) y la Tabla 2 (abajo) la desmiente.\n")

    # d) países
    w("## d) Normalización de países\n")
    for s in SOURCES:
        meta_iso[s], unmapped[s] = normalize_country(meta[s].country, cfg["countries"])
        meta_iso[s].index = meta[s].item_id
    uc_iso, uc_bad = normalize_country(uc.country, cfg["countries"])
    w(f"user_country: valores {uc.country.value_counts().to_dict()}; no mapeados: {len(uc_bad)}.\n")
    w("| Fuente | valores distintos | 0/vacío → UNKNOWN | mapeados | sin mapear (valores / filas) |\n|---|---|---|---|---|")
    for s in SOURCES:
        v = meta_iso[s]
        w(f"| {s} | {meta[s].country.nunique()} | {(v == cfg['countries']['unknown_label']).mean():.1%} | "
          f"{(~v.isin([UNMAPPED, cfg['countries']['unknown_label']])).mean():.1%} | {len(unmapped[s])} / {int(unmapped[s].n.sum())} |")
    w("\nRegla: `0` y vacío → `UNKNOWN` (nunca cuenta como extranjero). Valores sin regla → `UNMAPPED` (se tratan como "
      "sin etiqueta válida para 'local', no se infieren). **Valores no mapeados (needs decision, sobre todo entidades históricas):**\n")
    for s in SOURCES:
        if len(unmapped[s]):
            w(f"- **{s}**: " + "; ".join(f"`{r}` ({n})" for r, n in zip(unmapped[s].raw_value, unmapped[s].n)))
    w("")

    # e) Tabla 2
    ucu = uc.drop_duplicates("user_id", keep=False).set_index("user_id").country
    d_ok = d[~d.user_id.isin(conf_ids)]
    tol = cfg["validation"]["table2_tolerance_pts"]
    paper = cfg["validation"]["table2_paper"]
    w("## e) Reproducción de la Tabla 2 del paper\n")
    w(f"Streams = filas de .inter (sin los {len(conf_ids)} usuarios en conflicto). Celdas: `observado (paper) ✓/✗`, tolerancia ±{tol} pts. Columnas: Activity / Origin / MusicBrainz.\n")
    verdicts = {}
    for key in ("item_id", "artist_id"):
        res = _table2(d_ok, ucu, meta_iso, key, cfg)
        rows, ok = _fmt_t2(res, paper, tol)
        verdicts[key] = ok
        w(f"### Join con `{key}`: {'REPRODUCE' if ok else 'NO reproduce'}\n")
        w("| País | Medida | Activity | Origin | MusicBrainz |\n|---|---|---|---|---|")
        L.extend(rows)
        w("")
    if verdicts["item_id"] and not verdicts["artist_id"]:
        w("**Conclusión (1c): la clave correcta es `item_id`** (evidencia: ids de metadatos fuera del rango de artistas, y solo `item_id` reproduce la Tabla 2). "
          "Fijado en `config/data.yaml: metadata_join_key`.")
    elif verdicts["artist_id"] and not verdicts["item_id"]:
        w("**Conclusión (1c): la clave correcta sería `artist_id`.**")
    else:
        w("**Por decidir:** la evidencia no distingue una clave.")
    w("")
    # f) umbral min_interactions
    pairs = d_ok.drop_duplicates(["user_id", "item_id"])
    n_per_user = pairs.groupby("user_id").size()
    w("## f) Usuarios por umbral de interacciones (pares únicos user-item, usuarios sin conflicto)\n")
    w(f"Usuarios válidos: {len(n_per_user):,}. Ítems por usuario: mediana {n_per_user.median():.0f}, media {n_per_user.mean():.1f}, "
      f"mín {n_per_user.min()}, máx {n_per_user.max()}.\n")
    w("| min_interactions | usuarios con ≥ k | % |\n|---|---|---|")
    for k in (2, 5, 10, 20):
        n = int((n_per_user >= k).sum())
        w(f"| {k} | {n:,} | {n / len(n_per_user):.1%} |")
    w(f"\nConfig actual `split.min_interactions={cfg['split']['min_interactions']}` (null → se usa el mínimo viable 2, necesario para tener ≥1 en train y ≥1 en test). **needs decision**.\n")
    path = ROOT / cfg["paths"]["reports"] / "data_quality.md"
    path.parent.mkdir(exist_ok=True)
    return L, verdicts, path


def write_report(cfg=None, extra=None):
    L, verdicts, path = run_validation(cfg)
    if extra:
        L.extend(extra)
    path.write_text("\n".join(L) + "\n")
    return verdicts
