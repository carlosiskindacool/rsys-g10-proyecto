"""reports/go_no_go.md: diagnóstico de viabilidad con cifras. Comportamiento solo desde TRAIN (test solo para tamaños)."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import ROOT, load_config
from .loader import load_dataset
from .raw import SOURCES

# Umbrales propios de este reporte (no vienen del paper): ajustar aquí si el equipo opina distinto.
T = dict(top10_mass=0.50, gini=0.60, min_group_users=1000, sep_ratio=2.0, local_label_cov=0.50, min_local_users=0.50)


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def run(cfg=None, seed=42):
    cfg = cfg or load_config()
    d = load_dataset(seed, cfg)
    it, tr, prof = d.items, d.train, d.user_profiles
    seen = it[it.popularity > 0].sort_values("pop_rank")
    pop = seen.popularity.values
    mass = pop.sum()
    n_seen = len(seen)
    L = []
    w = L.append
    w("# Go / No-Go — Deezer para popularity bias en música\n")
    w(f"_Generado por `src/data/go_no_go.py` (seed={seed}). Comportamiento calculado solo con train; "
      f"popularidad base: `{cfg['popularity']['base_metric']}`. Umbrales de veredicto propios (en el código), no del paper: {T}_\n")

    # --- popularity bias
    top = lambda f: pop[: max(1, int(np.ceil(f * n_seen)))].sum() / mass
    g = gini(pop)
    cat = len(it)
    pb = [("Ítems en catálogo / vistos en train", f"{cat:,} / {n_seen:,} ({n_seen/cat:.1%}); unseen {cat-n_seen:,}"),
          ("Masa de train en el top 1% / 10% / 20% de ítems vistos", f"{top(.01):.1%} / {top(.10):.1%} / {top(.20):.1%}"),
          ("Gini de la popularidad (ítems vistos)", f"{g:.3f}"),
          ("Ítems head (50% de la masa)", f"{(it.item_group=='head').sum():,} ({(it.item_group=='head').sum()/n_seen:.1%} de los vistos)"),
          ("Ítems tail (último 20% de masa)", f"{(it.item_group=='tail').sum():,} ({(it.item_group=='tail').sum()/n_seen:.1%} de los vistos)"),
          ("Ítems vistos con ≤2 usuarios en train", f"{(seen.unique_user_count<=2).mean():.1%}"),
          ("interaction_count vs unique_user_count", f"coinciden en {(it.interaction_count==it.unique_user_count).mean():.1%} de los ítems (difieren por re-escuchas)")]
    ok_pb = top(.10) >= T["top10_mass"] and g >= T["gini"]
    v_pb = "GO" if ok_pb else "GO CON LIMITACIONES"
    w(f"## 1. Sesgo de popularidad — **{v_pb}**\n")
    w("| Medida | Valor |\n|---|---|")
    for a, b in pb:
        w(f"| {a} | {b} |")
    w(f"\nCriterio: top-10% ≥ {T['top10_mass']:.0%} de la masa y Gini ≥ {T['gini']}. "
      + ("La concentración es fuerte: hay sesgo que medir y mitigar. " if ok_pb else "")
      + f"Limitación: {1-n_seen/cat:.0%} del catálogo no tiene interacciones en train (cola fría, no evaluable en CF).\n")

    # --- niche vs mainstream
    ev = tr.merge(it[["item_idx", "item_group"]], on="item_idx").merge(prof[["user_idx", "user_group"]], on="user_idx")
    head_share = ev.assign(h=ev.item_group == "head").groupby("user_group").h.mean()
    te_n = d.test.merge(prof[["user_idx", "user_group"]], on="user_idx").groupby("user_group").size()
    grp = prof.groupby("user_group").agg(usuarios=("user_idx", "size"), n_items_med=("n_items", "median"),
                                          mainstr_med=("mainstreaminess", "median"))
    grp["share_head_train"] = head_share
    grp["interacciones_test"] = te_n
    grp = grp.loc[["niche", "middle", "mainstream"]]
    ratio = grp.loc["mainstream", "mainstr_med"] / max(grp.loc["niche", "mainstr_med"], 1e-9)
    ctry = pd.crosstab(prof.user_group, prof.country, normalize="index").loc[["niche", "middle", "mainstream"]]
    ok_nm = grp.usuarios.min() >= T["min_group_users"] and ratio >= T["sep_ratio"]
    w(f"## 2. Nicho vs. mainstream — **{'GO' if ok_nm else 'GO CON LIMITACIONES'}**\n")
    w(f"Usuarios evaluables: {len(prof):,} (min_interactions efectivo = {d.cfg['split']['min_interactions'] or 2}). "
      f"Mainstreaminess = {cfg['user_profiles']['mainstreaminess']} de la popularidad del historial en train; terciles con desempate por user_idx.\n")
    w("| Grupo | Usuarios | Ítems train (mediana) | Mainstreaminess (mediana) | % de su historial en head | Interacciones test |\n|---|---|---|---|---|---|")
    for k, r in grp.iterrows():
        w(f"| {k} | {int(r.usuarios):,} | {r.n_items_med:.0f} | {r.mainstr_med:.1f} | {r.share_head_train:.1%} | {int(r.interacciones_test):,} |")
    w(f"\nSeparación mainstream/niche (cociente de medianas): **{ratio:.1f}×** (umbral {T['sep_ratio']}×).")
    w("Composición por país de cada grupo: " + "; ".join(f"{k}: " + ", ".join(f"{c} {v:.0%}" for c, v in r.items()) for k, r in ctry.iterrows()) + ".")
    w("Aviso: si la composición por país es muy desigual, 'nicho/mainstream' queda confundido con país (el catálogo popular difiere por país). "
      "Además, los grupos por tercil son relativos, no una definición absoluta de 'nicho'.\n")

    # --- música local
    w("## 3. Música local — por fuente\n")
    w("Local = país del ítem == país del usuario, entre pares de train con etiqueta válida (UNKNOWN y UNMAPPED excluidos; UNKNOWN nunca es extranjero). "
      "Pares únicos (no streams): las cifras difieren ±3 pts de la Tabla 2, que cuenta streams.\n")
    w("| Fuente | País usuario | Cobertura etiquetada | Local entre etiquetados | Usuarios con ≥1 ítem local | Mediana local por usuario | ρ Spearman(local, mainstreaminess) |\n|---|---|---|---|---|---|---|")
    verd_loc = {}
    base = tr.merge(prof[["user_idx", "country", "mainstreaminess"]], on="user_idx")
    for s in SOURCES:
        lab = d.get_artist_country(s)
        x = base.assign(ic=base.item_idx.map(lab))
        x["lbl"] = ~x.ic.isin(["UNKNOWN", "UNMAPPED"])
        x["loc"] = x.lbl & (x.ic == x.country)
        worst_cov = 1
        for c in cfg["countries"]["user_countries"]:
            xc = x[x.country == c]
            cov, loc = xc.lbl.mean(), xc.loc[xc.lbl, "loc"].mean()
            pu = xc.groupby("user_idx").agg(l=("lbl", "sum"), k=("loc", "sum"), m=("mainstreaminess", "first"))
            pu = pu[pu.l > 0]
            share = pu.k / pu.l
            rho = spearmanr(share, pu.m).statistic
            w(f"| {s} | {c} | {cov:.1%} | {loc:.1%} | {(pu.k>0).mean():.1%} | {share.median():.1%} | {rho:+.2f} |")
            worst_cov = min(worst_cov, cov)
        verd_loc[s] = ("GO" if worst_cov >= T["local_label_cov"] else "GO CON LIMITACIONES", worst_cov)
    w("")
    for s, (v, c) in verd_loc.items():
        w(f"- **{s}: {v}** (peor cobertura entre países: {c:.1%}; umbral {T['local_label_cov']:.0%}).")
    w("\nLimitaciones comunes: BR tiene cobertura baja en las tres fuentes (~36-42% de streams, ver Tabla 2 en `data_quality.md`); "
      "las fuentes discrepan entre sí (Activity ≫ Origin en 'local' para FR), así que la conclusión depende de la fuente; "
      "~18.5% de los ítems no aparece en los metadatos; entidades históricas quedan UNMAPPED (needs decision); "
      "el país es del *artista* según metadatos externos y no de la canción.\n")

    # --- audio
    w("## 4. Audio — **NO-GO**\n")
    w("Los 5 archivos usados solo contienen: `user_id, item_id, artist_id` (interacciones), `user_id, country` y `item_id, country` (metadatos). "
      "No hay features de audio, embeddings, géneros ni tags en el dataset. Cualquier enfoque basado en contenido de audio "
      "requiere una fuente externa (p. ej. Deezer API / preview + extractor), fuera del alcance de esta capa y sujeta a licencias. "
      "Para ítems el único atributo es el país del artista.\n")

    overall = "GO CON LIMITACIONES"
    w(f"## Veredicto global: **{overall}**\n")
    w(f"- Sesgo de popularidad: {v_pb}.")
    w(f"- Nicho vs. mainstream: {'GO' if ok_nm else 'GO CON LIMITACIONES'}.")
    w("- Música local: " + "; ".join(f"{s} {v}" for s, (v, _) in verd_loc.items()) + ".")
    w("- Audio: NO-GO (no disponible).")
    w("\nGO global para el núcleo del proyecto (sesgo de popularidad + nicho/mainstream + re-ranking por popularidad), "
      "con limitaciones en música local y sin análisis de audio. Decisiones pendientes: ver `needs decision` en `data_quality.md` y `README.md`.\n")
    (ROOT / cfg["paths"]["reports"] / "go_no_go.md").write_text("\n".join(L) + "\n")
    return overall
