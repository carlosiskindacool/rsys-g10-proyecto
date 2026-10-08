"""Borrador editable del informe H1 -> reports/h1_draft.md.

NO es el informe final. Todas las cifras se leen de los artefactos que produjo el
pipeline (`h1_summary.json`, `raw_scan.json`, `event_scan.json`, el split); este módulo
no calcula nada nuevo ni inventa valores. Lo observado y lo hipotético van en secciones
separadas y rotuladas.
"""
import json

import numpy as np

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_dataset
from ..data.split import split_dir

ORDER = ["Random", "MostPopular", "ItemKNN"]


def run(cfg=None, seed=42, k=10):
    cfg = cfg or load_config()
    pdir, sdir = processed_dir(cfg), split_dir(cfg, seed)
    S = json.loads((sdir / "h1_summary.json").read_text())
    raw = json.loads((pdir / "raw_scan.json").read_text())
    ev_f = pdir / "event_scan.json"
    ev = json.loads(ev_f.read_text()) if ev_f.exists() else None
    d = load_dataset(seed, cfg)
    it, pr = d.items, d.user_profiles
    pc = it.play_count.to_numpy()
    seen = pc > 0
    p = np.sort(pc[seen])[::-1]
    top10 = p[:int(np.ceil(0.10 * len(p)))].sum() / p.sum()
    nu = d.train.groupby("user_idx").size().to_numpy()
    fig = f"{cfg['paths']['figures'].split('/')[-1]}"

    L = []; w = L.append
    w("# H1 — Sesgo de popularidad en recomendación musical\n")
    w("> **BORRADOR.** Generado por `src/report/h1_draft.py`; pensado para editarse, no para "
      "entregarse tal cual. Toda cifra proviene del pipeline ejecutado con "
      f"`python run_h1.py` (seed={seed}).\n")

    # ------------------------------------------------------------------ 1
    w("## 1. Problema y motivación\n")
    w("Los sistemas de recomendación musical tienden a concentrar sus recomendaciones en un puñado "
      "de ítems muy escuchados. Ese fenómeno —*popularity bias*— no es solo una curiosidad "
      "estadística: degrada la experiencia de los usuarios cuyo gusto vive en la cola larga, "
      "reduce la diversidad de lo que se consume y realimenta el propio sesgo, porque lo recomendado "
      "se vuelve lo escuchado y lo escuchado vuelve a ser lo recomendado.\n")
    w("Lesota et al. (2021) estudian precisamente esto en música, y aportan el enfoque que tomamos "
      "prestado: no basta con mirar cuán populares son las recomendaciones en abstracto, hay que "
      "compararlas **con el perfil de cada usuario**. Un mismo ítem puede ser un desvío enorme para "
      "alguien de nicho y perfectamente normal para alguien mainstream. De ahí que midamos un "
      "*desplazamiento* relativo y no un nivel absoluto.\n")
    w(f"En nuestros datos el problema es visible antes de entrenar nada: el 10% de ítems más "
      f"escuchados concentra el **{top10:.1%}** de las reproducciones.\n")

    # ------------------------------------------------------------------ 2
    w("## 2. Objetivos y preguntas de investigación\n")
    w("Objetivo general: caracterizar cuánto sesgo de popularidad introducen modelos de "
      "recomendación estándar en un dataset musical a gran escala, y evaluar simultáneamente "
      "calidad y sesgo para dejar planteada una mitigación.\n")
    w("- **RQ1.** ¿Cuánto popularity bias presentan Random, MostPopular e ItemKNN?")
    w("- **RQ2.** ¿Qué relación existe entre calidad de recomendación y popularity bias?")
    w("- **RQ2b.** ¿Afecta el sesgo de forma distinta a usuarios niche, middle y mainstream?")
    w("- **RQ3 (Midterm, no abordada aquí).** ¿Puede una variante de Self-Supervised Q-learning con "
      "una recompensa sensible al sesgo reducirlo manteniendo calidad competitiva?\n")

    # ------------------------------------------------------------------ 3
    w("## 3. Datos\n")
    w(f"Usamos **{cfg['dataset']['title']}** (Zenodo {cfg['dataset']['zenodo_record']}, "
      f"{cfg['dataset']['license']}), que publica eventos de escucha de Last.fm sobre un catálogo "
      "de tracks con features multimodales.\n")
    w("| | |\n|---|---|")
    w(f"| Usuarios | {raw['users']:,} |")
    w(f"| Tracks | {raw['tracks']:,} |")
    w(f"| Interacciones (pares únicos user-track) | {raw['rows']:,} |")
    w(f"| Escuchas totales | {raw['plays']:,} |")
    w(f"| Densidad | {raw['rows']/(raw['users']*raw['tracks']):.3%} |")
    w(f"| Usuarios evaluables (≥{cfg['split']['min_interactions']} ítems) | {len(pr):,} |")
    w("")
    w("Dos propiedades hacen a este dataset adecuado para la pregunta. Primero, trae un "
      "**play count explícito** por par usuario-track: no hay que inferir cuántas veces se escuchó "
      "algo. Verificamos que la suma de esa columna "
      f"({raw['plays']:,}) coincide exactamente con el número de eventos individuales del archivo de "
      "timestamps, de modo que ambos archivos son consistentes. Segundo, trae el **timestamp de cada "
      "escucha**, lo que habilita la extensión secuencial que proponemos para el Midterm.\n")
    w("Lo que *no* trae: país, edad ni género del usuario, ni identificador de artista. Por eso no "
      "replicamos el eje de género de Lesota et al.; nuestro corte de usuarios es conductual.\n")

    # ------------------------------------------------------------------ 4
    w("## 4. Análisis descriptivo\n")
    w(f"La actividad por usuario es muy desigual: mediana de **{np.median(nu):,.0f}** ítems distintos "
      f"en train, p25 {np.percentile(nu,25):,.0f}, p75 {np.percentile(nu,75):,.0f} y un máximo de "
      f"{nu.max():,.0f}. La popularidad de los ítems lo es aún más: el top 1% concentra "
      f"{p[:int(np.ceil(0.01*len(p)))].sum()/p.sum():.1%} de las escuchas y el top 10%, {top10:.1%}.\n")
    w(f"![Actividad por usuario]({fig}/fig1_interacciones_por_usuario.png)\n")
    w(f"![Long tail]({fig}/fig2_long_tail.png)\n")
    w("El detalle completo —nulos, duplicados, contraste contra las cifras oficiales del dataset, "
      "distribuciones y umbrales— está en `reports/data_analysis.md`.\n")

    # ------------------------------------------------------------------ 5
    w("## 5. Cómo medimos el sesgo\n")
    w("**Partición.** 80/20 por usuario, seed fija y guardada en disco para que todo el equipo "
      "trabaje sobre exactamente los mismos datos. El orden importa: primero se parte, después se "
      "calcula popularidad **solo sobre train**. Ninguna estadística de popularidad, ni los perfiles "
      "de usuario, ni la segmentación en terciles tocan el conjunto de test.\n")
    w(f"**Popularidad.** `P(i)` = suma de reproducciones del ítem *i* en train "
      f"(`{cfg['popularity']['base_metric']}`), la misma definición que usa Lesota et al. "
      "Guardamos además `unique_user_count` para repetir el análisis como chequeo de robustez.\n")
    w("**Métrica principal: %ΔMedian.** Para cada usuario *u* comparamos la popularidad típica de "
      "lo que ya escucha con la de lo que el modelo le ofrece:\n")
    w("```\nhistory_median(u)     = mediana de P(i) sobre los ítems de u en train\n"
      "recommended_median(u) = mediana de P(i) sobre su lista recomendada\n\n"
      "                        recommended_median(u) - history_median(u)\n"
      "ΔMedian(u) = 100 * ---------------------------------------------\n"
      "                                history_median(u)\n```\n")
    w("Positivo significa que el modelo recomienda más popular que el perfil del usuario; cero, que "
      "va en línea con él; negativo, menos popular. Agregamos con la **mediana** de ΔMedian(u) entre "
      "usuarios, porque la distribución tiene cola derecha larga y la media la distorsiona; "
      "reportamos igualmente media, p25 y p75.\n")
    w(f"**Métrica secundaria: ARP@{k}**, la popularidad media de la lista recomendada. Es una "
      "magnitud absoluta, no relativa al usuario, así que acompaña a %ΔMedian pero no la reemplaza.\n")
    w(f"**Calidad: nDCG@{k} y Recall@{k}**, con relevancia binaria sobre los ítems de test y ranking "
      f"sobre todo el catálogo ({len(it):,} ítems) menos lo visto en train. Sin muestreo de negativos: "
      "los valores absolutos son bajos por construcción y lo informativo es la comparación.\n")

    # ------------------------------------------------------------------ 6
    w("## 6. Modelos base\n")
    w("Los tres comparten interfaz (`fit` / `recommend`) y ninguno recomienda ítems ya vistos en train.\n")
    w("- **Random.** k ítems no vistos, uniformemente al azar, con seed reproducible. Es el piso de "
      "calidad y, en un catálogo dominado por la cola, también un referente de 'sin sesgo hacia lo "
      "popular'.")
    w("- **MostPopular.** Ranking global por `P(i)`. Funciona como sanity check: si el pipeline de "
      "sesgo está bien, este modelo tiene que mostrar el mayor desplazamiento.")
    w("- **ItemKNN.** Filtrado colaborativo ítem-ítem, similitud coseno con shrinkage "
      "(Bell & Koren), 100 vecinos. Sin búsqueda de hiperparámetros: una configuración razonable y "
      "una segunda (50 vecinos) solo para comprobar que la conclusión no depende de ese número. "
      "**El catálogo no se filtra por popularidad**, porque recortarlo a los ítems más escuchados "
      "sesgaría el modelo hacia la cabeza por construcción y haría circular la RQ1.\n")

    # ------------------------------------------------------------------ 7
    w("## 7. Resultados iniciales — RESULTADOS OBSERVADOS\n")
    w(f"| Modelo | nDCG@{k} | Recall@{k} | Mediana %ΔMedian | ARP@{k} |\n|---|---|---|---|---|")
    for m in ORDER:
        r = S[m]
        w(f"| {m} | {r[f'nDCG@{k}']:.4f} | {r[f'Recall@{k}']:.5f} | "
          f"{r['Median %ΔMedian']:+,.0f}% | {r[f'ARP@{k}']:,.0f} |")
    w("")
    w(f"![Calidad frente a sesgo]({fig}/fig3_accuracy_vs_bias.png)\n")
    w(f"![%ΔMedian por grupo]({fig}/fig4_delta_por_grupo.png)\n")
    nd = {m: S[m][f"nDCG@{k}"] for m in ORDER}
    bi = {m: S[m]["Median %ΔMedian"] for m in ORDER}
    orden = sorted(ORDER, key=lambda m: nd[m])
    monotono = all(bi[a] < bi[b] for a, b in zip(orden, orden[1:]))
    dom = [(a, b) for a in ORDER for b in ORDER if a != b and nd[a] > nd[b] and bi[a] < bi[b]]

    w("**RQ1.** Los tres modelos se separan nítidamente: "
      + ", ".join(f"{m} {bi[m]:+,.0f}%" for m in ORDER) + ". Que Random quede por debajo de cero no es "
      "un error: muestrear uniformemente un catálogo con cola larga produce ítems bastante menos "
      "populares que los que la gente escucha de verdad. MostPopular, en el otro extremo, ofrece ítems "
      f"con una popularidad mediana {1 + bi['MostPopular']/100:,.0f} veces la del perfil del usuario, "
      "que es el comportamiento que esperábamos del sanity check.\n")

    if monotono:
        w("**RQ2.** En los tres puntos medidos el sesgo crece junto con la calidad ("
          + " → ".join(f"{m} {nd[m]:.4f} / {bi[m]:+,.0f}%" for m in orden) + "), lo que es compatible "
          "con un compromiso entre ambos objetivos.\n")
    else:
        w("**RQ2. El hallazgo más interesante de H1 es que no hay un compromiso simple.** Ordenados por "
          "calidad: " + " → ".join(f"{m} ({nd[m]:.4f}, {bi[m]:+,.0f}%)" for m in orden)
          + ". El sesgo no crece de forma monótona con la calidad.")
        if dom:
            a, b = dom[0]
            w(f"El caso decisivo es {a} frente a {b}: {a} alcanza {nd[a]/nd[b]:.0f} veces el nDCG de {b} "
              f"y al mismo tiempo un desplazamiento de popularidad {bi[b]/max(bi[a],1e-9):.0f} veces menor "
              f"({bi[a]:+,.0f}% contra {bi[b]:+,.0f}%). Dicho de otro modo, **{a} domina a {b} en los dos "
              "ejes a la vez**: en este dataset acertar no obliga a recomendar lo más popular.")
        pos = [m for m in ORDER if bi[m] > 0]
        w(f"Esto no significa que el sesgo desaparezca. {' y '.join(pos)} siguen recomendando por encima "
          f"del perfil del usuario, y el único modelo que baja de 0% es el que no tiene prácticamente "
          f"calidad alguna (Random, nDCG {nd['Random']:.5f}). La lectura razonable es que el compromiso "
          "aprieta cerca del extremo de sesgo nulo, pero entre esos extremos hay margen para mejorar el "
          "sesgo sin pagar calidad — y ese margen es justamente donde proponemos intervenir en el "
          "Midterm. **Son tres puntos, no una curva.**\n")

    w("**RQ2b.** El desplazamiento no se reparte igual entre usuarios; el detalle por tercil de "
      "mainstreaminess está en `reports/h1_results.md` y en la figura 4.\n")

    w(f"Una advertencia sobre la magnitud de los nDCG: el test es un 20% aleatorio de los ítems del "
      f"propio usuario, así que un modelo colaborativo que aprende su perfil los encuentra con "
      f"facilidad. El {nd['ItemKNN']:.3f} de ItemKNN es alto por el protocolo, no comparable con cifras "
      "de otros trabajos bajo protocolos distintos.\n")

    # ------------------------------------------------------------------ 8
    w("## 8. Propuesta para el Midterm — HIPÓTESIS / TRABAJO FUTURO\n")
    w("> Nada de esta sección está implementado ni probado. Es la dirección que proponemos explorar.\n")
    if ev:
        w(f"Verificamos primero que los datos la permiten: hay **{ev['rows']:,} eventos con timestamp** "
          f"de {ev['users']:,} usuarios, sin timestamps faltantes "
          f"({ev['missing_ts']:,}), ordenables por usuario. El diagnóstico completo, con su veredicto, "
          "está en `reports/rl_feasibility.md`.\n")
    else:
        w("La verificación de factibilidad secuencial está en `reports/rl_feasibility.md`.\n")
    w("Partiríamos del esquema SQN de Xin et al. (2020), que mantiene una cabeza de recomendación "
      "self-supervised y le añade una cabeza de Q-learning, de modo que el RL **complementa** el "
      "objetivo supervisado en lugar de reemplazarlo:\n")
    w("```\nL_SQN = L_supervised + L_Q\n```\n")
    w("La cabeza supervisada seguiría aprendiendo relevancia a partir de la secuencia observada. "
      "Nuestra contribución propuesta sería introducir en la cabeza Q una recompensa sensible al "
      "sesgo de popularidad. Una candidata inicial:\n")
    w("```\np_i        = log(1 + popularity(i))\n"
      "m_u        = mediana de p_i sobre el historial de train del usuario u\n"
      "r_bias(u,i) = -max(0, p_i - m_u)\n```\n")
    w("La idea es penalizar solo el exceso: si el ítem recomendado tiene una popularidad parecida a "
      "la del perfil del usuario, el castigo es nulo; si es bastante más popular, crece. El logaritmo "
      "comprime una distribución con cola muy larga para que la penalización no quede dominada por "
      "un puñado de hits.\n")
    w("**Esta recompensa es una propuesta a estudiar, no un resultado.** No afirmamos que funcione. "
      "Entre otras cosas habría que decidir cómo combinarla con una recompensa de relevancia, con qué "
      "peso, y comprobar que no colapsa en recomendar cola larga irrelevante —que es justamente lo que "
      "hace Random, y ya sabemos qué calidad tiene. El plan de trabajo es: (i) reevaluar los baselines "
      "bajo split temporal, (ii) implementar el modelo secuencial base y su cabeza supervisada, "
      "(iii) añadir la cabeza Q con la recompensa de sesgo, (iv) comparar en el plano calidad–sesgo "
      "de la figura 3.\n")

    # ------------------------------------------------------------------ 9
    w("## 9. Limitaciones\n")
    w(f"1. **El catálogo ya viene filtrado.** Los {raw['tracks']:,} tracks son los que tienen features "
      "multimodales en el dataset, no el catálogo completo de Last.fm. La cola fría real es mucho más "
      "larga, así que nuestras cifras de concentración son una **cota inferior** del sesgo real.")
    w("2. **Sin metadatos de usuario** (país, edad, género): no podemos replicar el eje demográfico de "
      "Lesota et al. Los grupos niche/middle/mainstream son terciles relativos a esta población, no "
      "una definición absoluta de 'nicho'.")
    w("3. **Sin `artist_id`**: todo el análisis es a nivel de track.")
    w("4. **El split es aleatorio por usuario, no temporal.** Es adecuado para los modelos no "
      "secuenciales de H1, pero los resultados del Midterm requerirán reevaluar bajo protocolo "
      "temporal y no serán directamente comparables con esta tabla.")
    w("5. Los datos son scrobbles de Last.fm: registran lo que el usuario reprodujo, no "
      "recomendaciones que aceptó. La popularidad que medimos es consumo observado.")
    w("6. Una sola seed. No hay intervalos de confianza ni repeticiones.\n")

    # ------------------------------------------------------------------ 10
    w("## 10. Referencias\n")
    w("- Lesota, O., Melchiorre, A. B., Rekabsaz, N., Brandl, S., Kowald, D., Lex, E., & Schedl, M. "
      "(2021). *Analyzing Item Popularity Bias of Music Recommender Systems: Are Different Genders "
      "Equally Affected?* RecSys '21.")
    w("- Xin, X., Karatzoglou, A., Arapakis, I., & Jose, J. M. (2020). *Self-Supervised Reinforcement "
      "Learning for Recommender Systems.* SIGIR '20.")
    w("- Moscati, M., Parada-Cabaleiro, E., Deldjoo, Y., Zangerle, E., & Schedl, M. (2022). "
      "*Music4All-Onion — A Large-Scale Multi-faceted Content-Centric Music Recommendation Dataset.* "
      "CIKM '22.")
    w("- Bell, R. M., & Koren, Y. (2007). *Improved Neighborhood-based Collaborative Filtering.* "
      "KDD Cup and Workshop. (origen del término de shrinkage usado en ItemKNN)\n")

    path = ROOT / cfg["paths"]["reports"] / "h1_draft.md"
    path.write_text("\n".join(L) + "\n")
    return path
