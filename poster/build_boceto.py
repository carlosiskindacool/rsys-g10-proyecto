"""Boceto del póster (D-H4, #74) sobre la plantilla del curso.

    pip install python-pptx Pillow
    python poster/build_boceto.py            # escribe poster/boceto_poster.pptx

Las cifras se leen de los reportes de validation del repo; no se escriben a mano.
Plantilla: posters/plantillas y ejemplos/poster_template.pptx (RecSysPUC-2026-2).
Logo: posters/plantillas y ejemplos/poster-example-latex.zip (puc-logo.png).
"""
import copy
import csv
from pathlib import Path

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
ASSETS = ROOT / "poster" / "assets"
OUT = ROOT / "poster" / "boceto_poster.pptx"

NAVY = RGBColor(0x1F, 0x49, 0x7D)
BLUE = RGBColor(0x4F, 0x81, 0xBD)
RED = RGBColor(0xC0, 0x50, 0x4D)
GREEN = RGBColor(0x4E, 0x8A, 0x3E)
GREY = RGBColor(0x8C, 0x96, 0xA5)
TEXT = RGBColor(0x22, 0x2B, 0x38)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xDC, 0xE6, 0xF2)
BODY = "Arial"
HEAD = "Georgia"


# ---------------------------------------------------------------- datos
def _csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _final_metrics_global():
    """Tabla global de reports/final_metrics_val.md -> {modelo: (nDCG, |Δ|, Δ)}."""
    out, inside = {}, False
    for line in (REPORTS / "final_metrics_val.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            inside = line.strip() == "## Global"
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if inside and len(cells) > 8 and cells[1] == "all":
            out[cells[0]] = (float(cells[5]), float(cells[7]), float(cells[8]))
    return out


def _reward_run(folder, model):
    for r in _csv(REPORTS / folder / "metrics.csv"):
        if r["model"] == model and r["scope"] == "all":
            return float(r["nDCG@10"]), float(r["Median abs %ΔMedian"]), float(r["Median %ΔMedian"])
    raise KeyError(model)


def _sac_b():
    for r in _csv(REPORTS / "sac_b_full_comparison_summary.csv"):
        if r["model"] == "SAC_B":
            return float(r["nDCG@10"]), float(r["Median abs %ΔMedian"]), float(r["Median %ΔMedian"])
    raise KeyError("SAC_B")


def _rerank():
    """Punto λ elegido por modelo base -> (λ, nDCG, |Δ|, Δ, caída relativa de nDCG)."""
    points = {(r["model"], float(r["lambda"])): r for r in _csv(REPORTS / "reranking_frontier_points.csv")}
    out = {}
    for s in _csv(REPORTS / "reranking_frontier_selection.csv"):
        lam = float(s["lambda"])
        p = points[(s["model"], lam)]
        out[s["model"]] = (lam, float(p["ndcg"]), float(p["abs_delta"]), float(p["delta_median"]), float(p["drop_all"]))
    return out


def load_results():
    base = _final_metrics_global()
    rr = _rerank()
    clipped = _reward_run("f54_full", "relative_clipped_15pct")
    rows = [
        ("ItemKNN", base["ItemKNN"], "base"),
        ("GRU-CE", base["GRU_CE"], "base"),
        ("SASRec", base["SASRec"], "base"),
        ("SQN-B", base["SQN"], "base"),
        ("SAC-B", _sac_b(), "base"),
        ("SQN-Bias recortada 15%", clipped, "bias"),
        ("SQN-Bias simétrica 15%", _reward_run("f64_full", "symmetric_ratio_15pct"), "bias"),
        (f"SASRec + re-ranking (λ = {_num(rr['SASRec'][0], 2)})", rr["SASRec"][1:4], "rerank"),
        (f"SQN-B + re-ranking (λ = {_num(rr['SQN'][0], 1)})", rr["SQN"][1:4], "rerank"),
    ]
    facts = {"sqn_abs": base["SQN"][1], "clipped_abs": clipped[1], "sqn_rr_abs": rr["SQN"][2],
             "sqn_rr_drop": rr["SQN"][4] * 100}
    return rows, facts


def _num(v, d):
    return f"{v:.{d}f}".replace(".", ",")


# ---------------------------------------------------------------- texto
def _remove(shape):
    shape._element.getparent().remove(shape._element)


def _run(p, text, size, color=TEXT, bold=False, italic=False, font=BODY, sub=False):
    r = p.add_run()
    r.text = text
    f = r.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, font
    f.color.rgb = color
    if sub:
        r._r.get_or_add_rPr().set("baseline", "-25000")
    return r


def _bullet(p, indent=0.32):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent))))
    pPr.set("indent", str(int(-Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for el in pPr.findall(qn(tag)):
            pPr.remove(el)
    bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
    pPr.append(bu)


def textbox(slide, x, y, w, h, paras, anchor=MSO_ANCHOR.TOP, name=None):
    """paras: lista de (runs, opciones); runs = [(texto, dict)]; opciones: bullet, align, after."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, (runs, opt) in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = opt.get("align", PP_ALIGN.LEFT)
        p.space_after = Pt(opt.get("after", 8))
        if opt.get("bullet"):
            _bullet(p)
        for text, kw in runs:
            _run(p, text, **kw)
    return tb


def replace_text(shape, lines):
    """Reemplaza el texto de una forma de la plantilla conservando el formato de su primer run."""
    tf = shape.text_frame
    first = tf.paragraphs[0]._p
    for p in list(tf._txBody.findall(qn("a:p")))[1:]:
        tf._txBody.remove(p)
    for el in list(first):
        if el.tag in (qn("a:br"), qn("a:fld")):
            first.remove(el)
    runs = first.findall(qn("a:r"))
    for r in runs[1:]:
        first.remove(r)
    runs[0].find(qn("a:t")).text = lines[0]
    prev = first
    for line in lines[1:]:
        p = copy.deepcopy(first)
        p.find(qn("a:r")).find(qn("a:t")).text = line
        prev.addnext(p)
        prev = p


def clone(slide, shape, dy=None, y=None, x=None, w=None):
    el = copy.deepcopy(shape._element)
    slide.shapes._spTree.append(el)
    new = slide.shapes[-1]
    if y is not None:
        new.top = Inches(y)
    if x is not None:
        new.left = Inches(x)
    if w is not None:
        new.width = Inches(w)
    return new


def card(slide, x, y, w, h, title, body, tag=None):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = TINT
    box.line.width = Pt(2)
    box.shadow.inherit = False
    pad = 0.3
    paras = [([(title, dict(size=30, bold=True, color=NAVY, font=HEAD))], dict(after=10))] + body
    textbox(slide, x + pad, y + pad, w - 2 * pad, h - 2 * pad, paras)
    if tag:
        t = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + w - 2.05), Inches(y + 0.32),
                                   Inches(1.75), Inches(0.5))
        t.adjustments[0] = 0.5
        t.fill.solid()
        t.fill.fore_color.rgb = RED
        t.line.fill.background()
        tf = t.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _run(p, tag, 16, color=WHITE, bold=True)


# ---------------------------------------------------------------- figuras
def transparent_logo():
    im = Image.open(ASSETS / "puc-logo.png").convert("RGBA")
    w, h = im.size
    for seed in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        ImageDraw.floodfill(im, seed, (255, 255, 255, 0), thresh=40)
    out = ASSETS / "puc-logo-transparente.png"
    im.save(out)
    return out


def frontier_global_panel():
    """Panel 'Global' de reports/figures/reranking_frontier.png (figura generada por src.report)."""
    im = Image.open(REPORTS / "figures" / "reranking_frontier.png")
    out = ASSETS / "reranking_frontier_global.png"
    im.crop((10, 100, 815, 635)).save(out)
    return out


# ---------------------------------------------------------------- póster
KEEP = {3, 20, 23, 29, 30, 31, 2, 4, 42, 34, 44, 22, 52, 41, 43, 45, 55, 58, 72}


def build():
    rows, facts = load_results()
    prs = Presentation(ASSETS / "poster_template.pptx")
    slide = prs.slides[0]
    shapes = {sh.shape_id: sh for sh in slide.shapes}
    for sid, sh in shapes.items():
        if sid not in KEEP:
            _remove(sh)

    # Encabezado
    replace_text(shapes[2], ["¿Puede una recompensa sensible al sesgo ajustar SQN a la popularidad de cada usuario?"])
    for r in shapes[2].text_frame.paragraphs[0].runs:
        r.font.size = Pt(52)
    shapes[2].left, shapes[2].width = Inches(4.6), Inches(30.9)
    replace_text(shapes[4], ["Carlos Rupallán · Elías Ayaach · Diego Lizama — Grupo 10",
                             "IIC3633 Sistemas Recomendadores · Pontificia Universidad Católica de Chile"])
    slide.shapes.add_picture(str(transparent_logo()), Inches(1.15), Inches(0.22), height=Inches(3.0))

    # Columna izquierda: pregunta, datos y métrica
    L, LW = 1.35, 9.0
    textbox(slide, L, 4.15, LW, 3.0, [
        ([("Pregunta", dict(size=30, bold=True, color=NAVY, font=HEAD))], dict(after=6)),
        ([("¿Puede una variante de SQN con una recompensa sensible al sesgo reducir el desajuste de "
           "popularidad respecto al historial de cada usuario, manteniendo una calidad competitiva?",
           dict(size=29, italic=True, color=TEXT))], {}),
    ])
    replace_text(shapes[22], ["Datos"])
    textbox(slide, L, 9.35, LW, 2.2, [
        ([("Music4All-Onion: ", dict(size=22, bold=True)), ("119.140 usuarios · 56.512 canciones · "
           "50,0 M pares usuario–canción · 253,0 M escuchas", dict(size=22))], dict(bullet=True)),
        ([("Split temporal. Popularidad, perfiles y grupos solo con train; decisiones solo con validation.",
           dict(size=22))], dict(bullet=True)),
    ])
    long_tail = REPORTS / "figures" / "fig2_long_tail.png"
    slide.shapes.add_picture(str(long_tail), Inches(L), Inches(11.65), width=Inches(LW))

    shapes[52].top, shapes[41].top = Inches(16.15), Inches(16.65)
    replace_text(shapes[41], ["Desajuste con el historial"])
    f = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(L), Inches(18.35), Inches(LW), Inches(1.35))
    f.adjustments[0] = 0.15
    f.fill.solid()
    f.fill.fore_color.rgb = TINT
    f.line.fill.background()
    tf = f.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    for text, sub in (("Δ", False), ("u", True), (" = 100 · (mediana P(Top-10", False), ("u", True),
                      (") − m", False), ("u", True), (") / m", False), ("u", True)):
        _run(p, text, 28, color=NAVY, font="Cambria", sub=sub)
    textbox(slide, L, 19.95, LW, 3.4, [
        ([("m", dict(size=21, bold=True)), ("u", dict(size=21, bold=True, sub=True)),
          (": mediana de popularidad P(i) del historial de train del usuario.", dict(size=21))], dict(bullet=True)),
        ([("Desajuste: ", dict(size=21, bold=True)), ("mediana entre usuarios de |Δ", dict(size=21)),
          ("u", dict(size=21, sub=True)), ("| (menor es mejor). Signo +: más popular que el historial.",
                                           dict(size=21))], dict(bullet=True)),
        ([("Calidad competitiva: ", dict(size=21, bold=True)),
          ("caída de nDCG@10 ≤ 5% frente a SASRec, global y en usuarios niche, middle y mainstream.",
           dict(size=21))], dict(bullet=True)),
    ])

    # Columna derecha, fila 1: método
    replace_text(shapes[34], ["Método: SQN-Bias y comparaciones"])
    X0, CW, GAP = 11.6, 5.55, 0.32
    cy, ch = 5.55, 4.05
    body = lambda *ps: [([(t, dict(size=23))], dict(bullet=True, after=8)) for t in ps]
    card(slide, X0, cy, CW, ch, "SQN sobre SASRec", body(
        "Cabeza supervisada (CE) recomienda; cabeza Q aprende con TD.",
        "Recompensa base B: 1 si descubre, 2 si reescucha. γ\u00a0=\u00a00,5."))
    card(slide, X0 + (CW + GAP), cy, CW, ch, "SQN-Bias", [
        ([("r = B − α · min(|P(i)/m", dict(size=24, font="Cambria", color=NAVY)),
          ("u", dict(size=24, font="Cambria", color=NAVY, sub=True)),
          (" − 1|, 1)", dict(size=24, font="Cambria", color=NAVY))], dict(after=10)),
    ] + body("Penaliza canciones más o menos populares que el perfil del usuario.",
             "α fijada sin mirar rankings: atenúa B un 15% en promedio."))
    card(slide, X0 + 2 * (CW + GAP), cy, CW, ch, "Re-ranking", [
        ([("Elige 10 de los Top-100 equilibrando relevancia y |mediana − m", dict(size=23)),
          ("u", dict(size=23, sub=True)), ("| / m", dict(size=23)), ("u", dict(size=23, sub=True)), (".", dict(size=23))],
         dict(bullet=True, after=8)),
    ] + body("Sin reentrenar; λ se elige en validation."))
    card(slide, X0 + 3 * (CW + GAP), cy, CW, ch, "Controles", body(
        "¿Llega la recompensa al ranking?", "γ = 0 vs 0,5 (#120)", "Supervisión ponderada sin Q (#121)",
        "SAC de Xin vs SQN (#125)"),
        tag="en curso")

    # Columna derecha, fila 2: resultados
    rib = clone(slide, shapes[42], y=9.8)
    lab = clone(slide, shapes[34], y=10.24)
    replace_text(lab, ["Resultados en validation · 115.779 usuarios · una semilla"])

    ty, th = 11.85, 5.7
    tbl = slide.shapes.add_table(len(rows) + 2, 4, Inches(X0), Inches(ty), Inches(9.7), Inches(th)).table
    for j, wdt in enumerate((4.4, 1.7, 1.8, 1.8)):
        tbl.columns[j].width = Inches(wdt)
    head = ("Modelo", "nDCG@10 ↑", "Mediana |Δ| ↓", "Mediana Δ")
    color_of = {"base": TEXT, "bias": RED, "rerank": GREEN}
    data = [(n, _num(v[0], 4), f"{_num(v[1], 1)}%", f"{'+' if v[2] >= 0 else '−'}{_num(abs(v[2]), 1)}%", k)
            for n, v, k in rows] + [("SAC-Bias recortada (#125)", "en curso", "en curso", "en curso", "pending")]
    for i in range(len(data) + 1):
        tbl.rows[i].height = Inches(th / (len(data) + 1))
        vals = head if i == 0 else data[i - 1][:4]
        kind = None if i == 0 else data[i - 1][4]
        for j, v in enumerate(vals):
            c = tbl.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = NAVY if i == 0 else (TINT if i % 2 == 0 else WHITE)
            c.margin_left = c.margin_right = Inches(0.12)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
            col = WHITE if i == 0 else (GREY if kind == "pending" else color_of[kind])
            _run(p, v, 17, color=col, bold=(i == 0 or kind in ("bias", "rerank")), italic=(kind == "pending"))

    chart_rows = [r for r in rows if r[0] not in ("ItemKNN", "GRU-CE")]
    cd = CategoryChartData()
    short = {"SQN-Bias recortada 15%": "Bias recortada", "SQN-Bias simétrica 15%": "Bias simétrica"}
    cd.categories = [short.get(n, n.split(" (λ")[0].replace("re-ranking", "rerank")) for n, _, _ in chart_rows]
    cd.add_series("Mediana |Δ|", [round(v[1], 1) for _, v, _ in chart_rows])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(22.1), Inches(11.75), Inches(6.6),
                                Inches(5.85), cd)
    chart = gf.chart
    chart.has_legend = False
    chart.has_title = True
    chart.chart_title.text_frame.text = "Mediana de |Δu| (%), menor es mejor"
    tp = chart.chart_title.text_frame.paragraphs[0]
    for r in tp.runs:
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(18), True, NAVY, BODY
    plot = chart.plots[0]
    plot.gap_width = 45
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = '0.0', False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size, dl.font.name, dl.font.color.rgb = Pt(15), BODY, TEXT
    ca = chart.category_axis
    ca.reverse_order = True
    ca.tick_labels.font.size, ca.tick_labels.font.name = Pt(15), BODY
    ca.format.line.color.rgb = GREY
    va = chart.value_axis
    va.visible = False
    from pptx.enum.chart import XL_TICK_LABEL_POSITION
    va.tick_label_position = XL_TICK_LABEL_POSITION.NONE
    va.has_major_gridlines = False
    va.maximum_scale = 72
    va.minimum_scale = 0
    for i, (_, _, k) in enumerate(chart_rows):
        pt = plot.series[0].points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = {"base": BLUE, "bias": RED, "rerank": GREEN}[k]

    fx, fw = 28.85, 5.85
    pic = slide.shapes.add_picture(str(frontier_global_panel()), Inches(fx), Inches(11.85), width=Inches(fw))
    textbox(slide, fx, 11.85 + pic.height / 914400 + 0.12, fw, 1.4, [
        ([("Frontera calidad–desajuste del re-ranking (global). Línea punteada: −5% de nDCG de SASRec.",
           dict(size=15, italic=True, color=TEXT))], {}),
    ])

    # Fila 3: conclusiones y próximos pasos
    replace_text(shapes[45], ["Conclusiones preliminares"])
    shapes[45].left, shapes[45].width = Inches(12.0), Inches(12.4)
    nxt = clone(slide, shapes[45], x=24.95, w=9.7)
    replace_text(nxt, ["Próximos pasos"])
    textbox(slide, X0 + 0.1, 19.55, 12.75, 2.6, [
        ([("Los modelos competitivos recomiendan canciones más populares que el historial (mediana de Δ > 0).",
           dict(size=23))], dict(bullet=True, after=8)),
        ([("SQN-Bias no mitiga: ", dict(size=23, bold=True, color=RED)),
          (f"conserva la calidad, pero el desajuste sube de {_num(facts['sqn_abs'], 1)}% (SQN-B) a "
           f"{_num(facts['clipped_abs'], 1)}%.", dict(size=23))], dict(bullet=True, after=8)),
        ([("El re-ranking sí mitiga: ", dict(size=23, bold=True, color=GREEN)),
          (f"{_num(facts['sqn_abs'], 1)}% → {_num(facts['sqn_rr_abs'], 1)}% con "
           f"−{_num(facts['sqn_rr_drop'], 1)}% de nDCG.", dict(size=23))], dict(bullet=True)),
    ])
    textbox(slide, 24.95, 19.55, 9.75, 2.6, [
        ([("¿El problema es el canal? γ, supervisión ponderada y SAC (#120, #121, #125).", dict(size=23))],
         dict(bullet=True, after=6)),
        ([("Análisis por grupo y largo de historial (#68).", dict(size=23))], dict(bullet=True, after=8)),
        ([("Límites: offline, feedback implícito (MNAR), una semilla.", dict(size=23))], dict(bullet=True)),
    ])

    replace_text(shapes[72], [
        "[1] X. Xin, A. Karatzoglou, I. Arapakis, J. M. Jose. Self-Supervised Reinforcement Learning for "
        "Recommender Systems. SIGIR 2020.",
        "[2] W.-C. Kang, J. McAuley. Self-Attentive Sequential Recommendation. ICDM 2018.",
        "[3] M. Moscati et al. Music4All-Onion: A Large-Scale Multi-Faceted Content-Centric Music "
        "Recommendation Dataset. CIKM 2022.",
    ])
    shapes[72].top = Inches(22.3)

    xml = slide._element.xml
    for rid, rel in list(slide.part.rels.items()):
        if rel.reltype.endswith("/image") and f'"{rid}"' not in xml:
            slide.part.rels.pop(rid)  # capturas de la plantilla que ya no se usan
    prs.save(OUT)
    print(f"escrito {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
