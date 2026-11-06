"""Informe Midterm (H2): tablas y cifras en LaTeX -> reports/entrega_2/generado/.

No entrena ni evalúa nada: lee lo que ya dejaron los reportes del repo, para que toda cifra del informe salga
del código (AGENTS.md):

    baselines_temporal  -> runs/temporal/summary.json             (Random, MostPopular, ItemKNN)
    sasrec_eval/sqn_eval-> runs/temporal/test/{SASRec,SQN}/       (per_user.parquet, config.json)
    exposure            -> runs/temporal/exposure.json            (APLT, Coverage, Gini)
    sqn_stability --double-q swap -> runs/temporal/val/sqn_stability_paper.json  (estudio de recompensas)
    niche_eval          -> runs/temporal/niche_eval.json          (propuesta ADR-009)
    H1 (run_h1.py)      -> splits/seed_42/h1_summary.json         (split aleatorio de la Entrega 1)

Escribe `cifras.tex` (macros \\newcommand con cada número citado en el texto) y `tabla_*.tex`, que
`reports/entrega_2/midterm.tex` incluye con \\input. Si cambia un resultado, se regenera y el informe se actualiza.

    python -m src.report.midterm
"""
import json
import shutil

import numpy as np

from ..data.config import ROOT, load_config
from ..data.loader import processed_dir
from ..eval.persist import load_run
from ..eval.runner import aggregate
from .baselines_temporal import K, runs_dir
from .sqn_eval import checkpoint_dir, paired, stability

FIGURES = ["fig18_sqn_final.png", "fig17_sqn_td_variantes.png", "fig12_sqn_q_escala.png"]   # las que usa midterm.tex
BASELINES = ["Random", "MostPopular", "ItemKNN", "ItemKNN(k=50)"]
V1_RUNS = {"B": "SQN_stab_B_d1_r2_g0.5_e1000_u1000", "C": "SQN_stab_C_d0.2_r1_g0.5_e1000_u1000"}


def num(x, d=4):
    """Número con coma decimal y punto de miles, como en el resto del informe."""
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, d=1, sign=False):
    s = num(abs(x) if sign else x, d)
    return (("+" if x >= 0 else "$-$") + s if sign else s) + r"\%"


def pp(x, d=1):
    return ("+" if x >= 0 else "$-$") + num(abs(x), d) + " pp"


def collect(cfg):
    runs = runs_dir(cfg)
    summary = json.loads((runs / "summary.json").read_text())["test"]
    expo = json.loads((runs / "exposure.json").read_text())["test"]
    niche = json.loads((runs / "niche_eval.json").read_text())["test"]
    study = json.loads((runs / "val" / "sqn_stability_paper.json").read_text())
    h1 = json.loads((processed_dir(cfg) / "splits" / "seed_42" / "h1_summary.json").read_text())
    pu = {m: load_run(runs / "test" / m)[1] for m in ("SASRec", "SQN")}
    rows = {m: summary[m] for m in BASELINES}
    rows.update({m: aggregate(p, K) for m, p in pu.items()})
    pair = {c: paired(pu["SASRec"], pu["SQN"], c) for c in ("ndcg", "arp")}
    ck = checkpoint_dir(cfg)
    conf, hist = (json.loads((ck / f).read_text()) for f in ("config.json", "history.json"))
    st = stability(cfg, conf, hist)
    v1 = {}                                   # SQN v1: copia sincronizada (F6.2), mismo criterio de estabilidad
    for name, tag in V1_RUNS.items():
        cv, hv = (json.loads((runs / "val" / tag / f).read_text()) for f in ("config.json", "history.json"))
        v1[name] = {**stability(cfg, cv, hv), "every": cv["train"]["target_every"]}
    return dict(rows=rows, expo=expo, niche=niche, study=study, h1=h1, pair=pair, st=st, conf=conf, hist=hist,
                v1=v1, sasrec=pu["SASRec"], sqn=pu["SQN"])


def macros(c, cfg):
    r, e, n, s, st = c["rows"], c["expo"], c["niche"], c["study"], c["st"]
    ss, sq = r["SASRec"], r["SQN"]
    comp, gr = n["composition"], n["groups"]
    pn, pa = c["pair"]["ndcg"], c["pair"]["arp"]
    t = c["conf"]["train"]
    cand = {x["name"]: x for x in s["candidates"]}
    attr = {x["name"]: x for x in s["attribution"]}
    passes = [x["name"] for x in s["candidates"] if x["passes"]]
    hp, tp = comp["head"]["popularidad mediana"], comp["tail"]["popularidad mediana"]
    m = {
        # protocolo y Entrega 1
        "nUsuariosEval": num(ss["usuarios"], 0),
        "ndcgKnnHUno": num(c["h1"]["ItemKNN"]["nDCG@10"]),
        "ndcgKnnTemporal": num(r["ItemKNN"]["nDCG@10"]),
        # resultado principal (test)
        "ndcgSASRec": num(ss["nDCG@10"]), "ndcgSQN": num(sq["nDCG@10"]),
        "deltaSASRec": pct(ss["Median %ΔMedian"], sign=True), "deltaSQN": pct(sq["Median %ΔMedian"], sign=True),
        "deltaDiff": pp(sq["Median %ΔMedian"] - ss["Median %ΔMedian"]),
        "arpSASRec": num(ss["ARP@10"], 0), "arpSQN": num(sq["ARP@10"], 0),
        "dNdcgRel": pct(100 * pn["mean"] / ss["nDCG@10"], sign=True),
        "dNdcgCI": f"[{num(pn['lo'])}; {num(pn['hi'])}]",
        "dArpRel": pct(100 * pa["mean"] / ss["ARP@10"], sign=True),
        "dArpCI": f"[{num(pa['lo'], 0)}; {num(pa['hi'], 0)}]",
        "apltSASRec": num(e["SASRec"]["APLT@10"], 3), "apltSQN": num(e["SQN"]["APLT@10"], 3),
        "covSASRec": pct(100 * e["SASRec"]["Coverage@10"]), "covSQN": pct(100 * e["SQN"]["Coverage@10"]),
        "giniSASRec": num(e["SASRec"]["Gini@10"], 3), "giniSQN": num(e["SQN"]["Gini@10"], 3),
        # SQN final
        "sqnUsuarios": num(t["n_train_users"], 0), "sqnEpocas": str(c["conf"]["epochs_run"]),
        "sqnMejorEpoca": str(c["conf"]["best"]["epoch"] + 1),
        "sqnHoras": num(c["conf"]["seconds"] / 3600, 1),
        "sqnGamma": num(t["gamma"], 1), "sqnRDesc": num(t["reward"]["discover"], 0),
        "sqnRReesc": num(t["reward"]["relisten"], 0),
        "qPNoventaNueve": num(st["q99_ratio"], 2), "qTol": num(st["tol"], 1),
        "qCrece": pct(100 * st["growth"], sign=True), "qMaxCrece": pct(100 * st["max_growth"], 0),
        "qMedio": num(st["q_sa_mean"], 2), "qEsperado": num(st["q_mean_expected"], 2),
        # SQN v1 (copia sincronizada)
        "vUnoCreceB": pct(100 * c["v1"]["B"]["growth"], 0, sign=True),
        "vUnoCreceC": pct(100 * c["v1"]["C"]["growth"], 0, sign=True),
        "vUnoPNoventaNueveB": num(c["v1"]["B"]["q99_ratio"], 2), "vUnoPNoventaNueveC": num(c["v1"]["C"]["q99_ratio"], 2),
        "vUnoEvery": num(c["v1"]["B"]["every"], 0),
        "sasEpocas": str(cfg["sequential"]["train"]["max_epochs"]),
        # estudio de recompensas (1.000 usuarios, val)
        "estUsuarios": num(s["n_users"], 0), "estEpocas": str(s["max_epochs"]),
        "estPasan": ", ".join(passes),
        "seedSD": num(s["seed_sd"], 1) + " pp", "seedUmbral": num(s["noise_sd_mult"] * s["seed_sd"], 1) + " pp",
        "bTotal": pp(attr["B"]["split"]["delta"][0]), "bEscala": pp(attr["B"]["split"]["delta"][1]),
        "bContenido": pp(attr["B"]["split"]["delta"][2]),
        "aCambia": pct(100 * attr["A"]["change"][0], 0), "ruidoCambia": pct(100 * attr["A"]["change"][1], 0),
        "aNdcg": pct(100 * (cand["A"]["ndcg"] / s["ref_ndcg"] - 1), 0, sign=True),
        "bcCambiaMin": pct(100 * min(attr[k]["change"][0] for k in ("B", "C", "E")), 0),
        "bcCambiaMax": pct(100 * max(attr[k]["change"][0] for k in ("B", "C", "E")), 0),
        # datos sesgados y propuesta ADR-009
        "headCatalogo": pct(100 * comp["head"]["catálogo"]), "headDescubre": pct(100 * comp["head"]["descubrimientos"]),
        "tailCatalogo": pct(100 * comp["tail"]["catálogo"]), "tailDescubre": pct(100 * comp["tail"]["descubrimientos"]),
        "headTopSASRec": pct(100 * gr["SASRec"]["head"]["share_topk"]),
        "tailTopSASRec": pct(100 * gr["SASRec"]["tail"]["share_topk"]),
        "aciertaHeadSASRec": pct(100 * gr["SASRec"]["head"]["hit_rate"], 2),
        "aciertaTailSASRec": pct(100 * gr["SASRec"]["tail"]["hit_rate"], 2),
        "aciertaTailSQN": pct(100 * gr["SQN"]["tail"]["hit_rate"], 2),
        "ipsRatioMedio": num((hp / tp) ** 0.5, 1) + r"$\times$", "ipsRatioUno": num(hp / tp, 1) + r"$\times$",
    }
    return "\n".join([f"% Generado por src/report/midterm.py. No editar a mano: regenerar con "
                      "`python -m src.report.midterm`."]
                     + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]) + "\n"


def tabla_resultados(c):
    r, e = c["rows"], c["expo"]
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\hline",
             r"Modelo & nDCG@10 & Recall@10 & \%$\Delta$Median & ARP@10 & APLT@10 & Coverage & Gini \\", r"\hline"]
    for m in BASELINES + ["SASRec", "SQN"]:
        a, x = r[m], e[m]
        name = r"\textbf{SQN}" if m == "SQN" else m
        lines.append(f"{name} & {num(a['nDCG@10'])} & {num(a['Recall@10'])} & "
                     f"{pct(a['Median %ΔMedian'], sign=True)} & {num(a['ARP@10'], 0)} & {num(x['APLT@10'], 3)} & "
                     f"{pct(100 * x['Coverage@10'])} & {num(x['Gini@10'], 3)} \\\\")
        if m == "ItemKNN(k=50)":
            lines.append(r"\hline")
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n"


def tabla_recompensas(c):
    """Candidatas de recompensa: estabilidad, calidad y de dónde viene el cambio de popularidad."""
    s = c["study"]
    attr = {x["name"]: x for x in s["attribution"]}
    lines = [r"\begin{tabular}{lccccrrr}", r"\hline",
             r" & \multicolumn{2}{c}{Recompensa} & & & \multicolumn{3}{c}{Cambio de $\dmed$ frente a SASRec} \\",
             r"Cand. & descubrir & re-escuchar & Q estable & nDCG@10 & total & por escala & por contenido \\",
             r"\hline"]
    for x in s["candidates"]:
        a = attr[x["name"]]["split"]["delta"]
        stable = x["stable"] and x.get("stops", True)
        name = rf"\textbf{{{x['name']}}}" if x["name"] == "B" else x["name"]
        lines.append(f"{name} & {num(x['discover'], 1 if x['discover'] % 1 else 0)} & {num(x['relisten'], 0)} & "
                     f"{'sí' if stable else 'no'} & {pct(100 * (x['ndcg'] / s['ref_ndcg'] - 1), 0, sign=True)} & {pp(a[0])} & {pp(a[1])} & {pp(a[2])} \\\\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n"


def tabla_nicho(c):
    n = c["niche"]
    comp, gr = n["composition"], n["groups"]
    lines = [r"\begin{tabular}{lrrrrr}", r"\hline",
             r"Grupo & \% catálogo & \% descubrimientos & \% top-10 SASRec & acierta SASRec & acierta SQN \\",
             r"\hline"]
    for g in ("head", "middle", "tail"):
        lines.append(f"{g} & {pct(100 * comp[g]['catálogo'])} & {pct(100 * comp[g]['descubrimientos'])} & "
                     f"{pct(100 * gr['SASRec'][g]['share_topk'])} & {pct(100 * gr['SASRec'][g]['hit_rate'], 2)} & "
                     f"{pct(100 * gr['SQN'][g]['hit_rate'], 2)} \\\\")
    return "\n".join(lines + [r"\hline", r"\end{tabular}"]) + "\n"


def run(cfg=None):
    cfg = cfg or load_config()
    c = collect(cfg)
    out = ROOT / cfg["paths"]["reports"] / "entrega_2" / "generado"
    out.mkdir(parents=True, exist_ok=True)
    files = {"cifras.tex": macros(c, cfg), "tabla_resultados.tex": tabla_resultados(c),
             "tabla_recompensas.tex": tabla_recompensas(c), "tabla_nicho.tex": tabla_nicho(c)}
    for name, txt in files.items():
        (out / name).write_text(txt, encoding="utf-8")
    figs = out.parent / "figures"              # copia junto al informe, para subir la carpeta tal cual a Overleaf
    figs.mkdir(exist_ok=True)
    for f in FIGURES:
        shutil.copy2(ROOT / cfg["paths"]["reports"] / "figures" / f, figs / f)
    print(f"-> {out} ({', '.join(files)})")
    return out


if __name__ == "__main__":
    run()
