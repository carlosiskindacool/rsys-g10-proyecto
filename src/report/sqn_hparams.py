"""F6.3 — Búsqueda en validation de la recompensa, γ y `target_every` de SQN -> reports/sqn_hparams.md.

Parte de los valores provisorios de `config/data.yaml -> sequential.sqn` y varía UNO a la vez (recompensa
`relisten`, γ, `target_every`) con una muestra pequeña de usuarios de entrenamiento (`sqn.search`). La
arquitectura, el lr y el batch son los elegidos en F5.3 (`sequential.selected`). Todo se valida en el corte
`val` sobre la misma muestra fija de usuarios que SASRec (ADR-007); el corte `test` no se consulta. Cada
corrida deja su carpeta en data/processed/runs/temporal/val/<modelo>/ y se reutiliza si la configuración no
cambió, así que la búsqueda se puede interrumpir y retomar.

CÓMO SE ELIGE (y por qué no por nDCG)
    Con 1.000 usuarios, una semilla y 5 épocas las diferencias de nDCG@10 son pequeñas: en F5.3 las 11
    configuraciones quedaron dentro de ~2 % de ruido. Elegir por la décima del nDCG sería elegir ruido. Regla:
      1. Una configuración es INESTABLE si diverge (pérdida no finita) o si algún Q (el de las acciones
         tomadas o el máximo del siguiente estado, que es lo que usa el objetivo TD) supera
         `q_bound_tol * recompensa_max / (1 - γ)`, la cota teórica de Q con esas recompensas.
      2. Para cada factor se descartan las configuraciones inestables y solo se adopta un valor distinto del
         de partida si mejora el nDCG@10 de val en más de `min_rel_diff` (5 %, más del doble del ruido).
         Si no, se conserva el de partida: «sin diferencia clara».
    El script NO edita config/data.yaml: imprime los valores elegidos y quien lo corre los fija en un PR.

LÍMITES: un factor a la vez (no prueba combinaciones), muestra pequeña, una semilla. La instrumentación por
paso de Q, TD error y gradientes es F6.4; aquí solo se mide Q al final de cada corrida sobre una muestra fija
de transiciones de train.

    python -m src.report.sqn_hparams
    python -m src.report.sqn_hparams --n-users 100 --max-epochs 1 --out /tmp/sqn_hparams.md   # prueba corta
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.loader import load_temporal_dataset
from ..models.sequential import SequenceStore, train_config
from ..models.sequential.train import identity, next_item_loss, resolve_device, run_config, samples
from ..models.sqn import SQN, RewardLoader, SQNRecommender, td_loss
from . import sasrec_hparams
from .h1_results import _tbl

KEYS = (("relisten", "recompensa re-escucha"), ("gamma", "γ"), ("target_every", "target_every"))


def base_params(cfg):
    c = cfg["sequential"]["sqn"]
    return {"relisten": c["reward"]["relisten"], "discover": c["reward"]["discover"], "gamma": c["gamma"],
            "target_every": c["target_every"]}


def specs(cfg):
    """[(clave, valor, parámetros)]: la base y un valor cambiado a la vez."""
    base, grid = base_params(cfg), cfg["sequential"]["sqn"]["search"]
    out = [("base", None, dict(base))]
    for key, _ in KEYS:
        for v in grid[key]:
            out.append((key, v, {**base, key: v}))
    return out


def tag(p, n):
    return f"SQN_r{p['relisten']:g}_g{p['gamma']:g}_e{p['target_every']}_u{n}"


def q_bound(p):
    """Cota de Q: la mayor recompensa sobre (1 - γ)."""
    return max(p["discover"], p["relisten"]) / (1.0 - p["gamma"])


def load_sqn(run_dir, device):
    """SQN reconstruido desde el `config.json` + `model.pt` de una corrida."""
    a = json.loads((run_dir / "config.json").read_text())["arch"]
    m = SQN(a["n_items"], max_len=a["window"], d=a["d"], heads=a["heads"], layers=a["layers"], dropout=a["dropout"])
    m.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True))
    return m.to(device).eval()


@torch.no_grad()
def q_diagnostics(model, loader, p, n_batches=20):
    """Escala de Q sobre `n_batches` batches de transiciones de train (modelo en eval, él mismo como target).

    q_sa: Q de la acción tomada; q_next: el máximo de Q(s_{t+1}, ·) sobre ítems no escuchados (lo que
    bootstrapea el objetivo TD). L_s y L_Q con la misma definición que el entrenamiento.
    """
    qsa, qnext, ls, lq = [], [], [], []
    for i, b in enumerate(loader):
        if i >= n_batches:
            break
        scores, q = model.heads(b["seq"], b["exclude"])
        qn = model.q_values(b["next_seq"])
        qsa.append(q.gather(1, b["target"][:, None]).squeeze(1).float().cpu())
        qnext.append(qn.masked_fill(b["next_exclude"], float("-inf")).max(1).values[~b["done"]].float().cpu())
        ls.append(next_item_loss(scores, b["target"]).item())
        lq.append(td_loss(q, b["target"], b["reward"], qn, qn, b["done"], p["gamma"], b["next_exclude"]).item())
    qsa, qnext = torch.cat(qsa), torch.cat(qnext)
    return {"q_sa_mean": qsa.mean().item(), "q_sa_max": qsa.abs().max().item(),
            "q_next_mean": qnext.mean().item(), "q_next_max": qnext.abs().max().item(),
            "L_s": float(np.mean(ls)), "L_Q": float(np.mean(lq))}


def is_stable(status, diag, p, tol):
    """Estable = no divergió, Q finito y ningún Q pasa de `tol` veces la cota teórica."""
    vals = [diag[k] for k in ("q_sa_max", "q_next_max", "L_s", "L_Q")]
    if status == "diverged" or not all(np.isfinite(vals)):
        return False
    return max(diag["q_sa_max"], diag["q_next_max"]) <= tol * q_bound(p)


def decide(rows, min_rel_diff):
    """{clave: (valor elegido, motivo)}. `rows`: dicts con factor, valor, ndcg, stable; la primera es la base."""
    base, out = rows[0], {}
    for key, _ in KEYS:
        cand = [r for r in rows if r["factor"] in ("base", key) and r["stable"]]
        start = base["params"][key]
        if not cand:
            out[key] = (start, "ninguna configuración estable: revisar antes de elegir")
            continue
        best = max(cand, key=lambda r: r["ndcg"])
        gain = best["ndcg"] / base["ndcg"] - 1 if base["ndcg"] > 0 else float("inf")
        if not base["stable"]:
            out[key] = (best["params"][key], "el valor de partida es inestable; mejor configuración estable")
        elif best["params"][key] != start and gain > min_rel_diff:
            out[key] = (best["params"][key], f"mejora clara de nDCG@10 ({gain:+.1%}, umbral {min_rel_diff:.0%})")
        else:
            out[key] = (start, f"sin diferencia clara (mejor alternativa {gain:+.1%}, umbral {min_rel_diff:.0%}) "
                               "o inestable: se conserva el valor de partida")
    return out


def run_or_reuse(cfg, d, p, tcfg, run_dir, verbose=True):
    """Entrena la configuración o reutiliza la corrida guardada si es idéntica."""
    sel = cfg["sequential"]["selected"]
    rec = SQNRecommender(window=sel["window"], d=sel["d"], heads=sel["heads"], layers=sel["layers"],
                         dropout=sel["dropout"], device=cfg["sequential"]["train"]["device"], train=tcfg,
                         run_dir=run_dir, gamma=p["gamma"], target_every=p["target_every"],
                         reward={"discover": p["discover"], "relisten": p["relisten"]}, verbose=verbose)
    f = run_dir / "config.json"
    if f.exists() and (run_dir / "history.json").exists() and (run_dir / "model.pt").exists():
        saved = json.loads(f.read_text())
        if identity(saved) == identity(run_config(rec, d, tcfg)):
            if verbose:
                print(f"{run_dir.name}: reutilizada", flush=True)
            return saved, json.loads((run_dir / "history.json").read_text())
    if verbose:
        print(f"\n== {run_dir.name}", flush=True)
    rec.fit(d)
    return json.loads(f.read_text()), rec.history


def run(cfg=None, n_users=None, max_epochs=None, out=None, verbose=True):
    cfg = cfg or load_config()
    seq, sq = cfg["sequential"], cfg["sequential"]["sqn"]
    sc = {**sq["search"], **{k: v for k, v in (("n_users", n_users), ("max_epochs", max_epochs)) if v}}
    sel = seq["selected"]
    d = load_temporal_dataset("val", cfg)
    assert d.cut == "val"          # el corte test no se toca en la búsqueda
    device = resolve_device(seq["train"]["device"])
    runs = processed_dir(cfg) / "runs" / "temporal" / "val"
    tcfg = train_config(cfg, lr=sel["lr"], batch_size=sel["batch_size"], n_train_users=sc["n_users"],
                        max_epochs=sc["max_epochs"], patience=sc["patience"])
    train_u = samples(cfg, tcfg)[0]
    store = SequenceStore.load(cfg, users=train_u)

    rows = []
    for factor, value, p in specs(cfg):
        conf, hist = run_or_reuse(cfg, d, p, tcfg, runs / tag(p, sc["n_users"]), verbose)
        loader = RewardLoader(store, sel["window"], sel["batch_size"], seed=seq["seed"], limit=20 * sel["batch_size"],
                              device=device, discover=p["discover"], relisten=p["relisten"])
        diag = q_diagnostics(load_sqn(runs / tag(p, sc["n_users"]), device), loader, p)
        b = conf.get("best") or {}
        rows.append({"factor": factor, "valor": value, "params": p, "ndcg": b.get("ndcg", float("nan")),
                     "recall": b.get("recall", float("nan")), "epoch": b.get("epoch"), "epochs": len(hist["epochs"]),
                     "minutes": hist.get("seconds", 0) / 60, "status": hist["status"], "bound": q_bound(p),
                     "stable": is_stable(hist["status"], diag, p, sc["q_bound_tol"]), **diag})
    choice = decide(rows, sc["min_rel_diff"])

    # referencia: SASRec con exactamente el mismo protocolo de búsqueda (F5.3 la dejó guardada)
    sp = sasrec_hparams.base_params(cfg)
    sp.update(lr=sel["lr"], batch_size=sel["batch_size"])
    s_conf, _ = sasrec_hparams.run_or_reuse(cfg, d, sp, tcfg, runs / sasrec_hparams.tag(sp, sc["n_users"]), verbose)
    ref = (s_conf.get("best") or {}).get("ndcg", float("nan"))

    base = rows[0]
    L = []; w = L.append
    w("# Búsqueda de recompensa, γ y target_every de SQN (F6.3)\n")
    w("_Generado por `src/report/sqn_hparams.py`. Todas las cifras salen del código y se miden en el corte `val` "
      "([ADR-007](../docs/decisions/ADR-007-protocolo-evaluacion.md)); el corte `test` no se consulta._\n")
    w("## Protocolo\n")
    w(f"- **Pérdida:** L = L_s + L_Q (ADR-001, ADR-002); Double Q-learning con máximo solo sobre ítems no escuchados.")
    w(f"- **Fijo (F5.3):** W {sel['window']}, d {sel['d']}, {sel['layers']} capas, {sel['heads']} cabezas, dropout "
      f"{sel['dropout']}, lr {sel['lr']:g}, batch {sel['batch_size']}. Recompensa de descubrir = {base['params']['discover']:g}.")
    w(f"- **Búsqueda:** {sc['n_users']:,} usuarios de entrenamiento, hasta {sc['max_epochs']} épocas (patience "
      f"{sc['patience']}), una semilla, un valor a la vez respecto de los de partida (re-escucha "
      f"{base['params']['relisten']:g}, γ {base['params']['gamma']:g}, target_every {base['params']['target_every']}). "
      f"Validación sobre {seq['val_users']:,} usuarios fijos, la misma muestra de SASRec.")
    w(f"- **Dispositivo:** `{device}`.\n")
    w("## Cómo se elige (y por qué no por nDCG)\n")
    w("Con 1.000 usuarios, una semilla y pocas épocas las diferencias de nDCG@10 son pequeñas: en F5.3 las 11 "
      "configuraciones quedaron dentro de ~2 % de ruido. Elegir por la décima del nDCG sería elegir ruido, así que:\n")
    w(f"1. **Estabilidad primero.** Una configuración es inestable si diverge, si algún Q no es finito o si algún Q "
      f"(el de la acción tomada o el máximo del siguiente estado, que es lo que bootstrapea el objetivo) supera "
      f"{sc['q_bound_tol']:g} × recompensa_max / (1 − γ), la cota teórica de Q.")
    w(f"2. **Diferencias claras.** Entre las estables, un valor distinto del de partida solo se adopta si mejora el "
      f"nDCG@10 de val en más de {sc['min_rel_diff']:.0%}. Si no, se conserva el de partida.\n")
    w("## Resultados (val)\n")
    t = pd.DataFrame([{
        "Factor": r["factor"], "Valor": "—" if r["valor"] is None else f"{r['valor']:g}",
        "re-escucha": f"{r['params']['relisten']:g}", "γ": f"{r['params']['gamma']:g}",
        "every": r["params"]["target_every"], "nDCG@10": f"{r['ndcg']:.4f}", "Recall@10": f"{r['recall']:.4f}",
        "Δ vs base": f"{r['ndcg'] / base['ndcg'] - 1:+.1%}", "Épocas": r["epochs"], "Min": f"{r['minutes']:.1f}",
        "Estado": r["status"], "Q(s,a) máx": f"{r['q_sa_max']:.2f}", "Q(s') máx": f"{r['q_next_max']:.2f}",
        "Cota": f"{r['bound']:.1f}", "L_s": f"{r['L_s']:.2f}", "L_Q": f"{r['L_Q']:.3f}",
        "Estable": "sí" if r["stable"] else "**NO**"} for r in rows]).set_index("Factor")
    w(_tbl(t, fmt="{}") + "\n")
    w(f"Referencia: SASRec con este mismo protocolo (muestra de {sc['n_users']:,} usuarios): nDCG@10 {ref:.4f}.\n")
    w("`Q(s,a) máx` y `Q(s') máx` son el mayor |Q| sobre 20 batches de transiciones de train con el modelo final; "
      "`L_s` y `L_Q` son las pérdidas en esa muestra (en `eval`, la red como su propio target).\n")
    w("## Decisión\n")
    w("| Parámetro | Valor elegido | Motivo |\n|---|---|---|")
    for k, label in KEYS:
        v, why = choice[k]
        w(f"| {label} | **{v:g}** | {why} |")
    w("")
    unstable = [r for r in rows if not r["stable"]]
    if unstable:
        w("> ⚠ Configuraciones inestables: " + ", ".join(tag(r["params"], sc["n_users"]) for r in unstable) + ".\n")
    w("## Limitaciones\n")
    w("- Un factor a la vez: **la combinación elegida no fue probada**. Antes de usarla, correr "
      "`python -m src.models.sqn.train` con los valores nuevos y revisar que siga estable.")
    w("- Muestra pequeña, pocas épocas y una semilla: no distingue diferencias de unos pocos puntos de nDCG. "
      "`target_every` alto (3000) en 5 épocas de ~670 pasos implica una sola sincronización de la red target.")
    w("- La estabilidad se mide con Q al final de la corrida. Las curvas por paso de Q, TD error y gradientes "
      "llegan con F6.4 y deberían revisarse antes de dar F6.3 por cerrada.")
    w("- Se elige solo con val y sin mirar sesgo ni test (ADR-007); el efecto de la recompensa sobre el sesgo se "
      "estudia en fases posteriores.\n")
    w("## Para aplicar\n")
    w("Editar `config/data.yaml -> sequential.sqn` con los valores elegidos (quitar «provisorio»), entrenar con "
      "`python -m src.models.sqn.train`, actualizar la bitácora y abrir el PR.\n")
    out = Path(out) if out else ROOT / cfg["paths"]["reports"] / "sqn_hparams.md"
    out.write_text("\n".join(L))
    return out, rows, choice


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-users", type=int, help="usuarios de entrenamiento (por defecto sqn.search.n_users)")
    ap.add_argument("--max-epochs", type=int)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    print(run(n_users=a.n_users, max_epochs=a.max_epochs, out=a.out)[0])
