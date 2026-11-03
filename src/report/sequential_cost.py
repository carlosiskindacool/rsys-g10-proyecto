"""F5.2 — Costo de cómputo de SASRec (pesos aleatorios) -> reports/sasrec_cost.md.

Mide, con una muestra de usuarios, el tiempo de un paso de entrenamiento (adelante + atrás, y con Adam)
y la memoria máxima, para W=50 y W=200 y para tres variantes de la capa de salida:

    full     softmax sobre los 56.512 ítems, con los ya escuchados ocultos (lo que usa el modelo hoy)
    sampled  softmax sobre el objetivo + M negativos al azar por ejemplo (sin los ya escuchados)
    encoder  solo el codificador, sin capa de salida (para saber qué parte del paso es la salida)

Cada medición corre en un proceso aparte, con los batches ya armados, para que el pico de memoria
(RSS, `ru_maxrss`) sea el del paso y no el de la carga de datos. Extrapola la época a 10–20k usuarios y
mide la memoria del `SequenceStore` con todos los usuarios elegibles.

    python -m src.report.sequential_cost
"""
import json
import os
import platform
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from ..data.build import processed_dir
from ..data.config import ROOT, load_config
from ..data.temporal_split import load_temporal_split
from .h1_results import _tbl

N_USERS_COST = 2000                 # usuarios con los que se mide el paso
WINDOWS = (50, 200)
N_NEG = 1000                        # negativos por ejemplo en la variante muestreada
EXTRAPOLATE = (10_000, 20_000)
WARMUP, STEPS = 2, 8
VARIANTS = ("full", "sampled", "encoder")
ARCH = dict(d=64, heads=2, layers=2, dropout=0.2)    # los valores por defecto de SASRecRecommender
MEM_BUDGET_GB = 8.0                 # "cabe en memoria": pico del proceso por debajo de esto
DOMINANCE = 0.5                     # la salida "domina" si es más de la mitad del tiempo del paso
EPOCH_BUDGET_H = 2.0                # una época con la ventana más grande (W=200) no debe pasar de esto


# --- proceso hijo: un paso de entrenamiento medido en aislamiento ----------------------------------
def _peak_rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if platform.system() == "Darwin" else r * 1024      # bytes


def _sync(device):
    import torch
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def _child_step(window, variant, batches, device, seed=0):
    import torch
    import torch.nn.functional as F

    from ..models.sequential import SASRec

    z = np.load(batches)
    n = int(z["n"])
    data = [{k: torch.from_numpy(z[f"{k}{i}"]).to(device) for k in ("seq", "target", "exclude")}
            for i in range(n)]
    torch.manual_seed(seed)
    n_items = data[0]["exclude"].shape[1]
    model = SASRec(n_items, max_len=window, **ARCH).to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    base = _peak_rss()

    def loss_of(b):
        if variant == "full":
            return F.cross_entropy(model(b["seq"], b["exclude"]), b["target"])
        h = model.state(b["seq"])
        if variant == "encoder":
            return h.pow(2).mean()
        neg = torch.randint(0, n_items, (len(h), N_NEG), device=device)
        bad = b["exclude"].gather(1, neg) | (neg == b["target"][:, None])
        logits = model.candidate_scores(h, torch.cat([b["target"][:, None], neg], dim=1))
        logits[:, 1:] = logits[:, 1:].masked_fill(bad, float("-inf"))
        return F.cross_entropy(logits, torch.zeros(len(h), dtype=torch.long, device=device))

    fb, tot = [], []
    for i in range(WARMUP + STEPS):
        b = data[i % n]
        _sync(device); t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = loss_of(b)
        loss.backward()
        _sync(device); t1 = time.perf_counter()
        opt.step()
        _sync(device); t2 = time.perf_counter()
        if i >= WARMUP:
            fb.append(t1 - t0); tot.append(t2 - t0)
    peak = _peak_rss()
    return {"window": window, "variant": variant, "s_fwd_bwd": float(np.median(fb)),
            "s_step": float(np.median(tot)), "peak_rss": peak, "base_rss": base,
            "loss": float(loss.item())}


def _child_store():
    """Memoria del SequenceStore con todos los usuarios elegibles."""
    from ..models.sequential import SequenceStore

    t0 = time.perf_counter()
    st = SequenceStore.load(verbose=False)
    t_load = time.perf_counter() - t0
    peak_load = _peak_rss()
    arrays = {"items": st.items, "first": st.first, "offset": st.offset,
              "train_end": st.train_end, "val_end": st.val_end}
    t0 = time.perf_counter()
    rows, pos = st.decision_points()
    return {"users": int(st.n_users), "events": int(len(st.items)), "s_load": t_load,
            "s_points": time.perf_counter() - t0, "points": int(len(rows)),
            "bytes_store": int(sum(a.nbytes for a in arrays.values())),
            "bytes_points": int(rows.nbytes + pos.nbytes),
            "peak_rss_load": peak_load, "peak_rss_total": _peak_rss()}


def _spawn(*args):
    cmd = [sys.executable, "-m", "src.report.sequential_cost", "--child", *map(str, args)]
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(out.stderr[-2000:])
    return json.loads(out.stdout.strip().splitlines()[-1])


# --- proceso padre ---------------------------------------------------------------------------------
def _gb(b):
    return b / 1024 ** 3


def _mb(b):
    return b / 1024 ** 2


def measure(cfg, device="cpu", verbose=True):
    from ..models.sequential import SequenceStore, TrainLoader

    seq = cfg["sequential"]
    batch = seq["batch_size"]
    *_, bnd = load_temporal_split(cfg)
    users = np.sort(np.random.default_rng(seq["seed"]).choice(bnd.user_idx.to_numpy(), N_USERS_COST, replace=False))
    store = SequenceStore.load(cfg, users=users)
    ppu_all = float((bnd.n_train - 1).mean())          # puntos de decisión por usuario, todos los elegibles
    tmp = processed_dir(cfg) / "tmp_sequential_cost"
    tmp.mkdir(parents=True, exist_ok=True)
    rows, loader_s, points = [], {}, None
    try:
        for w in WINDOWS:
            loader = TrainLoader(store, w, batch, seed=seq["seed"])
            points = len(loader.rows)
            bs, t0 = [], time.perf_counter()
            for i, b in enumerate(loader):
                bs.append(b)
                if i + 1 == WARMUP + STEPS:
                    break
            loader_s[w] = (time.perf_counter() - t0) / len(bs)          # armar un batch (CPU, un hilo)
            f = tmp / f"batches_w{w}.npz"
            np.savez(f, n=len(bs), **{f"{k}{i}": b[k].numpy() for i, b in enumerate(bs) for k in b})
            for v in VARIANTS:
                r = _spawn("--window", w, "--variant", v, "--batches", f, "--device", device)
                r["s_loader"] = loader_s[w]
                rows.append(r)
                if verbose:
                    print(f"W={w} {v}: {r['s_step']*1000:.0f} ms/paso, pico {_mb(r['peak_rss']):.0f} MB", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    st = _spawn("--store")
    if verbose:
        print(f"store: {_gb(st['bytes_store']):.2f} GB, pico {_gb(st['peak_rss_total']):.2f} GB", flush=True)
    return {"steps": pd.DataFrame(rows), "store": st, "batch": batch, "sample_points": points,
            "sample_users": N_USERS_COST, "points_per_user": ppu_all, "device": device,
            "n_eligible": int(len(bnd))}


def _hours(points, batch, s_per_batch):
    return points / batch * s_per_batch / 3600


def run(cfg=None, device="cpu"):
    cfg = cfg or load_config()
    m = measure(cfg, device)
    seq, df, st, batch = cfg["sequential"], m["steps"], m["store"], m["batch"]
    ppu = m["points_per_user"]
    df["total"] = df.s_step + df.s_loader
    get = lambda w, v, c: float(df[(df.window == w) & (df.variant == v)][c].iloc[0])

    L = []; w_ = L.append
    w_("# Costo de cómputo de SASRec (F5.2)\n")
    w_("_Generado por `src/report/sequential_cost.py`. Todas las cifras salen del código. Pesos aleatorios: "
       "se mide el costo, no la calidad._\n")
    w_("## Cómo se mide\n")
    w_(f"- Modelo: d={ARCH['d']}, {ARCH['heads']} cabezas, {ARCH['layers']} capas, 56.512 ítems; batch {batch}; "
       f"dispositivo `{m['device']}` ({platform.machine()}, {os.cpu_count()} núcleos).")
    w_(f"- Muestra: {m['sample_users']:,} usuarios elegibles al azar (seed {seq['seed']}), "
       f"{m['sample_points']:,} puntos de decisión de train.")
    w_(f"- Paso = adelante + atrás (+ Adam); mediana de {STEPS} pasos tras {WARMUP} de calentamiento, cada "
       "variante en un proceso propio. Memoria = pico de RSS del proceso (incluye ~la base de torch); "
       "«+paso» es el pico menos el RSS justo antes del primer paso.")
    if m["device"] != "cpu":
        w_("- ⚠ Dispositivo no CPU: el RSS no refleja la memoria del acelerador; solo los tiempos son comparables.")
    w_("- Variantes de salida: **full** = softmax sobre el catálogo completo con lo ya escuchado oculto; "
       f"**sampled** = objetivo + {N_NEG:,} negativos uniformes por ejemplo (sin lo ya escuchado); "
       "**encoder** = solo el codificador (para aislar la salida).\n")

    w_("## Un paso de entrenamiento\n")
    t = pd.DataFrame({
        "W": df.window, "Variante": df.variant,
        "Adelante+atrás (ms)": df.s_fwd_bwd * 1000, "Paso con Adam (ms)": df.s_step * 1000,
        "Pico RSS (MB)": df.peak_rss.map(_mb), "+paso (MB)": (df.peak_rss - df.base_rss).map(_mb),
    }).set_index(["W", "Variante"])
    t.index = [f"W={a} · {b}" for a, b in t.index]
    t.index.name = "Configuración"
    w_(_tbl(t, fmt="{:,.0f}") + "\n")
    w_(f"Armar un batch en el `TrainLoader` (CPU, un hilo): "
       + ", ".join(f"W={w}: {loader_ms:.0f} ms" for w, loader_ms in
                   ((w, float(df[df.window == w].s_loader.iloc[0]) * 1000) for w in WINDOWS)) + ".\n")

    w_("## Época extrapolada\n")
    w_(f"Puntos de decisión por usuario (todos los elegibles, `n_train − 1`): **{ppu:,.0f}**. "
       "Época = una pasada por todos los puntos de decisión de los usuarios de la muestra; tiempo = pasos × "
       "(paso con Adam + armado del batch, sin solaparlos), variante **full**.\n")
    ex = {}
    for n in (*EXTRAPOLATE, m["n_eligible"]):
        ex[n] = {f"W={w}": _hours(n * ppu, batch, get(w, "full", "total")) for w in WINDOWS}
        ex[n]["Puntos"] = n * ppu
        ex[n]["Pasos"] = n * ppu / batch
    e = pd.DataFrame(ex).T[["Puntos", "Pasos", *[f"W={w}" for w in WINDOWS]]]
    e = pd.DataFrame({"Puntos de decisión": e.Puntos.map("{:,.0f}".format),
                      f"Pasos (batch {batch})": e.Pasos.map("{:,.0f}".format),
                      **{f"Época W={w} (h)": e[f"W={w}"].map("{:.1f}".format) for w in WINDOWS}})
    e.index = [f"{n:,} usuarios" for n in e.index]
    e.index.name = "Muestra"
    w_(_tbl(e, fmt="{}") + "\n")
    wmax = max(WINDOWS)
    fits = [n for n in EXTRAPOLATE if ex[n][f"W={wmax}"] <= EPOCH_BUDGET_H]
    w_(f"**Regla para la muestra:** la mayor de {EXTRAPOLATE[0]:,}–{EXTRAPOLATE[-1]:,} usuarios cuya época con "
       f"W={wmax} (la ventana más grande a explorar en F5.3) dura ≤ {EPOCH_BUDGET_H:g} h → "
       f"**{max(fits):,}**." if fits else
       f"**Regla para la muestra:** ninguna de {EXTRAPOLATE} usuarios cabe en {EPOCH_BUDGET_H:g} h por época "
       f"con W={wmax}; hay que acotar la época con `TrainLoader(limit=...)`.")
    w_("")
    n_sel, w_sel = seq["n_users"], seq["window"]
    if fits and n_sel != max(fits):
        w_(f"> ⚠ `sequential.n_users` en `config/data.yaml` ({n_sel}) no coincide con la regla ({max(fits):,}).\n")
    if n_sel is not None:
        h = _hours(n_sel * ppu, batch, get(w_sel, "full", "total"))
        w_(f"**Elegido en `config/data.yaml`:** W={w_sel} (provisoria; se fija en F5.3 sobre validation) y "
           f"`sequential.n_users = {n_sel:,}` → ~{n_sel * ppu:,.0f} puntos por época, ~{h:.1f} h por época con "
           "la variante completa. Para iterar hiperparámetros se puede acotar la época con `TrainLoader(limit=...)`.\n")

    w_("## Memoria del SequenceStore (todos los usuarios elegibles)\n")
    s = pd.DataFrame({"Valor": {
        "Usuarios": f"{st['users']:,}", "Eventos (hasta `val_end`)": f"{st['events']:,}",
        "Arreglos del store": f"{_gb(st['bytes_store']):.2f} GB",
        "Puntos de decisión": f"{st['points']:,} ({_gb(st['bytes_points']):.2f} GB)",
        "Pico RSS al cargar": f"{_gb(st['peak_rss_load']):.2f} GB",
        "Pico RSS con los puntos": f"{_gb(st['peak_rss_total']):.2f} GB",
        "Tiempo de carga / de puntos": f"{st['s_load']:.0f} s / {st['s_points']:.0f} s"}})
    s.index.name = "Medida"
    w_(_tbl(s, fmt="{}") + "\n")

    w_("## ¿Candidatos o catálogo completo?\n")
    w_(f"Regla: si la variante completa cabe en memoria (pico < {MEM_BUDGET_GB:g} GB) y la capa de salida no "
       f"es más de {DOMINANCE:.0%} del tiempo del paso, se usan todos los ítems; si no, se muestrea.\n")
    cmp_ = {}
    verdict = []
    for w in WINDOWS:
        full, smp, enc = (get(w, v, "s_step") for v in ("full", "sampled", "encoder"))
        share = max(0.0, (full - enc) / full)
        peak = _gb(get(w, "full", "peak_rss"))
        cmp_[f"W={w}"] = {"full (ms)": full * 1000, "sampled (ms)": smp * 1000, "encoder (ms)": enc * 1000,
                          "Salida / paso (full)": f"{share:.0%}", "Pico full (GB)": peak,
                          "Pico sampled (GB)": _gb(get(w, "sampled", "peak_rss")),
                          "full / sampled": f"{full / smp:.2f}×"}
        verdict.append((w, share, peak))
    c = pd.DataFrame(cmp_).T
    for col in ("full (ms)", "sampled (ms)", "encoder (ms)"):
        c[col] = c[col].map("{:.0f}".format)
    for col in ("Pico full (GB)", "Pico sampled (GB)"):
        c[col] = c[col].map("{:.2f}".format)
    c.index.name = "Ventana"
    w_(_tbl(c, fmt="{}") + "\n")
    need = [(w, sh, pk) for w, sh, pk in verdict if pk >= MEM_BUDGET_GB or sh > DOMINANCE]
    if not need:
        w_("**Decisión: no se usan candidatos, medido.** La variante completa cabe en memoria y la capa de "
           "salida no domina el paso en ninguna de las dos ventanas. El baseline y el SQN rankean y entrenan "
           "sobre los 56.512 ítems, sin muestrear negativos.\n")
    else:
        ws = ", ".join(f"W={w} (salida {sh:.0%}, pico {pk:.1f} GB)" for w, sh, pk in need)
        w_(f"**Decisión: se muestrean negativos.** La regla se incumple en {ws}. Los negativos se eligen "
           f"uniformes sobre el catálogo, {N_NEG:,} por ejemplo, excluyendo el objetivo y lo ya escuchado "
           "por el usuario; la misma regla vale para el baseline y para SQN.\n")
    out = ROOT / cfg["paths"]["reports"] / "sasrec_cost.md"
    out.write_text("\n".join(L))
    return out, m


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--child"]:
        opt = dict(zip(a[1::2], a[2::2])) if "--store" not in a else {}
        res = _child_store() if "--store" in a else _child_step(
            int(opt["--window"]), opt["--variant"], opt["--batches"], opt.get("--device", "cpu"))
        print(json.dumps(res))
    else:
        dev = a[a.index("--device") + 1] if "--device" in a else "cpu"
        path, _ = run(device=dev)
        print(path)
