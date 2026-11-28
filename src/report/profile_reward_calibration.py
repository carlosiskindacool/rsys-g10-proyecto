"""F9.1/2: train-only paired calibration of the five SQN pilot settings."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from ..data.config import ROOT, load_config
from ..data.temporal_split import temporal_split_dir
from ..models.sequential.data import SequenceStore
from ..models.sqn.data import RewardLoader
from ..models.sqn.loss import SwapStep
from ..models.sqn.model import DoubleSQN
from ..models.sqn.monitor import grad_norms, loss_probe
from ..models.sqn.profile_reward import CANDIDATES, VERSION, penalty
from .reward_candidates_explore import matched_alpha


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=np.int64).tobytes()).hexdigest()


def calibration(output, device):
    cfg = load_config()
    protocol_path = ROOT / "config/f54/protocol.yaml"
    protocol = load_config(protocol_path)
    seed, epochs = protocol["seed"], protocol["epochs"]
    selected = cfg["sequential"]["selected"]
    batch_size, limit = protocol["batch_size"], protocol["decisions_per_epoch"]
    assert selected["batch_size"] == batch_size and selected["lr"] == protocol["lr"]
    assert cfg["sequential"]["seed"] == seed and cfg["sequential"]["sqn"]["gamma"] == protocol["gamma"]
    assert protocol["double_q"] == "swap" and protocol["next_topk"] is None
    split = temporal_split_dir(cfg)
    eligible = np.sort(pd.read_parquet(split / "boundaries.parquet", columns=["user_idx"]).user_idx)
    # Same sampling rule as sequential.data.pick_users. No held-out labels enter calibration.
    users = np.sort(np.random.default_rng(seed).choice(eligible, protocol["train_users"], replace=False))
    store = SequenceStore.load(cfg, users)
    items = pd.read_parquet(split / "item_popularity.parquet", columns=["item_idx", "popularity"])
    profiles = pd.read_parquet(split / "user_profiles.parquet", columns=["user_idx", "median_pop", "user_group"])
    data = SimpleNamespace(items=items, user_profiles=profiles)
    rows, pos = store.decision_points()
    assert len(rows) >= limit and limit % batch_size == 0
    selections = np.concatenate([np.random.default_rng(seed+e).permutation(len(rows))[:limit] for e in range(epochs)])
    target = store.items[store.offset[rows[selections]] + pos[selections]]
    profiles = profiles.set_index("user_idx").loc[users]
    groups = profiles.user_group.to_numpy()[rows[selections]]
    m = profiles.median_pop.to_numpy()[rows[selections]]
    p = items.set_index("item_idx").popularity.loc[target].to_numpy()
    base = np.where(store.relistens()[selections] > 0, 2., 1.)
    valid = np.isfinite(m) & (m > 0)
    output.mkdir(parents=True, exist_ok=False)
    configs = output / "rewards"
    configs.mkdir()
    cases = [("B", None, 0., np.zeros_like(base))]
    for kind in CANDIDATES:
        cost, _ = penalty(p, m, kind)
        for eta in protocol["attenuation_targets"]:
            alpha = round(matched_alpha(base, cost, eta), 6)
            if not 0 < alpha < 1:
                raise ValueError(f"{kind}: positive envelope exceeded")
            spec = dict(version=VERSION, candidate=kind, alpha=alpha, discover=1., relisten=2.)
            cases.append((f"{kind}_{round(100*eta)}pct", spec, eta, cost))

    stats, traces, manifest = [], [], []
    for name, spec, eta, cost in cases:
        alpha = spec["alpha"] if spec else 0.
        reward = base - alpha*cost
        if spec:
            (configs / f"{name}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
        for group in ["all", *np.unique(groups), "B=1", "B=2"]:
            mask = np.ones(len(base), bool) if group == "all" else (
                base == int(group[-1]) if group.startswith("B=") else groups == group)
            r, c = reward[mask], cost[mask]
            stats.append(dict(name=name, scope=group, count=len(r), alpha=alpha, cost_mean=c.mean(),
                              cost_sd=c.std(), cost_max=c.max(), saturated=(c==1).mean(),
                              min=r.min(), p05=np.quantile(r,.05), mean=r.mean(), sd=r.std(), max=r.max(),
                              nonpositive=(r<=0).sum(), attenuation=np.mean(1-r/base[mask])))
        loader = RewardLoader(store, selected["window"], batch_size, seed=seed, limit=limit,
                              device=device, discover=1., relisten=2., profile_reward=spec, train_data=data)
        torch.manual_seed(seed)
        model = DoubleSQN(store.n_items, selected["window"], **{k:selected[k] for k in
                          ("d","heads","layers","dropout")}).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=protocol["lr"])
        step = SwapStep(protocol["gamma"], seed=seed)
        for t, batch in enumerate(loader, 1):
            sl = slice((t-1)*batch_size, t*batch_size)
            np.testing.assert_array_equal(batch["target"].cpu().numpy(), target[sl])
            np.testing.assert_allclose(batch["reward"].cpu().numpy(), reward[sl], atol=2e-7, rtol=0)
            optimizer.zero_grad(set_to_none=True)
            loss = step(model, batch)
            probe = {}
            if t == 1 or t % 8 == 0:
                gs, gq, cos = loss_probe(model, step.terms)
                probe = dict(encoder_grad_sup=gs, encoder_grad_td=gq, cosine=cos)
            loss.backward()
            metrics = dict(supervised=step.terms[0].item(), td=step.terms[1].item(),
                           q_mean=step.aux["q_sa"].mean().item(), **grad_norms(model), **probe)
            if not np.isfinite(list(metrics.values())).all():
                raise ValueError(f"nonfinite {name}, update {t}: {metrics}")
            traces.append(dict(name=name, update=t, learner=step.learner, **metrics))
            optimizer.step()
            if t == protocol["probe_updates"]:
                break
        del optimizer, model, step, loss, batch
        manifest.append(dict(name=name, reward_file=f"rewards/{name}.yaml" if spec else None,
                             reward=spec or dict(discover=1., relisten=2.), alpha=alpha, target_attenuation=eta))
        print(name, alpha, flush=True)
    trace = pd.DataFrame(traces)
    stats = pd.DataFrame(stats)
    trace.to_csv(output/"updates.csv", index=False)
    stats.to_csv(output/"distributions.csv", index=False)
    steps = epochs*limit//batch_size
    coins = np.random.default_rng(seed).random(steps)<.5
    metadata = dict(protocol=protocol, cases=manifest, architecture=selected,
                    protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                    split=json.loads((split/"meta.json").read_text())["fingerprint"],
                    users_sha256=digest(users), draws_sha256=digest(selections), decisions=len(base),
                    unique_decisions=len(np.unique(selections)), invalid_profiles=int((~valid).sum()),
                    total_updates=steps, updates_a=int(coins.sum()), updates_b=int((~coins).sum()),
                    probe_device=device, torch_version=str(torch.__version__))
    (output/"manifest.json").write_text(json.dumps(metadata, indent=2)+"\n")
    fig, axes = plt.subplots(2,2,figsize=(11,7), layout="constrained")
    for ax, key in zip(axes.flat, ["supervised","td","grad_total","q_mean"]):
        for name, sub in trace.groupby("name",sort=False):
            ax.plot(sub["update"], sub[key],label=name,alpha=.85)
        ax.set(xlabel="Actualización SQN",ylabel=key)
    axes[1,1].legend(fontsize=7)
    fig.savefig(output/"curves.png",dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="new directory")
    parser.add_argument("--device",choices=["cpu","mps","cuda"],default="cpu")
    args = parser.parse_args()
    calibration(args.output, args.device)
