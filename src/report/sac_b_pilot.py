"""Controlled B-only prepilot for F10.9; preserves the full trained SQN-B reference.

python -m src.report.sac_b_pilot --device mps
Completed runs can be reused only with identical specification, source and split.
There is no optimizer resume for partial runs.
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import torch
import yaml

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..eval.persist import load_topk, save_run
from ..eval.runner import evaluate
from ..models.sac import SACRecommender
from ..models.sac.monitor import SACMonitor
from ..models.sac.train import _provenance, _reference_hashes
from ..models.sequential.data import SequenceStore
from ..models.sequential.recommender import SASRecRecommender
from ..models.sequential.train import samples, _md5
from ..models.sqn import SQNRecommender, sqn_train_config


def validate_spec(spec):
    t, warms = spec["train"], spec["warmup_updates"]
    if spec["reward"] != {"discover":1.,"relisten":2.} or spec["gamma"] != .5:
        raise ValueError("this calibration fixes B and gamma=0.5")
    if len(warms) != 2 or len(set(warms)) != 2 or any(type(x) is not int or x < 1 for x in warms):
        raise ValueError("exactly two distinct positive warm-up lengths are required")
    if t["limit"] < 1 or t["batch_size"] < 1 or t["limit"] % t["batch_size"]:
        raise ValueError("use complete equal batches for the common budget")
    steps = t["limit"] // t["batch_size"]
    total = steps * t["max_epochs"]
    if not max(warms) < t["selection_start_update"] <= total:
        raise ValueError("common selection window must follow both warm-ups and fit in the budget")
    if t["patience"] < t["max_epochs"] or t.get("eval_every",1) != 1:
        raise ValueError("the prepilot must complete its fixed budget and validate every epoch")
    return steps, total


def state_digest(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():
        x=value.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(x.shape).encode());h.update(x.tobytes())
    return h.hexdigest()


class CountedSQNStep:
    """Transparent SQN loss, with the same diagnostics/counters as the SAC prepilot."""
    def __init__(self, inner, snapshots=()):
        self.inner, self.snapshots = inner, tuple(snapshots)
        self.counts={"a":0,"b":0};self.completed_updates=0
        self.phase="sqn"

    def __call__(self,model,batch):
        loss=self.inner(model,batch)
        self.terms=self.inner.terms
        self.ce,self.td=self.terms
        self.learner=self.inner.learner
        self.aux={**self.inner.aux,"weights":torch.ones_like(self.inner.aux["q_sa"])}
        return loss

    def after_optimizer_step(self,model,run_dir=None):
        self.completed_updates+=1;self.counts[self.learner]+=1
        if run_dir is not None and self.completed_updates in self.snapshots:
            Path(run_dir).mkdir(parents=True,exist_ok=True)
            torch.save(model.state_dict(),Path(run_dir)/f"snapshot_{self.completed_updates}.pt")

    def training_state(self):
        return {"completed_updates":self.completed_updates,"weighted_updates":0,
                "updates_by_phase_and_network":{"sqn":dict(self.counts)},"last_phase":"sqn"}


class PilotSQN(SQNRecommender):
    def __init__(self,*args,snapshots=(),**kwargs):
        self.snapshots=snapshots
        super().__init__(*args,**kwargs)

    def training_setup(self):
        self.train_extra["initial_state_sha256"]=state_digest(self.model)
        step,loader=super().training_setup()
        return CountedSQNStep(step,self.snapshots),loader

    def make_monitor(self):
        return SACMonitor(every=self.monitor_cfg["every"],probe_every=self.monitor_cfg["probe_every"])


class PilotSAC(SACRecommender):
    def training_setup(self):
        self.train_extra["initial_state_sha256"]=state_digest(self.model)
        return super().training_setup()


def _write(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def run(spec,base,device="mps"):
    steps,total=validate_spec(spec)
    base=Path(base)
    data=copy.copy(load_temporal_dataset("val"))
    ref_path=ROOT/"data/processed/runs/temporal/val/SQN/config.json"
    ref_conf=json.loads(ref_path.read_text())
    if ref_conf["train"]["reward"]!=spec["reward"] or ref_conf["train"]["gamma"]!=spec["gamma"]:
        raise ValueError("the existing SQN reference does not match B/gamma")
    tcfg=sqn_train_config(data.cfg,**spec["train"])
    train_users,val_users=samples(data.cfg,tcfg)
    data.eval_user_idx=val_users
    provenance=_provenance(None,device)
    provenance["source_sha256"]["src/report/sac_b_pilot.py"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    expected={"spec":spec,"split_fingerprint":data.split_fingerprint,"provenance":provenance,
              "created_at":datetime.now(timezone.utc).isoformat(),"steps_per_epoch":steps,"total_updates":total,
              "train_users_sha256":hashlib.sha256(train_users.astype(np.int64).tobytes()).hexdigest(),
              "val_users_sha256":hashlib.sha256(val_users.astype(np.int64).tobytes()).hexdigest(),
              "sqn_reference_before":_reference_hashes(data)}
    expected["existing_sqn_configuration"]={k:ref_conf[k] for k in ("arch","train","best","epochs_run","status")}
    if (base/"manifest.json").exists():
        old=json.loads((base/"manifest.json").read_text())
        for k in ("spec","split_fingerprint","train_users_sha256","val_users_sha256","sqn_reference_before"):
            if old[k]!=expected[k]:raise ValueError(f"existing pilot differs: {k}")
        if old["provenance"]["source_sha256"]!=provenance["source_sha256"]:
            raise ValueError("source changed; use a new pilot directory")
    else:
        if base.exists() and any(base.iterdir()):raise ValueError("pilot output is not empty")
        base.mkdir(parents=True,exist_ok=True);_write(base/"manifest.json",expected)
    store=SequenceStore.load(data.cfg,users=val_users)
    jobs=[("SQN_B_control",None)]+[(f"SAC_B_T{n}",n) for n in spec["warmup_updates"]]
    completed=[]
    for name,warm in jobs:
        path=base/name
        if (path/"config.json").exists():
            c=json.loads((path/"config.json").read_text())
            h=json.loads((path/"history.json").read_text())
            if c["status"] not in ("ok","early_stop") or h["training_state"]["completed_updates"]!=total:
                raise ValueError(f"partial/failed run {name}; no exact optimizer resume, use a new pilot directory")
            u,_=load_topk(path)
            if not np.array_equal(u,np.sort(val_users)):raise ValueError("saved cohort differs")
            completed.append(name);print(f"Reusing completed {name}",flush=True);continue
        if path.exists() and any(path.iterdir()):raise ValueError(f"partial run {name}; choose a new output")
        _write(base/"progress.json",{"current":name,"completed":completed,"status":"training"})
        print(f"\n=== {name}: {total} updates, batch {tcfg['batch_size']}, shared selection >= {tcfg['selection_start_update']} ===",flush=True)
        common=dict(train=dict(tcfg),run_dir=path,store=store,device=device,gamma=spec["gamma"],
                    reward=spec["reward"],double_q="swap",next_topk=None,monitor=spec["monitor"],verbose=True)
        rec=(PilotSQN(snapshots=spec["warmup_updates"],**common) if warm is None else
             PilotSAC(warmup_updates=warm,negative_q="allow",td_weight=1.,**common)).fit(data)
        h=rec.history
        finite=all(bool(torch.isfinite(p).all()) for p in rec.model.parameters())
        _write(path/"verification.json",{"finite_selected_parameters":finite})
        if not finite:raise RuntimeError(f"nonfinite selected parameters: {name}")
        if h["status"] not in ("ok","early_stop") or h["training_state"]["completed_updates"]!=total:
            _write(base/"progress.json",{"current":name,"completed":completed,"status":"failed","history_status":h["status"]})
            raise RuntimeError(f"pilot run {name} did not complete its fixed budget")
        if _reference_hashes(data)!=expected["sqn_reference_before"]:raise RuntimeError("original SQN artifacts changed")
        completed.append(name)
        _write(base/"progress.json",{"current":name,"completed":completed,"status":"completed"})
        print(f"Completed {name}: best={h['best']}, trainer_seconds={h['seconds']:.2f}",flush=True)
        del rec;gc.collect()
        if torch.backends.mps.is_available():torch.mps.empty_cache()
    for name,cls in (("SQN_B_existing",SQNRecommender),("SASRec_existing",SASRecRecommender)):
        path=base/name
        if (path/"config.json").exists():continue
        source=ROOT/"data/processed/runs/temporal/val"/("SQN" if name.startswith("SQN") else "SASRec")
        c=json.loads((source/"config.json").read_text())
        if c["split_fingerprint"]!=data.split_fingerprint:raise ValueError("reference fingerprint differs")
        rec=cls.from_run(source,store=store,device=device).fit(data)
        pu,lists=evaluate(rec,data,k=10)
        conf={**c,"users":len(val_users),"users_md5":_md5(val_users),"checkpoint_source":str(source),
              "pilot_role":"context_larger_training_budget"}
        save_run(path,val_users,lists,pu,conf)
        del rec;gc.collect()
        if torch.backends.mps.is_available():torch.mps.empty_cache()
    after=_reference_hashes(data)
    if after!=expected["sqn_reference_before"]:raise RuntimeError("original SQN artifacts changed")
    _write(base/"reference_integrity.json",{"before":expected["sqn_reference_before"],"after":after,
                                          "unchanged":after==expected["sqn_reference_before"]})
    _write(base/"progress.json",{"completed":completed,"status":"complete","scope":"B-only prepilot; F10.9 remains partial"})
    return base


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=ROOT/"config/sac_b_pilot.yaml")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"data/processed/runs/sac_b_pilot/v1")
    ap.add_argument("--device",choices=["cpu","mps","cuda","auto"],default="auto")
    args=ap.parse_args()
    run(yaml.safe_load(args.config.read_text()),args.output_dir,args.device)
