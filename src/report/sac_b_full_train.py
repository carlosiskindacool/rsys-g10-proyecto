"""Full SAC-B training with observational live telemetry and preserved SQN reference.

python -m src.report.sac_b_full_train --device mps
No optimizer/loss changes; progress is written after completed optimizer updates.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import torch

from ..data.config import ROOT
from ..data.loader import load_temporal_dataset
from ..models.sac import SACRecommender, load_sac_config, sac_train_config
from ..models.sac.train import _empty_output, _provenance, _reference_hashes
from ..models.sequential.train import samples, _md5


def atomic_json(path,value):
    def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):return [clean(v) for v in x]
        return None if isinstance(x,float) and not math.isfinite(x) else x
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+"\n");tmp.replace(path)


class Progress:
    def __init__(self,path):
        self.path=Path(path);self.started=time.time()
        self.data={"status":"preparing","pid":os.getpid(),"started_at":datetime.now(timezone.utc).isoformat(),
                   "validation_rounded_from_stdout":[]}

    def write(self,**fields):
        self.data.update(fields)
        self.data.update(updated_at=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.time()-self.started)
        atomic_json(self.path,self.data)

    def line(self,line):
        found=re.search(r"época (\d+): val nDCG@10 ([0-9.eE+-]+)\s+Recall@10 ([0-9.eE+-]+)",line)
        if found:
            self.data["validation_rounded_from_stdout"].append(
                {"epoch":int(found[1]),"ndcg":float(found[2]),"recall":float(found[3])})
            self.write()


class Tee:
    def __init__(self,stream,file,progress):self.stream,self.file,self.progress,self.pending=stream,file,progress,""
    def write(self,value):
        self.stream.write(value);self.file.write(value);self.file.flush()
        self.pending+=value
        while "\n" in self.pending:
            line,self.pending=self.pending.split("\n",1);self.progress.line(line)
        return len(value)
    def flush(self):self.stream.flush();self.file.flush()
    def __getattr__(self,name):return getattr(self.stream,name)


class ObservedStep:
    def __init__(self,inner,callback,every=200):self.inner,self.callback,self.every=inner,callback,every
    def __getattr__(self,name):return getattr(self.inner,name)
    def __call__(self,model,batch):return self.inner(model,batch)
    def after_optimizer_step(self,model,run_dir=None):
        self.inner.after_optimizer_step(model,run_dir)
        n=self.inner.completed_updates
        if n%self.every==0 or n==self.inner.warmup_updates:self.callback(self.inner)


class LiveSAC(SACRecommender):
    def __init__(self,*args,progress,**kwargs):
        self.progress=progress;self.live_monitor=None
        super().__init__(*args,**kwargs)
    def training_setup(self):
        step,loader=super().training_setup()
        return ObservedStep(step,self.observe),loader
    def make_monitor(self):
        self.live_monitor=super().make_monitor();return self.live_monitor
    def observe(self,step):
        m=self.live_monitor
        latest=(m.window[-1] if m.window else m.records[-1]) if m else {}
        self.progress.write(status="training",training_state=step.training_state(),latest_batch=latest,
                            latest_window=m.records[-1] if m and m.records else None,
                            latest_probe=m.probes[-1] if m and m.probes else None)


def run(config,run_dir,record_dir,device="mps"):
    run_dir,record_dir=Path(run_dir),Path(record_dir)
    _empty_output(run_dir)
    if record_dir.exists() and any(record_dir.iterdir()):raise ValueError("record directory is not empty")
    record_dir.mkdir(parents=True,exist_ok=True)
    progress=Progress(record_dir/"live.json");progress.write()
    spec=load_sac_config(config);data=load_temporal_dataset("val")
    t=sac_train_config(data.cfg,spec)
    source=ROOT/"data/processed/runs/temporal/val/SQN"
    ref=json.loads((source/"config.json").read_text())
    rec=LiveSAC(train=t,run_dir=run_dir,device=device,gamma=.5,monitor=spec["monitor"],
                verbose=True,progress=progress,**spec["sac"])
    if rec.warmup_updates!=384 or rec.reward!={"discover":1.,"relisten":2.}:raise ValueError("this run fixes B/T384")
    if {**rec.arch,"window":rec.window}!={k:v for k,v in ref["arch"].items() if k!="n_items"}:
        raise ValueError("SAC/SQN reference architectures differ")
    for key in ("n_train_users","n_val_users","batch_size","max_epochs","patience","lr","seed"):
        if rec.train[key]!=ref["train"][key]:raise ValueError(f"training mismatch: {key}")
    u,v=samples(data.cfg,t)
    if _md5(u)!=ref["train"]["train_users_md5"] or _md5(v)!=ref["users_md5"]:
        raise ValueError("training/validation selection cohorts differ")
    before=_reference_hashes(data)
    prov=_provenance(None,device)
    import hashlib
    prov["source_sha256"]["src/report/sac_b_full_train.py"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest={"spec":spec,"gamma":.5,"split_fingerprint":data.split_fingerprint,"reference_before":before,
              "run_dir":str(run_dir),"provenance":prov,"scope":"SAC-B full training, F10.9 partial"}
    atomic_json(record_dir/"manifest.json",manifest)
    old_stdout=sys.stdout
    try:
        with (record_dir/"training.log").open("w",buffering=1) as log:
            sys.stdout=Tee(old_stdout,log,progress)
            print(f"Full SAC-B: run={run_dir}, telemetry={record_dir/'live.json'}",flush=True)
            rec.fit(data)
    except BaseException as exc:
        progress.write(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:sys.stdout=old_stdout
    after=_reference_hashes(data)
    integrity={"before":before,"after":after,"unchanged":before==after}
    atomic_json(run_dir/"provenance.json",prov);atomic_json(run_dir/"sqn_reference_integrity.json",integrity)
    if not integrity["unchanged"]:raise RuntimeError("original SQN artifacts changed")
    history=rec.history
    progress.write(status=history["status"],training_state=history["training_state"],best=history.get("best"),
                   validation_exact=history["epochs"],training_complete=True)
    if history["status"] not in ("ok","early_stop") or not history.get("best"):
        raise RuntimeError("training did not produce a valid SAC checkpoint")
    print(f"Training complete: {history['status']}; best={history['best']}",flush=True)
    return run_dir


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,default=ROOT/"config/sac_b_candidate.yaml")
    ap.add_argument("--run-dir",type=Path,default=ROOT/"data/processed/runs/temporal/val/SAC_B_T384_seed42")
    ap.add_argument("--record-dir",type=Path,default=ROOT/"data/processed/runs/sac_b_full/T384_seed42")
    ap.add_argument("--device",choices=["cpu","mps","cuda"],default="mps")
    a=ap.parse_args();run(a.config,a.run_dir,a.record_dir,a.device)
