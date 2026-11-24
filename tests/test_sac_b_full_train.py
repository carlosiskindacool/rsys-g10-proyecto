import copy
import io
import json

import torch

from src.models.sac import SACStep
from src.models.sqn import DoubleSQN
from src.report.sac_b_full_train import ObservedStep, Progress, Tee


def test_live_observer_runs_after_commit_without_changing_sac_weights():
    torch.manual_seed(11)
    a=DoubleSQN(10,max_len=4,d=8,heads=2,layers=1,dropout=.2);b=copy.deepcopy(a)
    first=SACStep(.5,1,seed=7);events=[]
    second=ObservedStep(SACStep(.5,1,seed=7),lambda x:events.append(x.training_state()),every=1)
    oa=torch.optim.Adam(a.parameters(),lr=.001);ob=torch.optim.Adam(b.parameters(),lr=.001)
    batch={'seq':torch.randint(10,(3,4)),'target':torch.tensor([0,1,2]),'exclude':torch.zeros(3,10,dtype=torch.bool),
           'next_seq':torch.randint(10,(3,4)),'next_exclude':torch.zeros(3,10,dtype=torch.bool),
           'done':torch.tensor([False,False,True]),'reward':torch.tensor([1.,2.,1.])}
    for i in range(3):
        rng=torch.get_rng_state();oa.zero_grad(set_to_none=True);la=first(a,batch);la.backward();oa.step();first.after_optimizer_step(a)
        torch.set_rng_state(rng);ob.zero_grad(set_to_none=True);lb=second(b,batch);lb.backward();ob.step();second.after_optimizer_step(b)
        assert torch.equal(la,lb) and all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
        assert events[-1]['completed_updates']==i+1


def test_live_validation_is_explicitly_rounded_and_json_is_atomic(tmp_path):
    p=Progress(tmp_path/'live.json');out,log=io.StringIO(),io.StringIO();t=Tee(out,log,p)
    t.write('    época 0: val nDCG@10 0.1234  ');t.write('Recall@10 0.0500\n');t.flush()
    assert out.getvalue()==log.getvalue()
    d=json.loads((tmp_path/'live.json').read_text())
    assert d['validation_rounded_from_stdout']==[{'epoch':0,'ndcg':.1234,'recall':.05}]
    p.write(optional_stat=float('nan'))
    assert json.loads((tmp_path/'live.json').read_text())['optional_stat'] is None
    assert not (tmp_path/'live.json.tmp').exists()
