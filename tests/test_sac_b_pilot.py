"""The pilot control must be exactly SQN, and budgets/selection must be comparable."""
import copy
import pytest
import torch
import yaml

from src.data.config import ROOT
from src.models.sqn import SwapStep, DoubleSQN
from src.report.sac_b_pilot import CountedSQNStep, state_digest, validate_spec


def test_pilot_configuration_has_fixed_budget_and_common_post_warmup_selection():
    spec=yaml.safe_load((ROOT/'config/sac_b_pilot.yaml').read_text())
    assert validate_spec(spec)==(128,768)
    for field,value in [('selection_start_update',384),('patience',1)]:
        bad=copy.deepcopy(spec);bad['train'][field]=value
        with pytest.raises(ValueError):validate_spec(bad)
    bad=copy.deepcopy(spec);bad['reward']['discover']=.2
    with pytest.raises(ValueError):validate_spec(bad)


def test_counted_control_keeps_sqn_loss_rng_weights_and_snapshots(tmp_path):
    torch.manual_seed(12)
    a=DoubleSQN(10,max_len=4,d=8,heads=2,layers=1,dropout=.2)
    b=copy.deepcopy(a)
    assert state_digest(a)==state_digest(b)
    sa=SwapStep(.5,seed=5);sb=CountedSQNStep(SwapStep(.5,seed=5),snapshots=[2])
    oa=torch.optim.Adam(a.parameters(),lr=.001);ob=torch.optim.Adam(b.parameters(),lr=.001)
    batch={'seq':torch.randint(10,(3,4)),'target':torch.tensor([0,1,2]),'exclude':torch.zeros(3,10,dtype=torch.bool),
           'next_seq':torch.randint(10,(3,4)),'next_exclude':torch.zeros(3,10,dtype=torch.bool),
           'done':torch.tensor([False,False,True]),'reward':torch.tensor([1.,2.,1.])}
    for _ in range(3):
        rng=torch.get_rng_state();oa.zero_grad(set_to_none=True);la=sa(a,batch);la.backward();oa.step()
        torch.set_rng_state(rng);ob.zero_grad(set_to_none=True);lb=sb(b,batch);lb.backward();ob.step();sb.after_optimizer_step(b,tmp_path)
        assert torch.equal(la,lb) and state_digest(a)==state_digest(b)
    assert sb.training_state()['completed_updates']==3
    assert sb.training_state()['weighted_updates']==0 and (tmp_path/'snapshot_2.pt').exists()
