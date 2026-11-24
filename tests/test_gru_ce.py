import json
import numpy as np
import pytest
import torch
from src.models.gru_ce import GRUCE, GRUCERecommender

def test_gru_padding_order_and_zero_history():
    m=GRUCE(12,max_len=5,d=8,layers=1,dropout=0).eval()
    a=torch.tensor([[-1,-1,2,3,4],[-1,-1,-1,-1,-1]])
    b=torch.tensor([[2,3,4,-1,-1],[-1,-1,-1,-1,-1]])
    assert torch.allclose(m.state(a),m.state(b))
    assert torch.equal(m.state(a)[1],torch.zeros(8))

def test_gru_candidate_scores_and_mask():
    m=GRUCE(12,max_len=5,d=8,dropout=0).eval()
    seq=torch.tensor([[-1,2,3,4,5]])
    state=m.state(seq);cand=torch.tensor([[0,5,11]])
    assert torch.allclose(m.candidate_scores(state,cand),m.item_scores(state).gather(1,cand),atol=1e-6)
    mask=torch.zeros(1,12,dtype=torch.bool);mask[0,5]=True
    assert torch.isneginf(m(seq,mask)[0,5])
    assert 5 not in m.recommend(seq,5,mask)
    torch.nn.functional.cross_entropy(m(seq),torch.tensor([7])).backward()
    assert m.gru.weight_ih_l0.grad.abs().sum()>0

def test_gru_checkpoint_contract(tmp_path):
    (tmp_path/'config.json').write_text(json.dumps({'model':'GRU_CE','arch':{'window':5,'d':8,'layers':1,'dropout':0}}))
    rec=GRUCERecommender.from_run(tmp_path,device='cpu')
    assert rec.arch=={'d':8,'layers':1,'dropout':0}
    assert rec.checkpoint==tmp_path/'model.pt'
    with pytest.raises(ValueError):GRUCERecommender().fit(None)
