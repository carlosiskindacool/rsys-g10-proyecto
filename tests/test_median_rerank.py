from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from src.rerank.core import normalize_scores, optimize_median, top_candidates
from src.rerank.adapter import candidate_pools, rerank_pools
from src.models.sequential.sasrec import SASRec
from src.models.sqn.model import DoubleSQN


@pytest.mark.parametrize("k",[2,4,6,10])
def test_matches_exhaustive_sets_with_population_and_score_ties(k):
    rng=np.random.default_rng(42+k)
    n=k+3
    for _ in range(30):
        ids=rng.permutation(np.arange(n)*3)
        pop=rng.integers(0,12,n).astype(float)
        raw=rng.integers(-2,4,n).astype(float)
        q=normalize_scores(raw);m=float(rng.integers(1,12));lam=float(rng.uniform(0,2))
        result=optimize_median(ids,q,pop,m,k,lam)
        def objective(pos):return q[list(pos)].sum()-lam*abs(np.median(pop[list(pos)])-m)/m
        expected=max(objective(c) for c in combinations(range(n),k))
        assert result.objective==pytest.approx(expected,rel=1e-12,abs=1e-12)
        assert len(result.items)==k and len(np.unique(result.items))==k
        assert result.objective>=result.baseline_objective-1e-12


def test_zero_penalty_reproduces_base_and_does_not_mutate_inputs():
    ids=np.array([8,5,3,1,9,2]);q=np.array([.2,.1,.2,.1,.2,.2]);p=np.arange(6.)
    before=[x.copy() for x in [ids,q,p]]
    out=optimize_median(ids,q,p,3,k=4,penalty=0)
    assert out.items.tolist()==[2,3,8,9] and np.array_equal(out.items,out.baseline)
    assert all(np.array_equal(a,b) for a,b in zip([ids,q,p],before))


@pytest.mark.parametrize("m",[0,-1,np.nan,np.inf])
def test_invalid_train_median_returns_explicit_base_fallback(m):
    out=optimize_median(np.arange(6),np.arange(6.),np.arange(6.),m,k=4)
    assert out.status=="invalid_history_median" and np.array_equal(out.items,out.baseline)
    assert np.isnan(out.delta_percent)


def test_insufficient_pool_is_explicit_and_fixed_k_adapter_refuses_padding():
    ids=np.arange(3);raw=np.arange(3.)
    out=optimize_median(ids,raw,raw,1,k=4)
    assert out.status=="insufficient_candidates" and len(out.items)==3
    with pytest.raises(ValueError,match="fewer than k"):
        rerank_pools([(ids,raw)],raw,[1],k=4)


def test_softmax_and_deterministic_catalog_boundary_ties():
    q=normalize_scores(np.array([1000.,1000.,-1000.]))
    assert np.allclose(q,[.5,.5,0.]) and q.sum()==1
    ids,raw=top_candidates(np.array([-np.inf,2,2,2,1]),2)
    assert ids.tolist()==[1,2] and raw.tolist()==[2,2]


@pytest.mark.parametrize("bad",["duplicate","negative_pop","nan_score","odd_k","negative_lambda"])
def test_rejects_invalid_optimizer_inputs(bad):
    ids=np.arange(6);q=np.arange(6,dtype=float);pop=np.arange(6,dtype=float);k=4;lam=.1
    if bad=="duplicate":ids[0]=1
    if bad=="negative_pop":pop[0]=-1
    if bad=="nan_score":q[0]=np.nan
    if bad=="odd_k":k=3
    if bad=="negative_lambda":lam=-1
    with pytest.raises(ValueError):optimize_median(ids,q,pop,2,k,lam)


def _wrapper(model):
    history=sp.csr_matrix((np.ones(4),([0,0,1,1],[1,2,1,2])),shape=(2,14))
    store=SimpleNamespace(eval_windows=lambda users,cut,w:np.tile(np.array([-1,1,2]),(len(users),1)))
    return SimpleNamespace(model=model,store=store,train_csr=history,cut="val",window=3,device="cpu")


@pytest.mark.parametrize("cls",[SASRec,DoubleSQN])
def test_sequence_adapter_uses_supervised_forward_and_restores_training_mode(cls):
    torch.manual_seed(4);model=cls(14,max_len=3,d=8,heads=2,layers=1,dropout=0.)
    wrapper=_wrapper(model);users=np.array([0,1]);before=candidate_pools(wrapper,users,8)
    assert model.training
    if cls is DoubleSQN:
        torch.nn.init.constant_(model.a.q_head.weight,1e6)
        torch.nn.init.constant_(model.a.q_head.bias,1e6)
    again=candidate_pools(wrapper,users,8)
    for (ids,raw),(ids2,raw2) in zip(before,again):
        assert not set(ids)&{1,2}
        assert np.array_equal(ids,ids2) and np.array_equal(raw,raw2)
    pop=np.arange(14.)+1
    recs,results=rerank_pools(before,pop,[5.,5.],k=4,penalty=0)
    assert np.array_equal(recs,np.stack([x[0][:4] for x in before]))


def test_custom_catalog_provider_and_seen_validation():
    provider=SimpleNamespace(score_catalog_batch=lambda users:np.tile(np.arange(14.),(len(users),1)))
    pools=candidate_pools(provider,[0,1],6)
    assert pools[0][0].tolist()==[13,12,11,10,9,8]
    provider.train_csr=sp.csr_matrix(([1],([0],[1])),shape=(2,14))
    with pytest.raises(ValueError,match="seen"):
        candidate_pools(provider,[0],6)


def test_all_popularity_and_score_ties_prefer_the_base():
    ids=np.array([7,2,8,4,1,6,0,5,3,9,11,10])
    q=normalize_scores(np.zeros(len(ids)))
    result=optimize_median(ids,q,np.ones(len(ids))*3,3,k=10,penalty=.7)
    assert result.items.tolist()==list(range(10))
    assert np.array_equal(result.items,result.baseline)


def test_candidate_snapshot_roundtrip_rejects_wrong_cut_and_changed_scores(tmp_path):
    import json
    import pandas as pd
    from src.rerank.run import freeze_snapshot,load_snapshot,sha256
    data=SimpleNamespace(cut='val',split_fingerprint='toy',
                         items=pd.DataFrame({'item_idx':np.arange(6),'popularity':np.arange(6.)}),
                         history_csr=sp.csr_matrix((2,6)))
    users=np.array([0,1]);pools=[(np.array([5,4,3]),np.array([3.,2.,1.]))]*2
    meta={'cut':'val','split_fingerprint':'toy','model':'toy','n_candidates':3,'k':2}
    freeze_snapshot(tmp_path,users,pools,data,meta)
    got,again,_=load_snapshot(tmp_path,data)
    assert np.array_equal(got,users)
    assert all(np.array_equal(a,b) for pair,pair2 in zip(pools,again) for a,b in zip(pair,pair2))
    data.cut='test'
    with pytest.raises(ValueError,match='fingerprint'):load_snapshot(tmp_path,data)
    data.cut='val'
    df=pd.read_parquet(tmp_path/'candidates.parquet');df.loc[0,'q']=.01
    df.to_parquet(tmp_path/'candidates.parquet',index=False)
    meta['candidates_sha256']=sha256(tmp_path/'candidates.parquet')
    (tmp_path/'candidate_config.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError,match='conditional softmax'):load_snapshot(tmp_path,data)



def test_extreme_finite_logits_preserve_raw_order_on_softmax_underflow():
    ids=np.array([5,4,3,2,1,0])
    raw=np.array([1000.,-1000.,-1001.,-1002.,-1003.,-1004.])
    q=normalize_scores(raw)
    assert np.count_nonzero(q)==1
    recs,results=rerank_pools([(ids,raw)],np.ones(6)*3,[3.],k=4,penalty=0)
    assert recs[0].tolist()==[5,4,3,2]
    assert results[0].baseline.tolist()==[5,4,3,2]
    optimized=optimize_median(ids,q,np.ones(6)*3,3.,k=4,penalty=.1,ranking_scores=raw)
    assert optimized.items.tolist()==[5,4,3,2]
    assert np.array_equal(optimized.items,optimized.baseline)
