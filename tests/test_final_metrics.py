"""ADR-010: hand-computed metrics, fixed cohorts, ratio bootstrap and saved-list integration."""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.data.config import load_config
from src.eval.final import ABS_LABEL, FinalScorer, aggregate_final, history_strata, quality_gate
from src.eval.final_statistics import bootstrap_final
from src.eval.persist import load_topk, save_run, score_lists
from src.eval.runner import aggregate, evaluate
from src.report.final_metrics import run
from src.report.stratified import stratify


@pytest.fixture
def toy():
    cfg = load_config()
    groups = np.array(["unseen", "tail", "tail", "tail", "middle", "middle", "middle", "middle",
                       "head", "head", "head", "head"])
    items = pd.DataFrame({"item_idx": np.arange(12), "popularity": np.arange(12) * 10., "item_group": groups})
    rows, cols = [0,0,1,1,2,3,3], [1,9,2,8,0,4,6]
    train = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(5,12))
    prof = pd.DataFrame({"user_idx": np.arange(5), "n_items": [2,2,1,2,0],
                         "user_group": ["niche","middle","mainstream","niche","mainstream"]})
    relevant = pd.DataFrame({"user_idx": [0,0,1,3,3,4,4], "item_idx": [5,8,7,7,10,1,7]})
    data = SimpleNamespace(cfg=cfg, cut="val", split_fingerprint="toy", users=pd.DataFrame({"user_idx":range(5)}),
                           items=items, user_profiles=prof, train_csr=train, history_csr=train, test=relevant,
                           eval_user_idx=np.arange(5))
    recs = np.array([[2,3,5,7], [3,5,7,9], [1,2,3,4], [1,2,3,5], [1,3,5,7]])
    return data,recs


def test_absolute_is_taken_before_aggregation_and_new_suite_has_no_exposure(toy):
    data,recs=toy
    frame=FinalScorer(data).score(recs,np.arange(5))
    pair=frame.iloc[:2]
    assert np.allclose(pair.delta_median,[-20,20])
    result=aggregate(pair,k=4)
    assert result["Median %ΔMedian"]==0
    assert result[ABS_LABEL]==20
    assert not {"arp","aplt","coverage","gini"} & set(frame)
    assert not any(x.startswith(("ARP","APLT","Coverage","Gini")) for x in result)
    with pytest.raises(ValueError, match="suite"):
        aggregate(pair,k=4,suite="typo")


def test_region_ndcg_keeps_full_list_positions_and_empty_regions_are_undefined(toy):
    data,recs=toy
    df=FinalScorer(data).score(recs,np.arange(5))
    # User 0's single middle relevant is rank 3, not rank 1 of a compacted regional list.
    assert df.loc[0,"ndcg_middle"]==pytest.approx(1/np.log2(4))
    assert df.loc[0,"relevant_middle"]==1 and df.loc[0,"hits_middle"]==1
    assert np.isnan(df.loc[1,"ndcg_head"])
    assert np.isnan(df.loc[2,"ndcg"]) and np.isnan(df.loc[2,"recall"])
    assert df.loc[3,"ndcg"]==0  # relevant items exist but none are recovered
    assert np.isnan(df.loc[2,"delta_median"]) and np.isnan(df.loc[4,"delta_median"])
    assert aggregate_final(df,4)["ΔMedian indefinido"]==2


def test_region_recall_is_ratio_of_totals_not_mean_of_individual_recalls(toy):
    data,recs=toy;df=FinalScorer(data).score(recs,np.arange(5)).iloc[:2].copy()
    df["hits_tail"]=[1,0];df["relevant_tail"]=[1,9]
    assert aggregate_final(df,4)["Recall micro@4 tail"]==pytest.approx(.1)
    stats=bootstrap_final(df,n_boot=100,metrics=["recall_micro_tail"])
    assert stats.estimate.iloc[0]==pytest.approx(.1)
    assert stats["stat"].iloc[0]=="ratio"


def test_train_reference_is_fixed_when_test_context_contains_more_items(toy):
    data,recs=toy;scorer=FinalScorer(data);before=scorer.score(recs,np.arange(5))
    other=deepcopy(data);other.cut="test";other.history_csr=data.train_csr.tolil()
    other.history_csr[0,11]=1  # more popular past item, never recommended
    other.history_csr=other.history_csr.tocsr()
    after=FinalScorer(other).score(recs,np.arange(5))
    assert np.allclose(before.hist_med,after.hist_med,equal_nan=True)
    assert np.allclose(before.delta_median,after.delta_median,equal_nan=True)


def test_unseen_participates_in_list_median_but_is_not_tail(toy):
    data,recs=toy;recs=recs.copy();recs[0]=[0,2,3,5]
    data.test=pd.concat([data.test,pd.DataFrame({"user_idx":[0],"item_idx":[0]})],ignore_index=True)
    df=FinalScorer(data).score(recs,np.arange(5))
    assert df.loc[0,"rec_med"]==25
    assert df.loc[0,"hits_unseen"]==1 and df.loc[0,"relevant_unseen"]==1
    assert df.loc[0,"hits_tail"]==0 and df.loc[0,"relevant_tail"]==0


def test_history_quintiles_are_invariant_to_model_cohort_and_input_order(toy):
    data,_=toy;p=data.user_profiles
    full=history_strata(p).set_index("user_idx")
    small=pd.DataFrame({"user_idx":[3,0],"ndcg":[0.,1.]})
    bins=stratify(small,p).set_index("user_idx")
    assert bins.hist_q.equals(full.loc[[3,0],"hist_q"])
    shuffled=history_strata(p.sample(frac=1,random_state=2)).set_index("user_idx")
    assert full.sort_index().hist_q.equals(shuffled.sort_index().hist_q)


@pytest.mark.parametrize("bad",["duplicate","seen","negative","short","unknown","noninteger"])
def test_invalid_lists_are_rejected_instead_of_silently_scored(toy,bad):
    data,recs=toy;recs=recs.copy()
    if bad=="duplicate":recs[0,0]=recs[0,1]
    if bad=="seen":recs[0,0]=1
    if bad=="negative":recs[0,0]=-1
    if bad=="unknown":recs[0,0]=12
    if bad=="short":recs=recs[:,:3]
    if bad=="noninteger":recs=recs.astype(float)
    with pytest.raises(ValueError):FinalScorer(data).score(recs,np.arange(5),k=4)


def test_runner_and_saved_scoring_use_identical_configured_final_suite(toy):
    data,recs=toy
    class Model:
        name="toy"
        def recommend_batch(self,users,k,exclude_seen):return recs[users,:k]
    pu,got=evaluate(Model(),data,k=4,batch=2)
    pd.testing.assert_frame_equal(pu,score_lists(got,data.eval_user_idx,data,k=4))
    assert "abs_delta_median" in pu and "arp" not in pu
    legacy,_=evaluate(Model(),data,k=4,suite="legacy")
    assert np.allclose(legacy.delta_median,pu.delta_median,equal_nan=True)


def test_paired_bootstrap_matches_rows_and_uses_difference_of_medians(toy):
    data,recs=toy;a=FinalScorer(data).score(recs,np.arange(5)).iloc[:3].copy()
    a["delta_median"]=[0,10,20];a["abs_delta_median"]=[0,10,20]
    b=a.copy();b["delta_median"]=[30,0,10];b["abs_delta_median"]=[30,0,10]
    out=bootstrap_final(a,b.sample(frac=1,random_state=1),n_boot=50,metrics=["abs_delta_median"])
    assert out.estimate.iloc[0]==0  # median(B)-median(A), not median(B-A)=-10
    zero=bootstrap_final(a,a,n_boot=50)
    finite=zero.estimate.notna()
    assert (zero.loc[finite,"estimate"]==0).all()
    assert (zero.loc[finite,["lo","hi"]]==0).all().all()
    with pytest.raises(ValueError,match="cohorts"):bootstrap_final(a,b.iloc[:2],n_boot=10)
    b.loc[0,"relevant_tail"]+=1
    with pytest.raises(ValueError,match="relevant counts"):bootstrap_final(a,b,n_boot=10)


def test_bootstrap_zero_denominators_remain_undefined_and_are_counted(toy):
    data,recs=toy;df=FinalScorer(data).score(recs,np.arange(5))
    df["hits_tail"]=0;df["relevant_tail"]=0
    row=bootstrap_final(df,n_boot=20,metrics=["recall_micro_tail"]).iloc[0]
    assert np.isnan(row.estimate) and np.isnan(row.lo)
    assert row.n_boot_valid==0 and row.n_boot_undefined==20


def test_quality_gate_checks_each_group_and_uses_relative_drop():
    a=pd.DataFrame({"user_idx":range(6),"user_group":["niche","middle","mainstream"]*2,"ndcg":.2})
    b=a.copy();b["ndcg"]=.192
    assert quality_gate(a,b).passes.all()
    b.loc[b.user_group=="niche","ndcg"]=.188
    check=quality_gate(a,b).set_index("group")
    assert check.loc["all","passes"] and not check.loc["niche","passes"]
    a.loc[a.user_group=="middle","ndcg"]=0
    assert not quality_gate(a,b).set_index("group").loc["middle","passes"]


def test_report_discovers_future_models_and_preserves_original_runs(toy,tmp_path):
    data,recs=toy;cfg=deepcopy(data.cfg);cfg["evaluation"]["k"]=4
    cfg["paths"]["processed"]=str(tmp_path/"processed")
    data.cfg=cfg
    base=tmp_path/"processed/runs/temporal/val"
    scored=FinalScorer(data).score(recs,np.arange(5))
    for name in ["SASRec_eval","FutureModel"]:
        save_run(base/name,np.arange(5),recs,scored,{"cut":"val","k":4,"model":"SASRec" if name=="SASRec_eval" else name,"split_fingerprint":"toy"})
    save_run(base/"pilot",np.arange(2),recs[:2],scored.iloc[:2],{"cut":"val","k":4,"model":"pilot","split_fingerprint":"toy"})
    original=(base/"FutureModel/per_user.parquet").read_bytes()
    out=run(cfg,cut="val",n_boot=10,data=data,report_dir=tmp_path/"reports")
    assert set(out["estimates"].model)=={"SASRec","FutureModel"}
    assert {"global","group","group_history"}==set(out["estimates"].scope)
    assert (base/"FutureModel/per_user.parquet").read_bytes()==original
    assert out["manifest"]["omitted"][0]["run"]=="pilot"
    assert out["comparisons"].estimate.dropna().eq(0).all()
    text=out["report"].read_text()
    assert all(word not in text for word in ["ARP@","APLT@","Gini@","Coverage@"])
    with pytest.raises(ValueError,match="fixed evaluation cohort"):
        run(cfg,n_boot=10,data=data,models=["pilot"],report_dir=tmp_path/"reports")


def test_saved_lists_require_complete_consecutive_ranks(tmp_path):
    pd.DataFrame({"user_idx":[0,0,1],"rank":[1,2,1],"item_idx":[2,3,4]}).to_parquet(tmp_path/"topk.parquet")
    with pytest.raises(ValueError,match="consecutive ranks"):load_topk(tmp_path)


def test_reranked_configurations_are_rescored_at_the_selected_lambda(toy, tmp_path):
    data, recs = toy; cfg = deepcopy(data.cfg); cfg["evaluation"]["k"] = 4
    cfg["paths"]["processed"] = str(tmp_path / "processed"); cfg["paths"]["reports"] = str(tmp_path / "rep")
    data.cfg = cfg
    scorer = FinalScorer(data)
    save_run(tmp_path / "processed/runs/temporal/val/SASRec_eval", np.arange(5), recs, scorer.score(recs, np.arange(5)),
             {"cut": "val", "k": 4, "model": "SASRec", "split_fingerprint": "toy"})
    reranked = recs[:, ::-1].copy()
    run_dir = tmp_path / "processed/runs/rerank_frontier/val/SASRec"
    for lam, lists in ((0.0, recs), (0.05, reranked)):
        save_run(run_dir / f"lambda_{lam:g}", np.arange(5), lists, scorer.score(lists, np.arange(5)),
                 {"cut": "val", "k": 4, "model": f"SASRec+median_lambda{lam:g}", "split_fingerprint": "toy",
                  "candidate_config": {"checkpoint_sha256": "abc"}})
    rep = tmp_path / "rep"; rep.mkdir()
    sources = {"SASRec": {"run": "data/processed/runs/rerank_frontier/val/SASRec", "checkpoint_sha256": "abc"},
               "SQN": {"run": "data/processed/runs/rerank_frontier/val/SQN", "checkpoint_sha256": "def"}}
    (rep / "frontier.json").write_text(json.dumps({"cut": "val", "sources": sources}))
    pd.DataFrame({"model": ["SASRec", "SQN"], "lambda": [0.05, 0.1]}).to_csv(rep / "frontier_selection.csv", index=False)

    out = run(cfg, n_boot=10, data=data, report_dir=tmp_path / "out", frontiers=("frontier",))
    est = out["estimates"].set_index(["model", "stratum"])
    assert est.loc[("SASRec_rerank", "all"), "nDCG@4"] == pytest.approx(
        aggregate_final(scorer.score(reranked, np.arange(5)), 4)["nDCG@4"])
    assert out["manifest"]["sources"]["SASRec_rerank"]["rerank"]["lambda"] == 0.05
    assert "SASRec_rerank" in set(out["quality_checks"].model)            # gate frente a SASRec
    assert [o["run"] for o in out["manifest"]["omitted"]] == ["SQN_rerank"]  # lists not on disk
    assert "## Configuraciones de re-ranking" in out["report"].read_text()
    with pytest.raises(ValueError, match="requested re-ranked lists not found"):
        run(cfg, n_boot=10, data=data, report_dir=tmp_path / "out", frontiers=("frontier",), models=["SQN_rerank"])

    sources["SASRec"]["checkpoint_sha256"] = "other"
    (rep / "frontier.json").write_text(json.dumps({"cut": "val", "sources": sources}))
    with pytest.raises(ValueError, match="another checkpoint"):
        run(cfg, n_boot=10, data=data, report_dir=tmp_path / "out", frontiers=("frontier",))
