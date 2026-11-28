import numpy as np
import pandas as pd
import pytest
import yaml

from src.data.config import ROOT
from src.rerank.run import lambda_grid
from src.report.reranking_frontier import _replaced, select_lambda


def pts(rows):
    return pd.DataFrame(rows, columns=["lambda", "passes_all", "abs_delta", "ndcg"])


def test_selects_minimum_global_mismatch_among_admissible_points():
    p = pts([(0, True, 55.0, 0.203), (0.01, True, 50.0, 0.201), (0.1, True, 40.0, 0.195), (1, False, 20.0, 0.15)])
    out = select_lambda(p)
    assert out == {"lambda": 0.1, "n_passing": 3, "upper_edge": False}


def test_ties_prefer_higher_ndcg_then_smaller_lambda():
    p = pts([(0, True, 55.0, 0.20), (0.01, True, 40.0, 0.19), (0.03, True, 40.0, 0.195), (0.1, True, 40.0, 0.195)])
    assert select_lambda(p)["lambda"] == 0.03


def test_no_admissible_point_is_declared_not_relaxed():
    p = pts([(0, False, 55.0, 0.18), (0.1, False, 40.0, 0.17)])
    assert select_lambda(p) == {"lambda": None, "n_passing": 0, "upper_edge": False}


def test_upper_edge_selection_is_flagged():
    p = pts([(0, True, 55.0, 0.203), (0.3, True, 45.0, 0.2), (1, True, 40.0, 0.199)])
    assert select_lambda(p) == {"lambda": 1.0, "n_passing": 3, "upper_edge": True}


def test_nan_mismatch_is_never_selected():
    p = pts([(0, True, 55.0, 0.2), (0.1, True, np.nan, 0.21)])
    assert select_lambda(p)["lambda"] == 0.0


def test_lambda_grid_modes_and_validation():
    assert lambda_grid({"smoke_lambdas": [0.0, 0.1]}) == ([0.0, 0.1], "smoke")
    assert lambda_grid({"smoke_lambdas": [0.1], "lambdas": [0, 0.5]}) == ([0.0, 0.5], "frontier")
    for bad in ([0.1, 0.2], [0, 0.1, 0.1], [0, -0.1], [0, float("inf")], []):
        with pytest.raises(ValueError):
            lambda_grid({"lambdas": bad})


def test_committed_frontier_config_is_the_agreed_grid():
    settings = yaml.safe_load((ROOT / "config/rerank_frontier.yaml").read_text())
    grid, mode = lambda_grid(settings)
    assert mode == "frontier" and grid == [0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3, 1]
    smoke = yaml.safe_load((ROOT / "config/rerank.yaml").read_text())
    assert lambda_grid(smoke) == ([0.0, 0.1], "smoke")
    assert settings["frontier"]["reference_run"] == "SASRec_eval"


def test_adding_models_keeps_runs_valid_but_grid_changes_do_not():
    from src.report.reranking_frontier import _rerank_params
    a = {"lambdas": [0, 0.1], "n_candidates": 100, "frontier": {"models": ["SASRec"]}}
    b = {"lambdas": [0, 0.1], "n_candidates": 100, "frontier": {"models": ["SASRec", "SAC"]}}
    c = {"lambdas": [0, 0.2], "n_candidates": 100, "frontier": {"models": ["SASRec"]}}
    assert _rerank_params(a) == _rerank_params(b) != _rerank_params(c)


def test_replaced_counts_set_differences_not_order():
    base = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
    recs = np.array([[4, 3, 2, 1], [5, 9, 7, 10]])
    assert _replaced(recs, base).tolist() == [0, 2]
