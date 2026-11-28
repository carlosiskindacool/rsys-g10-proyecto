"""Parametrización del evaluador a presupuesto completo (#64): los valores por defecto no cambian."""
import pytest

from src.models.sqn.profile_reward import read_profile_reward
from src.report import sqn_full_reward as m


def test_defaults_reproduce_original_clipped_paths():
    s = m.settings([])
    assert s["case"] == "relative_clipped_15pct"
    assert s["run"] == m.ROOT / "data/processed/runs/f54_full/relative_clipped_15pct"
    assert s["reward"] == m.ROOT / "reports/f54_calibration/rewards/relative_clipped_15pct.yaml"
    assert s["out"] == m.ROOT / "reports/f54_full"
    assert s["evaluation"] == m.ROOT / "data/processed/runs/f54_full/evaluation"
    assert s["pilot"] == m.ROOT / "data/processed/runs/f54"
    assert m._command(s["argv"]) == "python -m src.report.sqn_full_reward"


def test_symmetric_case_gets_its_own_paths():
    argv = ["--case", "symmetric_ratio_15pct", "--run-dir", "data/processed/runs/f64_full/symmetric_ratio_15pct",
            "--out", "reports/f64_full", "--eval-dir", "data/processed/runs/f64_full/evaluation_symmetric_ratio_15pct"]
    s = m.settings(argv)
    assert s["reward"] == m.ROOT / "reports/f54_calibration/rewards/symmetric_ratio_15pct.yaml"
    assert s["run"] == m.ROOT / "data/processed/runs/f64_full/symmetric_ratio_15pct"
    assert s["out"] == m.ROOT / "reports/f64_full"
    assert s["evaluation"].name == "evaluation_symmetric_ratio_15pct"
    assert m._command(s["argv"]).endswith("--eval-dir data/processed/runs/f64_full/evaluation_symmetric_ratio_15pct")


def test_other_case_cannot_overwrite_clipped_report():
    with pytest.raises(SystemExit):
        m.settings(["--case", "symmetric_ratio_15pct"])


@pytest.mark.parametrize("case,title", [("relative_clipped_15pct", "desviación recortada"),
                                        ("symmetric_ratio_15pct", "razón simétrica")])
def test_titles_follow_reward_candidate(case, title):
    assert m.TITLES[read_profile_reward(m.REWARDS / f"{case}.yaml")["candidate"]] == title
