"""F17: score_lists maps every row of Table 5 to its lists and compares them with the published figures."""
import pandas as pd
import pytest

from src.data.config import load_config
from src.report import paper_results as pr
from src.report import score_lists as sl


def test_every_table_row_has_a_list_directory():
    rows = sl.rows(load_config())
    assert [key for key, *_ in rows] == [key for key, *_ in pr.MODELS]
    paths = {key: path for key, _, path in rows}
    assert paths["rr_sasrec"].name == "lambda_0.05"
    assert paths["rr_sqnb"].name == "lambda_0.1"
    assert paths["rr_wce"].parent.name == "WeightedCE"
    assert len(set(paths.values())) == len(paths)


def _published():
    main = pd.read_csv(sl.GEN / "resultados_principales.csv").set_index("key").loc["sasrec"]
    groups = pd.read_csv(sl.GEN / "resultados_grupos.csv").set_index("key").loc["sasrec"]
    scored = {c: main[c] for c in ("ndcg", "recall", "abs_delta", "delta")}
    for g in sl.GROUPS:
        scored[f"ndcg_{g}"], scored[f"abs_delta_{g}"] = groups[f"ndcg_{g}"], groups[f"abs_delta_{g}"]
    return scored, main, groups


def test_compare_accepts_published_rounding_and_flags_real_differences():
    scored, main, groups = _published()
    assert sl.compare(scored, main, groups) == (0.0, True)
    assert sl.compare({**scored, "ndcg": scored["ndcg"] + 4e-5}, main, groups)[1]
    diff, ok = sl.compare({**scored, "abs_delta_niche": scored["abs_delta_niche"] + 0.01}, main, groups)
    assert not ok and diff == pytest.approx(0.01)
