"""F16: the consolidated paper tables reproduce the versioned reports (no data/ needed)."""
import numpy as np
import pandas as pd
import pytest

from src.report import paper_results as pr


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    return pr.run(tmp_path_factory.mktemp("generado"))


def test_shared_references_agree_across_reports(result):
    assert result["checks"].ok.all()
    assert (result["checks"].sources == 6).all()


def test_main_table_has_every_model_once_with_known_values(result):
    main = result["main"].set_index("key")
    assert list(main.index) == [k for k, *_ in pr.MODELS]
    assert main.loc["sqnb", "abs_delta"] == pytest.approx(55.677, abs=1e-3)
    assert main.loc["clip", "abs_delta"] == pytest.approx(57.090, abs=1e-3)
    assert main.loc["rr_sqnb", "abs_delta"] == pytest.approx(2.163, abs=1e-3)
    assert main.loc["rr_sqnb", "lam"] == pytest.approx(0.1)


def test_quality_gate_matches_the_reports(result):
    passes = result["passes"]
    assert not passes["gru"] and not passes["itemknn"]
    for key in ("sasrec", "sqnb", "clip", "sym", "gamma0", "wce", "sacb", "sacbias",
                "rr_sasrec", "rr_wce", "rr_sqnb", "rr_sacbias"):
        assert passes[key], key
    # same relative drop as the frontier report for the selected lambda
    sel = pd.read_csv(pr.REPORTS / "reranking_frontier_selection.csv").set_index("model")
    drop = result["main"].set_index("key").loc["rr_sqnb", "drop_pct"] / 100
    assert drop == pytest.approx(sel.loc["SQN", "drop_all"], abs=1e-9)


def test_paired_differences_keep_their_sign_convention(result):
    p = result["paired"]
    row = p[(p.comparison == "SQN-Bias recortada − SQN-B") & (p.scope == "all") & (p.metric == "abs_delta_median")]
    assert row.estimate.iloc[0] == pytest.approx(1.4129, abs=1e-4)
    assert (p.lo <= p.estimate).all() and (p.estimate <= p.hi).all()
    assert not p.duplicated(["comparison", "scope", "metric"]).any()


def test_gamma_contrast_is_paired_with_and_without_reranking(result):
    p = result["paired"]
    sel = p[(p.scope == "all") & (p.metric == "abs_delta_median")].set_index("comparison").estimate
    assert sel["SQN-Bias γ=0 − SQN-Bias recortada"] == pytest.approx(-1.8134, abs=1e-4)
    reranked = sel["SQN-Bias γ=0 + reordenamiento − SQN-Bias recortada + reordenamiento"]
    assert reranked == pytest.approx(-0.0069, abs=1e-4)


def test_groups_table_has_one_row_per_model(result):
    groups = result["groups"]
    assert len(groups) == len(pr.MODELS)
    assert not groups.duplicated("key").any()
    sqnb = groups.set_index("key").loc["sqnb"]
    assert sqnb["abs_delta_all"] == pytest.approx(55.677, abs=1e-3)


def test_ablation_figure_is_drawn_from_the_consolidated_results(result, tmp_path):
    from src.report import paper_figures
    gen = tmp_path / "generado"
    pr.run(gen)
    names = paper_figures.run(gen, tmp_path / "figuras")
    assert names == ["fig_ablaciones.pdf", "fig_ablaciones.png", "fig_frontera.pdf", "fig_frontera.png"]
    # every plotted contrast exists globally in the consolidated table
    p = result["paired"]
    for comp, _ in paper_figures.ROWS:
        assert ((p.comparison == comp) & (p.scope == "all")).any(), comp


def test_outputs_are_written(result, tmp_path):
    out = pr.run(tmp_path)
    for name in ("tabla_principal.tex", "tabla_grupos.tex", "tabla_ablaciones.tex", "cifras.tex", "README.md",
                 "resultados_principales.csv", "comparaciones_pareadas.csv", "resultados_quintiles.csv"):
        assert (tmp_path / name).stat().st_size > 0
    macros = (tmp_path / "cifras.tex").read_text(encoding="utf-8")
    names = [line.split("}")[0] for line in macros.splitlines() if line.startswith(r"\newcommand")]
    assert len(names) == len(set(names))
    assert out["main"] is not None


def test_frontier_figure_marks_the_selected_lambda_of_each_model(tmp_path):
    """fig_frontera draws every model of FRONT_MODELS from the F12.2 frontier, and the chosen λ★ exists."""
    from src.report import paper_figures
    scopes = pd.read_csv(f"{paper_figures.FRONTIER}_scopes.csv")
    sel = pd.read_csv(f"{paper_figures.FRONTIER}_selection.csv").set_index("model")["lambda"]
    assert sel.to_dict() == {"SASRec": 0.05, "SQN": 0.1}
    for model, *_ in paper_figures.FRONT_MODELS:
        on_front = scopes[(scopes.model == model) & (scopes.stratum == "all")]["lambda"]
        assert np.isclose(on_front, sel[model]).sum() == 1
    paper_figures.frontier(tmp_path)
    assert (tmp_path / "fig_frontera.pdf").stat().st_size > 0
