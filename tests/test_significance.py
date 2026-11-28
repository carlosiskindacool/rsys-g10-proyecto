"""F4.4: bootstrap pareado y Wilcoxon contra casos con diferencia conocida."""
import numpy as np
import pandas as pd
import pytest

from src.eval.significance import compare, paired_bootstrap, paired_values, wilcoxon_test


def test_diferencia_constante_se_recupera_exacta():
    # B = A + 0,1 en TODOS los usuarios: cualquier remuestreo da 0,1, así que el IC es [0,1; 0,1]
    a = np.array([0.0, 0.2, 0.5, 0.9, 0.3])
    r = paired_bootstrap(a, a + 0.1, "mean", n_boot=200)
    assert r["estimate"] == pytest.approx(0.1)
    assert r["lo"] == pytest.approx(0.1) and r["hi"] == pytest.approx(0.1)
    assert r["excludes_zero"]


def test_modelos_identicos_diferencia_nula():
    a = np.array([0.1, 0.4, 0.0, 0.7])
    r = paired_bootstrap(a, a.copy(), "mean", n_boot=200)
    assert r["estimate"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0
    assert not r["excludes_zero"]
    assert wilcoxon_test(a, a.copy()) == {"p_value": 1.0, "n_nonzero": 0}


def test_mediana_es_diferencia_de_medianas_no_mediana_de_diferencias():
    # median(A) = 10, median(B) = 10 -> diferencia 0
    # diferencias por usuario = [30, -10, -10] -> su mediana sería -10 (lo que NO se reporta)
    a, b = np.array([0.0, 10.0, 20.0]), np.array([30.0, 0.0, 10.0])
    assert paired_bootstrap(a, b, "median", n_boot=100)["estimate"] == pytest.approx(0.0)
    assert paired_bootstrap(a, b, "mean", n_boot=100)["estimate"] == pytest.approx(10 / 3)


def test_diferencia_real_con_ruido_se_detecta():
    rng = np.random.default_rng(1)
    a = rng.uniform(0, 1, 5000)
    b = a + 0.05 + rng.normal(0, 0.1, 5000)          # mejora real de 0,05 por usuario, con ruido
    r = paired_bootstrap(a, b, "mean", n_boot=300)
    assert r["excludes_zero"] and r["lo"] < 0.05 < r["hi"]
    assert wilcoxon_test(a, b)["p_value"] < 1e-6


def test_sin_diferencia_real_el_ic_contiene_cero():
    rng = np.random.default_rng(2)
    a = rng.uniform(0, 1, 5000)
    z = rng.normal(0, 0.1, 2500)
    b = a + np.concatenate([z, -z])                  # ruido simétrico: la diferencia media es exactamente 0
    r = paired_bootstrap(a, b, "mean", n_boot=300)
    assert r["estimate"] == pytest.approx(0.0, abs=1e-12)
    assert r["lo"] < 0 < r["hi"] and not r["excludes_zero"]
    assert wilcoxon_test(a, b)["p_value"] > 0.05


def test_misma_semilla_mismo_intervalo():
    rng = np.random.default_rng(3)
    a, b = rng.uniform(size=300), rng.uniform(size=300)
    r1, r2 = paired_bootstrap(a, b, seed=7, n_boot=100), paired_bootstrap(a, b, seed=7, n_boot=100)
    assert (r1["lo"], r1["hi"]) == (r2["lo"], r2["hi"])


def test_largos_distintos_es_error():
    with pytest.raises(ValueError):
        paired_bootstrap(np.zeros(3), np.zeros(4))


def test_paired_values_alinea_por_usuario_y_descarta_nan():
    a = pd.DataFrame({"user_idx": [1, 2, 3, 4], "ndcg": [0.1, 0.2, np.nan, 0.4]})
    b = pd.DataFrame({"user_idx": [4, 2, 1, 9], "ndcg": [0.8, 0.6, 0.5, 0.9]})    # otro orden, sin el 3
    xa, xb = paired_values(a, b, "ndcg")
    assert xa.tolist() == [0.1, 0.2, 0.4] and xb.tolist() == [0.5, 0.6, 0.8]   # usuarios 1, 2, 4


def test_compare_usa_media_y_mediana_segun_la_metrica():
    a = pd.DataFrame({"user_idx": [0, 1, 2], "ndcg": [0.0, 0.2, 0.4], "delta_median": [0.0, 10.0, 20.0]})
    b = pd.DataFrame({"user_idx": [0, 1, 2], "ndcg": [0.1, 0.3, 0.5], "delta_median": [30.0, 0.0, 10.0]})
    t = compare(a, b, n_boot=100)
    assert t.loc["nDCG@10", "stat"] == "mean" and t.loc["nDCG@10", "estimate"] == pytest.approx(0.1)
    assert t.loc["Median %ΔMedian", "stat"] == "median"
    assert t.loc["Median %ΔMedian", "estimate"] == pytest.approx(0.0)
    assert t.loc["nDCG@10", "base_a"] == pytest.approx(0.2) and t.loc["nDCG@10", "base_b"] == pytest.approx(0.3)
