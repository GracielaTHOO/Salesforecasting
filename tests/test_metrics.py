import numpy as np
import pytest

from salesforecast.metrics import bias, paired_bootstrap_wape, wape


def test_wape_valeurs_connues():
    assert wape([10, 0, 10], [8, 1, 12]) == pytest.approx(5 / 20)
    assert wape([1, 2], [1, 2]) == 0.0


def test_wape_reel_nul_renvoie_nan():
    assert np.isnan(wape([0, 0], [1, 2]))


def test_biais_signe():
    assert bias([10, 10], [12, 12]) == pytest.approx(0.2)    # sur-prévision
    assert bias([10, 10], [5, 5]) == pytest.approx(-0.5)     # sous-prévision


def test_bootstrap_apparie_encadre_le_gain():
    rng = np.random.default_rng(1)
    y = rng.poisson(5, size=(300, 28)).astype(float)
    bon = y + rng.normal(0, 1, y.shape)
    mauvais = y + rng.normal(0, 3, y.shape)
    res = paired_bootstrap_wape(y, bon, mauvais, n_boot=300)
    assert res["ic95_bas"] < res["gain"] < res["ic95_haut"]
    assert res["ic95_bas"] > 0  # le bon modèle gagne de façon significative


def test_bootstrap_modeles_identiques_gain_nul():
    y = np.arange(1, 41, dtype=float).reshape(10, 4)
    res = paired_bootstrap_wape(y, y + 1, y + 1, n_boot=50)
    assert res["gain"] == 0.0 and res["ic95_bas"] == 0.0 and res["ic95_haut"] == 0.0


def test_rmse_et_wape_ne_recompensent_pas_la_meme_prevision():
    from salesforecast.metrics import rmse

    # demande intermittente : 0 les trois quarts du temps, 4 sinon (moyenne = 1)
    y = np.array([0, 0, 0, 4] * 25, dtype=float)
    zero, moyenne = np.zeros_like(y), np.ones_like(y)
    assert wape(y, zero) < wape(y, moyenne)   # le WAPE préfère « tout à zéro »
    assert rmse(y, moyenne) < rmse(y, zero)   # le RMSE préfère la moyenne
