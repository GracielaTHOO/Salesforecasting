"""Tests anti-fuite : une feature au jour j ne doit dépendre d'aucune vente après j - gap."""

import numpy as np
import pytest

from salesforecast.features import (
    build_sales_features,
    first_sale_day,
    shift,
    trailing_mean,
    trailing_std,
)


def test_shift():
    X = np.arange(10, dtype=float).reshape(1, -1)
    out = shift(X, 3)
    assert np.isnan(out[0, :3]).all()
    np.testing.assert_array_equal(out[0, 3:], X[0, :7])


def test_trailing_mean_et_std_contre_pandas():
    import pandas as pd

    rng = np.random.default_rng(0)
    X = rng.poisson(3, size=(4, 60)).astype(float)
    for w in (7, 28):
        ref_m = pd.DataFrame(X.T).rolling(w).mean().to_numpy().T
        ref_s = pd.DataFrame(X.T).rolling(w).std(ddof=0).to_numpy().T
        np.testing.assert_allclose(trailing_mean(X, w), ref_m, rtol=1e-5, equal_nan=True)
        np.testing.assert_allclose(trailing_std(X, w), ref_s, rtol=1e-4, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("gap", [1, 7, 28])
def test_aucune_feature_ne_voit_les_ventes_apres_j_moins_gap(gap):
    rng = np.random.default_rng(42)
    V = rng.poisson(2, size=(5, 900)).astype(np.int16)
    t0 = 500  # on modifie toutes les ventes à partir de t0
    V2 = V.copy()
    V2[:, t0:] += 100
    f1, f2 = build_sales_features(V, gap), build_sales_features(V2, gap)
    for name in f1:
        # les jours j < t0 + gap ne doivent pas bouger
        np.testing.assert_array_equal(f1[name][:, : t0 + gap], f2[name][:, : t0 + gap], err_msg=name)
        # et la modification doit bien finir par être vue (sinon le test ne prouve rien)
        assert not np.array_equal(f1[name][:, t0 + gap:], f2[name][:, t0 + gap:]), name


def test_premier_jour_en_rayon():
    P = np.array([[np.nan, np.nan, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0], [np.nan] * 4])
    np.testing.assert_array_equal(first_sale_day(P), [2, 0, 4])
