"""Tests de bout en bout sur un petit jeu synthétique au format M5."""

import json

import numpy as np
import pytest

from salesforecast.__main__ import main
from salesforecast.data import M5Data, load_m5, make_synthetic_m5, store_daily
from salesforecast.global_model import GlobalModelConfig, baselines, design_matrix, prepare


@pytest.fixture(scope="module")
def synth_dir(tmp_path_factory):
    return make_synthetic_m5(tmp_path_factory.mktemp("m5"), n_items=14, stores=("CA_1", "TX_1"), seed=3)


@pytest.fixture(scope="module")
def data(synth_dir):
    return load_m5(synth_dir)


def test_format_m5(data):
    assert len(data.sales) == 28
    assert data.d_cols[0] == "d_1" and data.d_cols[-1] == "d_1941"
    assert str(data.calendar["date"].iloc[-1].date()) == "2016-05-22"
    assert {"wm_yr_wk", "sell_price"} <= set(data.prices.columns)


def test_generateur_reproductible(tmp_path):
    a = make_synthetic_m5(tmp_path / "a", n_items=3, stores=("CA_1",), seed=7)
    b = make_synthetic_m5(tmp_path / "b", n_items=3, stores=("CA_1",), seed=7)
    assert (a / "sales_train_evaluation.csv").read_bytes() == (b / "sales_train_evaluation.csv").read_bytes()


def test_load_m5_message_clair_si_donnees_absentes(tmp_path):
    with pytest.raises(FileNotFoundError, match="synth"):
        load_m5(tmp_path)


def test_store_daily_somme_les_produits(data):
    long = store_daily(data)
    assert set(long["unique_id"]) == {"CA_1", "TX_1"}
    total = data.sales[data.d_cols].to_numpy().sum()
    assert long["y"].sum() == total


def test_baselines_n_utilisent_que_le_passe():
    V = np.tile(np.arange(100), (2, 1))
    b = baselines(V, last_day=69, horizon=10)
    np.testing.assert_array_equal(b["SeasonalNaive_7"][0], [63, 64, 65, 66, 67, 68, 69, 63, 64, 65])
    assert b["Moyenne_28j"][0, 0] == pytest.approx(np.arange(42, 70).mean())


def test_matrice_holdout_independante_des_ventes_du_holdout(data):
    """Le cœur de la correction : changer les ventes du holdout ne change pas X_holdout."""
    cfg = GlobalModelConfig(train_days=120)
    prep = prepare(data, cfg)
    n = prep.V.shape[1]
    hold = np.arange(n - cfg.horizon, n)
    X1, _, _ = design_matrix(prep, hold, only_released=False)

    sales = data.sales.copy()
    sales[data.d_cols[-cfg.horizon:]] = 999
    prep2 = prepare(M5Data(data.calendar, sales, data.prices), cfg)
    X2, y2, _ = design_matrix(prep2, hold, only_released=False)
    np.testing.assert_array_equal(np.nan_to_num(X1, nan=-1), np.nan_to_num(X2, nan=-1))
    assert (y2 == 999).all()


def test_cli_bout_en_bout(synth_dir, tmp_path):
    out = tmp_path / "res"
    main(["all", "--data-dir", str(synth_dir), "--out", str(out), "--years", "2015",
          "--train-days", "120", "--n-boot", "50"])
    bt = json.loads((out / "backtest" / "backtest_magasins.json").read_text())
    gm = json.loads((out / "global" / "metrics.json").read_text())
    assert bt["par_annee"]["2015"]["n_magasins"] == 2
    assert gm["periode_holdout"] == ["2016-04-25", "2016-05-22"]
    assert set(gm["wape"]) == {"LightGBM", "SeasonalNaive_7", "Moyenne_28j"}
    assert all(0 <= v < 2 for v in gm["wape"].values())
    for f in ("holdout_total.png", "importance_features.png"):
        assert (out / "global" / f).stat().st_size > 0


def test_calendrier_sans_colonne_d_miroir_nixtla(synth_dir, tmp_path):
    import pandas as pd

    from salesforecast.data import normalize_calendar

    cal = pd.read_csv(synth_dir / "calendar.csv", parse_dates=["date"])
    fixed = normalize_calendar(cal.drop(columns="d"))
    assert list(fixed["d"]) == list(cal["d"])
