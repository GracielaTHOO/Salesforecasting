"""Backtest annuel par magasin sur les donnees M5.

Pour chaque annee cible Y (2014, 2015, 2016), on entraine sur tout
l'historique disponible avant le 1er janvier de Y, on predit l'annee Y
entiere (ou sa portion disponible pour 2016, historique s'arretant le
2016-06-19), et on compare la prevision au reel (WAPE) pour chacun des
10 magasins.

Modeles :
    - SeasonalNaive(7)                         -> baseline (saisonnalite hebdo)
    - MSTL(season_length=[7, 365], AutoETS)     -> modele (saisonnalite hebdo + annuelle)

Sorties : Code/eda_output/backtest_YYYY_*.png + backtest_annual_summary.csv
"""
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, MSTL, SeasonalNaive

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "Data", "M5 Forecast")
OUT_DIR = os.path.join(BASE_DIR, "eda_output")
os.makedirs(OUT_DIR, exist_ok=True)

BLUE, RED, MUTED, BASELINE_C = "#2a78d6", "#e34948", "#898781", "#c3c2b7"
FORECAST_YEARS = [2014, 2015, 2016]


def wape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return np.nan if denom == 0 else np.abs(y_true - y_pred).sum() / denom


def load_store_daily():
    calendar = pd.read_csv(os.path.join(DATA_DIR, "calendar.csv"), parse_dates=["date"])
    sales = pd.read_csv(
        os.path.join(DATA_DIR, "sales_train_evaluation.csv"),
        dtype={"store_id": "category"},
    )
    d_cols = [c for c in sales.columns if c.startswith("d_")]
    by_store = sales.groupby("store_id", observed=True)[d_cols].sum()
    by_store = by_store.T
    by_store.index = calendar.set_index("d").loc[by_store.index, "date"].values

    long = by_store.stack().reset_index()
    long.columns = ["ds", "unique_id", "y"]
    long = long.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    return long


def run_fold(long_df, year):
    cutoff = pd.Timestamp(f"{year - 1}-12-31")
    year_end = pd.Timestamp(f"{year}-12-31")
    last_available = long_df["ds"].max()

    train = long_df[long_df["ds"] <= cutoff]
    test = long_df[(long_df["ds"] > cutoff) & (long_df["ds"] <= year_end)]
    if test.empty:
        return None, None

    h = test["ds"].nunique()
    partial = year_end > last_available

    sf = StatsForecast(
        models=[SeasonalNaive(season_length=7), MSTL(season_length=[7, 365], trend_forecaster=AutoETS(season_length=1, model="ZZN"))],
        freq="D",
    )
    fc = sf.forecast(df=train[["unique_id", "ds", "y"]], h=h)

    merged = test.merge(fc, on=["unique_id", "ds"], how="left")

    rows = []
    for store, g in merged.groupby("unique_id", observed=True):
        rows.append({
            "annee": year,
            "magasin": store,
            "n_jours_reels": g["y"].notna().sum(),
            "partiel": partial,
            "wape_baseline": wape(g["y"], g["SeasonalNaive"]),
            "wape_modele": wape(g["y"], g["MSTL"]),
        })
    summary = pd.DataFrame(rows)
    return merged, summary


def plot_fold(long_df, merged, year, partial, last_available):
    stores = sorted(merged["unique_id"].unique())
    context_start = pd.Timestamp(f"{year - 1}-07-01")
    cutoff = pd.Timestamp(f"{year - 1}-12-31")
    store_dir = os.path.join(OUT_DIR, "backtest_par_magasin")
    os.makedirs(store_dir, exist_ok=True)
    suffix = f" (partiel, donnees dispo. jusqu'au {last_available.date()})" if partial else ""

    for store in stores:
        hist = long_df[(long_df["unique_id"] == store) & (long_df["ds"] >= context_start) & (long_df["ds"] <= cutoff)]
        act = merged[merged["unique_id"] == store]

        fig, ax = plt.subplots(figsize=(11, 4.5))
        ax.plot(hist["ds"], hist["y"], color=BASELINE_C, linewidth=0.9, label="historique")
        ax.plot(act["ds"], act["y"], color="#0b0b0b", linewidth=1.2, label="reel")
        ax.plot(act["ds"], act["SeasonalNaive"], color=MUTED, linewidth=1.2, linestyle=":", label="baseline")
        ax.plot(act["ds"], act["MSTL"], color=RED, linewidth=1.4, linestyle="--", label="MSTL")
        ax.set_title(f"{store} - Backtest {year} (entrainement jusqu'a fin {year - 1}){suffix}")
        ax.set_ylabel("unites vendues")
        ax.legend(frameon=False, ncol=4, loc="upper left")
        fig.tight_layout()

        path = os.path.join(store_dir, f"{store}_{year}.png")
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)

    print(f"  -> {len(stores)} figures sauvegardees : eda_output/backtest_par_magasin/*_{year}.png")


def main():
    print("Chargement des ventes journalieres par magasin...")
    long_df = load_store_daily()
    print(f"{long_df['unique_id'].nunique()} magasins, {long_df['ds'].min().date()} -> {long_df['ds'].max().date()}\n")

    all_summaries = []
    for year in FORECAST_YEARS:
        print(f"=== Backtest {year} (entrainement jusqu'a fin {year - 1}) ===")
        merged, summary = run_fold(long_df, year)
        if merged is None:
            print(f"  pas de donnees reelles pour {year}, fold ignore\n")
            continue
        partial = summary["partiel"].iloc[0]
        print(summary.drop(columns="partiel").to_string(index=False))

        wb, wm = summary["wape_baseline"].mean(), summary["wape_modele"].mean()
        n_wins = (summary["wape_modele"] < summary["wape_baseline"]).sum()
        print(f"\nWAPE moyen baseline={wb:.1%}  |  WAPE moyen MSTL={wm:.1%}  "
              f"|  MSTL bat la baseline sur {n_wins}/{len(summary)} magasins")
        if partial:
            print(f"  (annee {year} partielle : donnees reelles disponibles jusqu'au {long_df['ds'].max().date()})")
        print()

        plot_fold(long_df, merged, year, partial, long_df["ds"].max())
        all_summaries.append(summary)

    if all_summaries:
        result = pd.concat(all_summaries, ignore_index=True)
        csv_path = os.path.join(OUT_DIR, "backtest_annual_summary.csv")
        result.to_csv(csv_path, index=False)
        print(f"\nRecapitulatif complet : eda_output/backtest_annual_summary.csv")


if __name__ == "__main__":
    main()
