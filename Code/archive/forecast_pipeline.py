"""
Pipeline de prévision des ventes — produit unique.

ENTRÉE ATTENDUE (CSV) :
    date,y
    2022-01-01,120
    2022-02-01,135
    ...

    - "date"  : une ligne par période (mensuelle par défaut), format YYYY-MM-DD
    - "y"     : quantité vendue / délivrée sur la période

Si ton fichier a d'autres noms de colonnes ou plusieurs produits, ajuste les
paramètres CONFIG en haut du fichier (COL_DATE, COL_VALUE, COL_PRODUCT,
PRODUCT_FILTER).

USAGE :
    python forecast_pipeline.py
    (modifie CSV_PATH dans CONFIG, ou passe le chemin en argument)
    python forecast_pipeline.py chemin/vers/mes_ventes.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, SeasonalNaive

# ----------------------------------------------------------------------
# CONFIG — à adapter à ton fichier
# ----------------------------------------------------------------------
CSV_PATH = "ventes_exemple.csv"   # écrasé si un chemin est passé en argument
COL_DATE = "date"
COL_VALUE = "y"
COL_PRODUCT = None                # nom de la colonne produit si plusieurs séries, sinon None
PRODUCT_FILTER = None             # valeur à filtrer si COL_PRODUCT est utilisé
FREQ = "MS"                       # "MS" = mensuel (Month Start), "D" = journalier, "W" = hebdo
HORIZON = 6                       # nombre de périodes à prédire dans le futur
N_FOLDS = 4                       # nombre de folds pour le rolling-origin backtest
OUTDIR = Path("resultats_pipeline")


# ----------------------------------------------------------------------
# Chargement
# ----------------------------------------------------------------------

def charger_donnees(csv_path):
    df = pd.read_csv(csv_path, parse_dates=[COL_DATE])
    if COL_PRODUCT and PRODUCT_FILTER:
        df = df[df[COL_PRODUCT] == PRODUCT_FILTER]
    df = df[[COL_DATE, COL_VALUE]].rename(columns={COL_DATE: "ds", COL_VALUE: "y"})
    df = df.sort_values("ds").reset_index(drop=True)
    df["unique_id"] = "produit"   # statsforecast exige cette colonne, même pour 1 seule série
    return df


# ----------------------------------------------------------------------
# Visualisation exploratoire
# ----------------------------------------------------------------------

def visualiser_serie(df, outdir):
    outdir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7))

    axes[0].plot(df["ds"], df["y"], marker="o")
    axes[0].set_title("Série brute")
    axes[0].tick_params(axis="x", rotation=45)

    # Moyenne par mois calendaire pour visualiser la saisonnalité
    saison = df.copy()
    saison["mois"] = saison["ds"].dt.month
    moy_mensuelle = saison.groupby("mois")["y"].mean()
    axes[1].bar(moy_mensuelle.index, moy_mensuelle.values, color="#2E5C8A")
    axes[1].set_title("Moyenne par mois calendaire (saisonnalité)")
    axes[1].set_xticks(range(1, 13))

    plt.tight_layout()
    plt.savefig(outdir / "01_exploration.png", dpi=120)
    plt.close()
    print(f"[ok] Exploration -> {outdir}/01_exploration.png")


# ----------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------

def wape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return np.nan if denom == 0 else np.abs(y_true - y_pred).sum() / denom


def biais_signe(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return np.nan if denom == 0 else (y_pred - y_true).sum() / denom


# ----------------------------------------------------------------------
# Rolling-origin backtest : baseline vs modèle
# ----------------------------------------------------------------------

def backtest_rolling_origin(df, n_folds, horizon_test=1):
    """A chaque fold, entraîne sur tout l'historique jusqu'à un point donné,
    prédit la période suivante, et avance d'une période. Compare la baseline
    saisonnière (SeasonalNaive) et AutoETS."""
    resultats = []
    min_train = len(df) - n_folds - horizon_test

    for i in range(n_folds):
        cut = min_train + i
        train = df.iloc[:cut]
        test = df.iloc[cut: cut + horizon_test]
        if len(test) == 0 or len(train) < 12:
            continue

        sf = StatsForecast(
            models=[SeasonalNaive(season_length=12), AutoETS(season_length=12)],
            freq=FREQ,
        )
        preds = sf.forecast(df=train[["unique_id", "ds", "y"]], h=horizon_test)
        preds = preds.reset_index(drop=True)

        y_true = test["y"].values
        y_naive = preds["SeasonalNaive"].values
        y_ets = preds["AutoETS"].values

        resultats.append({
            "fold": i + 1,
            "date_test": test["ds"].iloc[0],
            "wape_baseline": wape(y_true, y_naive),
            "wape_modele": wape(y_true, y_ets),
            "biais_modele": biais_signe(y_true, y_ets),
        })

    return pd.DataFrame(resultats)


# ----------------------------------------------------------------------
# Prédiction finale (sur tout l'historique, vers le futur)
# ----------------------------------------------------------------------

def predire_futur(df, horizon):
    sf = StatsForecast(
        models=[SeasonalNaive(season_length=12), AutoETS(season_length=12)],
        freq=FREQ,
    )
    forecast = sf.forecast(
        df=df[["unique_id", "ds", "y"]], h=horizon, level=[80]
    )
    return forecast.reset_index(drop=True)


def visualiser_prediction(df, forecast, outdir):
    plt.figure(figsize=(10, 5))
    plt.plot(df["ds"], df["y"], label="Historique", marker="o", color="#2E5C8A")
    plt.plot(forecast["ds"], forecast["AutoETS"], label="Prévision (AutoETS)",
              marker="o", linestyle="--", color="#E67E50")
    if "AutoETS-lo-80" in forecast.columns:
        plt.fill_between(forecast["ds"], forecast["AutoETS-lo-80"], forecast["AutoETS-hi-80"],
                          color="#E67E50", alpha=0.2, label="Intervalle 80%")
    plt.plot(forecast["ds"], forecast["SeasonalNaive"], label="Baseline naïve",
              marker="x", linestyle=":", color="#999999")
    plt.legend()
    plt.title("Prévision finale")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(outdir / "03_prediction_finale.png", dpi=120)
    plt.close()
    print(f"[ok] Prédiction -> {outdir}/03_prediction_finale.png")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else CSV_PATH
    OUTDIR.mkdir(exist_ok=True)

    print(f"Chargement de {csv_path}...")
    df = charger_donnees(csv_path)
    print(f"{len(df)} périodes chargées, de {df['ds'].min().date()} à {df['ds'].max().date()}\n")

    visualiser_serie(df, OUTDIR)

    print("Backtest rolling-origin en cours...")
    bt = backtest_rolling_origin(df, N_FOLDS)
    print(bt.to_string(index=False))
    bt.to_csv(OUTDIR / "02_backtest_resultats.csv", index=False)

    wape_baseline_moy = bt["wape_baseline"].mean()
    wape_modele_moy = bt["wape_modele"].mean()
    print(f"\nWAPE moyen baseline : {wape_baseline_moy:.1%}")
    print(f"WAPE moyen modèle   : {wape_modele_moy:.1%}")
    if wape_modele_moy < wape_baseline_moy:
        print(f"-> Le modèle bat la baseline de {(1 - wape_modele_moy / wape_baseline_moy):.0%}\n")
    else:
        print("-> ATTENTION : le modèle ne bat pas la baseline sur ce produit.\n")

    print(f"Prédiction des {HORIZON} prochaines périodes...")
    forecast = predire_futur(df, HORIZON)
    visualiser_prediction(df, forecast, OUTDIR)
    forecast.to_csv(OUTDIR / "04_prevision_finale.csv", index=False)

    print("\n=== Prévision finale ===")
    cols = ["ds", "SeasonalNaive", "AutoETS"]
    if "AutoETS-lo-80" in forecast.columns:
        cols += ["AutoETS-lo-80", "AutoETS-hi-80"]
    print(forecast[cols].to_string(index=False))


if __name__ == "__main__":
    main()
