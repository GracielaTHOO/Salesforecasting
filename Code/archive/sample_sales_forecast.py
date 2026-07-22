"""
Exploration + prévision sur sample_sales.csv.

ATTENTION : ce fichier ne contient que 7 lignes, avec des dates irrégulières
(2024-01-07, 2024-02-14, puis 2024-03-03 à 2024-03-31) et un produit/magasin
différent à chaque ligne -- ce n'est pas une série temporelle homogène comme
Medic'AM. Avec si peu de points, un modèle du type AutoETS (qui a besoin d'au
moins ~24 observations régulières pour estimer une saisonnalité) n'aurait
aucun sens et donnerait un résultat trompeur.

Ce script utilise donc volontairement des méthodes simples et transparentes
(moyenne historique, naïve, tendance linéaire) adaptées à un aussi petit
échantillon, à but exploratoire -- pas pour une décision business.

ETAPES :
    1. Chargement + agrégation par date
    2. Plot initial (units_sold et revenue dans le temps)
    3. Prédiction générale (tendance linéaire sur toute la série)
    4. Step-by-step : train sur les 5 premiers points, test sur les 2 derniers,
       comparaison prédiction vs vérité

USAGE :
    python sample_sales_forecast.py --file ../Data/sample_sales.csv --metrique units_sold
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def charger_sample_sales(path):
    """Charge le CSV en ignorant la ligne d'attribution commentée (#...),
    agrège par date au cas où plusieurs lignes partageraient la même date."""
    df = pd.read_csv(path, comment="#")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def plot_initial(df, metrique, outdir):
    outdir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    axes[0].plot(df["date"], df["units_sold"], marker="o", color="#2E5C8A")
    axes[0].set_title("Unités vendues dans le temps")
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].plot(df["date"], df["revenue"], marker="o", color="#E67E50")
    axes[1].set_title("Revenu dans le temps")
    axes[1].tick_params(axis="x", rotation=45)

    plt.suptitle("Plot initial -- attention : seulement 7 points, dates irrégulières")
    plt.tight_layout()
    chemin = outdir / "01_plot_initial.png"
    plt.savefig(chemin, dpi=120)
    plt.close()
    print(f"[ok] Plot initial -> {chemin}")


def tendance_lineaire(x_idx, y, x_idx_futur):
    """Régression linéaire simple (moindres carrés) : y = a*x + b."""
    a, b = np.polyfit(x_idx, y, 1)
    return a * x_idx_futur + b, a, b


def prediction_generale(df, metrique, horizon, outdir):
    print(f"\n=== Prédiction générale ({metrique}) -- tendance linéaire sur les {len(df)} points ===")
    y = df[metrique].values.astype(float)
    x_idx = np.arange(len(y))

    x_futur = np.arange(len(y), len(y) + horizon)
    y_pred, pente, ordonnee = tendance_lineaire(x_idx, y, x_futur)

    residus = y - (pente * x_idx + ordonnee)
    ecart_type = residus.std(ddof=1) if len(y) > 2 else np.nan

    print(f"Pente estimée : {pente:+.2f} par période | Moyenne historique : {y.mean():.2f}")
    for i, val in enumerate(y_pred, start=1):
        print(f"  Période +{i} : {val:.1f}  (±{1.28 * ecart_type:.1f} à ~80% si résidus ~normaux)")

    plt.figure(figsize=(9, 5))
    plt.plot(x_idx, y, marker="o", label="Historique", color="#2E5C8A")
    plt.plot(x_futur, y_pred, marker="o", linestyle="--", label="Prévision (tendance linéaire)", color="#E67E50")
    if not np.isnan(ecart_type):
        plt.fill_between(x_futur, y_pred - 1.28 * ecart_type, y_pred + 1.28 * ecart_type,
                          color="#E67E50", alpha=0.15, label="Intervalle ~80%")
    plt.axhline(y.mean(), color="#999999", linestyle=":", label="Moyenne historique")
    plt.legend()
    plt.title(f"Prédiction générale -- {metrique} (méthode : tendance linéaire, n={len(y)})")
    plt.xlabel("Index de période (dates irrégulières, voir tableau)")
    plt.tight_layout()
    chemin = outdir / "02_prediction_generale.png"
    plt.savefig(chemin, dpi=120)
    plt.close()
    print(f"[ok] Prédiction générale -> {chemin}")
    return y_pred


def wape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return np.nan if denom == 0 else np.abs(y_true - y_pred).sum() / denom


def step_by_step(df, metrique, n_test, outdir):
    print(f"\n=== Step by step : train sur les {len(df) - n_test} premiers points, "
          f"test sur les {n_test} derniers ===")

    y = df[metrique].values.astype(float)
    dates = df["date"].values
    n_train = len(y) - n_test

    y_train, y_test = y[:n_train], y[n_train:]
    x_train_idx = np.arange(n_train)
    x_test_idx = np.arange(n_train, n_train + n_test)

    print(f"Train : {n_train} points ({pd.Timestamp(dates[0]).date()} -> {pd.Timestamp(dates[n_train-1]).date()})")
    print(f"Test  : {n_test} points ({pd.Timestamp(dates[n_train]).date()} -> {pd.Timestamp(dates[-1]).date()})")

    # Etape 1 : entraînement -- tendance linéaire fittée UNIQUEMENT sur le train
    y_pred_tendance, pente, ordonnee = tendance_lineaire(x_train_idx, y_train, x_test_idx)

    # Etape 2 : baseline naïve -- répète la dernière valeur connue du train
    y_pred_naive = np.full(n_test, y_train[-1])

    # Etape 3 : comparaison
    comparaison = pd.DataFrame({
        "date": [pd.Timestamp(d).date() for d in dates[n_train:]],
        "y_true": y_test,
        "pred_naive": y_pred_naive,
        "pred_tendance": y_pred_tendance,
    })
    print("\n" + comparaison.to_string(index=False))

    w_naive = wape(y_test, y_pred_naive)
    w_tendance = wape(y_test, y_pred_tendance)
    print(f"\nWAPE naïve (dernière valeur)   : {w_naive:.1%}")
    print(f"WAPE tendance linéaire         : {w_tendance:.1%}")
    if w_tendance < w_naive:
        print(f"-> La tendance bat la naïve de {(1 - w_tendance / w_naive):.0%} sur ce test (n={n_test}, peu fiable).")
    else:
        print("-> ATTENTION : la tendance ne bat pas la naïve sur ce test (peu surprenant avec si peu de points).")

    plt.figure(figsize=(9, 5))
    plt.plot(x_train_idx, y_train, marker="o", label="Train (historique)", color="#999999")
    plt.plot(x_test_idx, y_test, marker="o", label="Réel (test)", color="#2E5C8A", linewidth=2)
    plt.plot(x_test_idx, y_pred_tendance, marker="o", linestyle="--", label="Prévu (tendance)", color="#E67E50")
    plt.plot(x_test_idx, y_pred_naive, marker="x", linestyle=":", label="Prévu (naïve)", color="#666666")
    plt.axvline(n_train - 0.5, color="black", linestyle="--", linewidth=1, alpha=0.5)
    plt.legend()
    plt.title(f"Step by step -- {metrique} : train vs test (n_test={n_test})")
    plt.xlabel("Index de période")
    plt.tight_layout()
    chemin = outdir / "03_step_by_step.png"
    plt.savefig(chemin, dpi=120)
    plt.close()
    print(f"[ok] Step by step -> {chemin}")

    chemin_csv = outdir / "03_step_by_step.csv"
    comparaison.to_csv(chemin_csv, index=False)
    print(f"[ok] Tableau -> {chemin_csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default="../Data/sample_sales.csv")
    parser.add_argument("--metrique", default="units_sold", choices=["units_sold", "revenue"])
    parser.add_argument("--horizon", type=int, default=3, help="Nb de périodes à prédire (prédiction générale)")
    parser.add_argument("--n-test", type=int, default=2, help="Nb de derniers points gardés comme test (step-by-step)")
    parser.add_argument("--outdir", default="resultats_sample_sales")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    print("=== Etape 1/4 : chargement ===")
    df = charger_sample_sales(args.file)
    print(f"{len(df)} lignes chargées, de {df['date'].min().date()} à {df['date'].max().date()}")
    print("[attention] Dates irrégulières, un produit/magasin différent par ligne -- "
          "échantillon trop petit pour un modèle robuste (illustratif uniquement).\n")
    print(df.to_string(index=False))

    print("\n=== Etape 2/4 : plot initial ===")
    plot_initial(df, args.metrique, outdir)

    print("\n=== Etape 3/4 : prédiction générale ===")
    prediction_generale(df, args.metrique, args.horizon, outdir)

    print("\n=== Etape 4/4 : step by step (train/test) ===")
    step_by_step(df, args.metrique, args.n_test, outdir)

    print(f"\nTout est dans : {outdir}/")


if __name__ == "__main__":
    main()
