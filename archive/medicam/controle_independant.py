"""
Contrôle indépendant des résultats de forecasting.

Ce script ne dépend pas du code de modélisation : il prend en entrée un simple
fichier CSV d'export contenant les valeurs réelles et prédites, et recalcule
tout de zéro (WAPE, biais, variance inter-folds, graphiques réel vs prévu).

FORMAT ATTENDU EN ENTRÉE :
Un export CSV avec au minimum ces colonnes :
    - date          : date de la période prédite (format YYYY-MM-DD)
    - fold          : identifiant du fold de rolling-origin (1, 2, 3...)
    - y_true        : valeur réelle
    - y_pred        : valeur prédite par son modèle

Colonnes optionnelles mais recommandées :
    - product_id    : identifiant produit / catégorie (pour analyse par produit)
    - y_pred_naive  : prédiction de la baseline naïve (pour comparaison)

USAGE :
    python controle_independant.py chemin/vers/predictions.csv

Le script génère :
    - un résumé WAPE / biais global et par fold, imprimé dans la console
    - un fichier rapport.md avec les tableaux de résultats
    - des graphiques réel vs prévu (global + par produit si disponible)
"""

import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ----------------------------------------------------------------------
# Métriques
# ----------------------------------------------------------------------

def wape(y_true, y_pred):
    """Weighted Absolute Percentage Error. Robuste aux petites valeurs,
    contrairement au MAPE classique."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    if denom == 0:
        return np.nan
    return np.abs(y_true - y_pred).sum() / denom


def biais_signe(y_true, y_pred):
    """Biais moyen signé : positif = le modèle sur-prévoit, négatif = sous-prévoit.
    En pharma : sous-prévoir cause des ruptures, sur-prévoir cause de la péremption."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    if denom == 0:
        return np.nan
    return (y_pred - y_true).sum() / denom


# ----------------------------------------------------------------------
# Contrôles de cohérence (alertes automatiques)
# ----------------------------------------------------------------------

def alertes_qualite(df):
    alertes = []

    # 1. Modèle "plat" : variance des prédictions quasi nulle alors que le réel varie
    if df["y_pred"].std() < 0.05 * df["y_true"].std():
        alertes.append(
            "⚠️  Les prédictions varient très peu par rapport au réel — "
            "le modèle prédit peut-être juste une moyenne constante (signe qu'il n'a rien appris)."
        )

    # 2. Détection d'un modèle qui "recopie" la dernière valeur connue (décalage)
    if len(df) > 10:
        corr_lag = df["y_true"].shift(1).corr(df["y_pred"])
        corr_direct = df["y_true"].corr(df["y_pred"])
        if pd.notna(corr_lag) and corr_lag > corr_direct + 0.15:
            alertes.append(
                "⚠️  La prédiction ressemble plus à la valeur réelle du mois PRÉCÉDENT "
                "qu'à la valeur réelle du mois prédit — signe possible d'un modèle naïf déguisé "
                "ou d'un décalage temporel (fuite de données à vérifier)."
            )

    # 3. Variance excessive entre folds
    if "fold" in df.columns and df["fold"].nunique() > 1:
        wape_par_fold = df.groupby("fold").apply(lambda g: wape(g["y_true"], g["y_pred"]))
        if wape_par_fold.max() > 2 * wape_par_fold.min() and wape_par_fold.min() > 0:
            alertes.append(
                f"⚠️  Le WAPE varie fortement entre folds ({wape_par_fold.min():.1%} à "
                f"{wape_par_fold.max():.1%}) — modèle instable, ou un fold contient un événement "
                "particulier (rupture de stock, changement de tendance) à investiguer."
            )

    return alertes


# ----------------------------------------------------------------------
# Rapport
# ----------------------------------------------------------------------

def generer_rapport(df, outdir):
    lignes = ["# Rapport de contrôle indépendant\n"]

    # --- Score global ---
    w_global = wape(df["y_true"], df["y_pred"])
    b_global = biais_signe(df["y_true"], df["y_pred"])
    lignes.append("## Score global\n")
    lignes.append(f"- **WAPE global** : {w_global:.1%}")
    lignes.append(f"- **Biais signé** : {b_global:+.1%} "
                   f"({'sur-prévision' if b_global > 0 else 'sous-prévision'} en moyenne)\n")

    # --- Comparaison à la baseline si dispo ---
    if "y_pred_naive" in df.columns:
        w_naive = wape(df["y_true"], df["y_pred_naive"])
        lignes.append("## Comparaison à la baseline naïve\n")
        lignes.append(f"- WAPE baseline naïve : {w_naive:.1%}")
        lignes.append(f"- WAPE modèle : {w_global:.1%}")
        gain = (w_naive - w_global) / w_naive if w_naive else np.nan
        if w_global >= w_naive:
            lignes.append("- ⚠️ Le modèle ne bat PAS la baseline naïve — à investiguer avant toute conclusion.\n")
        else:
            lignes.append(f"- Le modèle améliore la baseline de {gain:.0%}.\n")

    # --- Score par fold ---
    if "fold" in df.columns:
        lignes.append("## Score par fold (rolling-origin)\n")
        lignes.append("| Fold | WAPE | Biais | Nb points |")
        lignes.append("|---|---|---|---|")
        for f, g in df.groupby("fold"):
            lignes.append(f"| {f} | {wape(g['y_true'], g['y_pred']):.1%} | "
                           f"{biais_signe(g['y_true'], g['y_pred']):+.1%} | {len(g)} |")
        lignes.append("")

    # --- Score par produit si dispo ---
    if "product_id" in df.columns:
        lignes.append("## Score par produit (10 plus gros volumes)\n")
        volumes = df.groupby("product_id")["y_true"].sum().sort_values(ascending=False)
        lignes.append("| Produit | Volume total | WAPE |")
        lignes.append("|---|---|---|")
        for pid in volumes.head(10).index:
            g = df[df["product_id"] == pid]
            lignes.append(f"| {pid} | {volumes[pid]:.0f} | {wape(g['y_true'], g['y_pred']):.1%} |")
        lignes.append("")

    # --- Alertes ---
    alertes = alertes_qualite(df)
    lignes.append("## Alertes automatiques\n")
    if alertes:
        for a in alertes:
            lignes.append(f"- {a}")
    else:
        lignes.append("- Aucune alerte détectée sur les contrôles automatiques.")
    lignes.append("")

    rapport = "\n".join(lignes)
    (outdir / "rapport.md").write_text(rapport, encoding="utf-8")
    print(rapport)
    return rapport


# ----------------------------------------------------------------------
# Graphiques
# ----------------------------------------------------------------------

def generer_graphiques(df, outdir):
    df = df.sort_values("date")

    # Graphique global agrégé par date
    agg = df.groupby("date")[["y_true", "y_pred"]].sum()
    plt.figure(figsize=(9, 4))
    plt.plot(agg.index, agg["y_true"], label="Réel", marker="o", linewidth=2)
    plt.plot(agg.index, agg["y_pred"], label="Prévu", marker="o", linewidth=2, linestyle="--")
    plt.title("Réel vs prévu — vue agrégée")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / "reel_vs_prevu_global.png", dpi=120)
    plt.close()

    # Graphiques par produit (max 4 : le plus gros volume + 3 aléatoires)
    if "product_id" in df.columns:
        volumes = df.groupby("product_id")["y_true"].sum().sort_values(ascending=False)
        produits_a_tracer = list(volumes.head(1).index)
        autres = [p for p in volumes.index if p not in produits_a_tracer]
        produits_a_tracer += autres[: min(3, len(autres))]

        fig, axes = plt.subplots(len(produits_a_tracer), 1, figsize=(9, 3 * len(produits_a_tracer)))
        if len(produits_a_tracer) == 1:
            axes = [axes]
        for ax, pid in zip(axes, produits_a_tracer):
            g = df[df["product_id"] == pid].sort_values("date")
            ax.plot(g["date"], g["y_true"], label="Réel", marker="o")
            ax.plot(g["date"], g["y_pred"], label="Prévu", marker="o", linestyle="--")
            ax.set_title(f"Produit {pid} (volume total {volumes[pid]:.0f})")
            ax.legend()
            ax.tick_params(axis="x", rotation=45)
        plt.tight_layout()
        plt.savefig(outdir / "reel_vs_prevu_par_produit.png", dpi=120)
        plt.close()

    print(f"\nGraphiques enregistrés dans {outdir}/")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def main():
    if len(sys.argv) != 2:
        print("Usage : python controle_independant.py chemin/vers/predictions.csv")
        sys.exit(1)

    chemin = Path(sys.argv[1])
    df = pd.read_csv(chemin, parse_dates=["date"])

    colonnes_requises = {"date", "fold", "y_true", "y_pred"}
    manquantes = colonnes_requises - set(df.columns)
    if manquantes:
        print(f"Colonnes manquantes dans le CSV : {manquantes}")
        sys.exit(1)

    outdir = chemin.parent / "controle_resultats"
    outdir.mkdir(exist_ok=True)

    generer_rapport(df, outdir)
    generer_graphiques(df, outdir)


if __name__ == "__main__":
    main()
