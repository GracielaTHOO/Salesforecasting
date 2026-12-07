"""
Validation par holdout temporel fixe : entraîne sur 2022-2023, prédit les 12
mois de 2024, et compare directement à la vérité terrain 2024.

Contrairement au rolling-origin (backtest_rolling_origin dans
forecast_pipeline.py, plusieurs folds glissants), c'est un split unique et
simple : train = 2022-2023, test = 2024. Plus facile à lire/présenter, mais
moins robuste statistiquement (un seul point de mesure par mois, pas de
moyenne sur plusieurs origines).

USAGE :
    python holdout_2024.py --files ../Data/*.xls --atc2 N02
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, SeasonalNaive

from load_medicam import consolider_fichiers, agreger_par_atc2, lister_classes_atc2
from forecast_pipeline import wape, biais_signe


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", required=True,
                         help="Fichiers Medic'AM .xls (2022 à 2024 minimum)")
    parser.add_argument("--atc2", required=True, help="Code ATC2 à prévoir (ex: N02, R05, A10)")
    parser.add_argument("--prescripteur", default="tous", choices=["tous", "ville", "hopital"])
    parser.add_argument("--metrique", default="nb_boites",
                         choices=["nb_boites", "base_remboursement", "montant_rembourse"])
    parser.add_argument("--outdir", default="resultats_holdout_2024")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    print("=== Etape 1/5 : consolidation des fichiers Medic'AM ===")
    long_df = consolider_fichiers(args.files, prescripteur=args.prescripteur)

    if args.atc2 not in long_df["code_atc2"].values:
        print(f"\n[erreur] Code ATC2 '{args.atc2}' introuvable. Classes disponibles :")
        print(lister_classes_atc2(long_df).head(20).to_string(index=False))
        return

    print(f"\n=== Etape 2/5 : extraction de la série {args.atc2} ({args.metrique}) ===")
    serie = agreger_par_atc2(long_df, args.atc2, metrique=args.metrique).sort_values("date").reset_index(drop=True)

    train = serie[serie["date"].dt.year.isin([2022, 2023])].copy()
    test = serie[serie["date"].dt.year == 2024].copy()

    if len(train) < 24:
        print(f"[attention] Seulement {len(train)} mois d'entraînement (attendu 24 pour 2022-2023 complets).")
    if test.empty:
        print("[erreur] Aucune donnée 2024 trouvée dans les fichiers fournis -- "
              "ajoute les fichiers 2024-01-a-06 / 2024-07-a-12 avec --files.")
        return

    print(f"Train (2022-2023) : {len(train)} mois, de {train['date'].min().date()} à {train['date'].max().date()}")
    print(f"Test  (2024)      : {len(test)} mois, de {test['date'].min().date()} à {test['date'].max().date()}")

    print("\n=== Etape 3/5 : entraînement sur 2022-2023 uniquement et prévision de 2024 ===")
    train_sf = train.rename(columns={"date": "ds"})[["y", "ds"]].copy()
    train_sf["unique_id"] = "produit"
    train_sf = train_sf[["unique_id", "ds", "y"]]

    horizon = len(test)
    sf = StatsForecast(models=[SeasonalNaive(season_length=12), AutoETS(season_length=12)], freq="MS")
    forecast = sf.forecast(df=train_sf, h=horizon, level=[80]).reset_index(drop=True)

    print("\n=== Etape 4/5 : comparaison prévision vs vérité 2024 ===")
    comparaison = test.rename(columns={"date": "ds", "y": "y_true"}).merge(forecast, on="ds", how="left")

    cols_affichage = ["ds", "y_true", "SeasonalNaive", "AutoETS"]
    if "AutoETS-lo-80" in comparaison.columns:
        cols_affichage += ["AutoETS-lo-80", "AutoETS-hi-80"]
    print(comparaison[cols_affichage].to_string(index=False))

    w_naive = wape(comparaison["y_true"], comparaison["SeasonalNaive"])
    w_ets = wape(comparaison["y_true"], comparaison["AutoETS"])
    b_ets = biais_signe(comparaison["y_true"], comparaison["AutoETS"])

    print(f"\nWAPE baseline (naïve saisonnière) sur 2024 : {w_naive:.1%}")
    print(f"WAPE modèle (AutoETS) sur 2024              : {w_ets:.1%}")
    print(f"Biais modèle (AutoETS) sur 2024              : {b_ets:+.1%} "
          f"({'sur-prévision' if b_ets > 0 else 'sous-prévision'} en moyenne)")
    if w_ets < w_naive:
        print(f"-> Le modèle bat la baseline de {(1 - w_ets / w_naive):.0%} sur ce holdout 2024.")
    else:
        print("-> ATTENTION : le modèle ne bat pas la baseline sur ce holdout 2024.")

    chemin_csv = outdir / f"holdout_2024_{args.atc2}.csv"
    comparaison.to_csv(chemin_csv, index=False)
    print(f"\n[ok] Tableau comparatif -> {chemin_csv}")

    print("\n=== Etape 5/5 : graphique réel vs prévu ===")
    plt.figure(figsize=(10, 5))
    plt.plot(train["date"], train["y"], label="Historique (train 2022-2023)", color="#999999")
    plt.plot(comparaison["ds"], comparaison["y_true"], label="Réel 2024", marker="o", color="#2E5C8A", linewidth=2)
    plt.plot(comparaison["ds"], comparaison["AutoETS"], label="Prévu 2024 (AutoETS)",
              marker="o", linestyle="--", color="#E67E50")
    plt.plot(comparaison["ds"], comparaison["SeasonalNaive"], label="Prévu 2024 (baseline naïve)",
              marker="x", linestyle=":", color="#666666")
    if "AutoETS-lo-80" in comparaison.columns:
        plt.fill_between(comparaison["ds"], comparaison["AutoETS-lo-80"], comparaison["AutoETS-hi-80"],
                          color="#E67E50", alpha=0.15, label="Intervalle 80% (AutoETS)")
    plt.axvline(train["date"].max(), color="black", linestyle="--", linewidth=1, alpha=0.5)
    plt.legend()
    plt.title(f"{args.atc2} : entraîné sur 2022-2023, prévision vs réel 2024")
    plt.xticks(rotation=45)
    plt.tight_layout()
    chemin_png = outdir / f"holdout_2024_{args.atc2}.png"
    plt.savefig(chemin_png, dpi=120)
    plt.close()
    print(f"[ok] Graphique -> {chemin_png}")


if __name__ == "__main__":
    main()
