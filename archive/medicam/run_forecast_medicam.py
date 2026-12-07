"""
Orchestration bout-en-bout : fichiers Medic'AM (.xls) -> série mensuelle par
classe ATC2 -> pipeline de prévision (baseline + AutoETS + backtest + prédiction).

USAGE :
    python run_forecast_medicam.py --files data/*.xls --atc2 R05 --horizon 6

    # ou en listant les fichiers explicitement :
    python run_forecast_medicam.py \
        --files 2022-01-a-06.xls 2022-07-a-12.xls 2023-01-a-06.xls 2023-07-a-12.xls \
        --atc2 R05

Pour explorer les classes ATC2 disponibles dans tes fichiers avant de choisir :
    python load_medicam.py data/*.xls
"""

import argparse
from pathlib import Path

from load_medicam import consolider_fichiers, agreger_par_atc2, lister_classes_atc2
import forecast_pipeline as fp


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", required=True,
                         help="Chemins des fichiers Medic'AM .xls (accepte les wildcards du shell)")
    parser.add_argument("--atc2", required=True, help="Code ATC2 à prévoir (ex: R05, J01, A10)")
    parser.add_argument("--prescripteur", default="tous", choices=["tous", "ville", "hopital"])
    parser.add_argument("--metrique", default="nb_boites",
                         choices=["nb_boites", "base_remboursement", "montant_rembourse"])
    parser.add_argument("--horizon", type=int, default=6, help="Nombre de mois à prédire")
    parser.add_argument("--n-folds", type=int, default=6, help="Nombre de folds pour le backtest")
    parser.add_argument("--outdir", default="resultats_medicam")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(exist_ok=True)

    print(f"=== Consolidation de {len(args.files)} fichier(s) ===")
    long_df = consolider_fichiers(args.files, prescripteur=args.prescripteur)

    if args.atc2 not in long_df["code_atc2"].values:
        print(f"\n[erreur] Code ATC2 '{args.atc2}' introuvable. Classes disponibles :")
        print(lister_classes_atc2(long_df).head(20).to_string(index=False))
        return

    print(f"\n=== Extraction de la série {args.atc2} ({args.metrique}) ===")
    serie = agreger_par_atc2(long_df, args.atc2, metrique=args.metrique)
    csv_serie = outdir / f"serie_{args.atc2}.csv"
    serie.to_csv(csv_serie, index=False)
    print(f"{len(serie)} mois -> {csv_serie}")

    if len(serie) < 24:
        print(f"\n[attention] Seulement {len(serie)} mois disponibles. "
              "AutoETS a besoin d'au moins ~24 mois pour détecter une saisonnalité annuelle fiable. "
              "Ajoute plus de fichiers pour un backtest robuste.\n")

    print("\n=== Pipeline de prévision ===")
    fp.OUTDIR = outdir
    fp.HORIZON = args.horizon
    fp.N_FOLDS = args.n_folds
    fp.FREQ = "MS"

    # On réutilise directement le format déjà construit par agreger_par_atc2 :
    df = serie.rename(columns={"y": "y"}).copy()
    df["ds"] = df["date"]
    df["unique_id"] = "produit"
    df = df[["unique_id", "ds", "y"]]

    fp.visualiser_serie(df[["ds", "y"]], outdir)

    # AutoETS(season_length=12) exige au moins ~24 mois (2 cycles complets) pour tourner.
    if len(df) < 24:
        print(f"\n[stop] Seulement {len(df)} mois disponibles pour {args.atc2} : "
              "insuffisant pour un modèle avec saisonnalité annuelle (24 mois minimum). "
              "Ajoute des fichiers supplémentaires (années précédentes/suivantes) et relance.\n"
              f"Résultat partiel (exploration seule) disponible dans {outdir}/")
        return

    n_folds_effectif = min(args.n_folds, max(len(df) - 13, 0))
    if n_folds_effectif < 1:
        print("[attention] Pas assez de données pour un backtest robuste (il faut au moins ~13 mois "
              "au-delà des 24 nécessaires au modèle). Prédiction finale seule, sans validation.")
    else:
        bt = fp.backtest_rolling_origin(df, n_folds_effectif)
        print(bt.to_string(index=False))
        bt.to_csv(outdir / f"backtest_{args.atc2}.csv", index=False)
        if len(bt):
            print(f"\nWAPE moyen baseline : {bt['wape_baseline'].mean():.1%}")
            print(f"WAPE moyen modèle   : {bt['wape_modele'].mean():.1%}")

    forecast = fp.predire_futur(df, args.horizon)
    fp.visualiser_prediction(df[["ds", "y"]], forecast, outdir)
    forecast.to_csv(outdir / f"prevision_{args.atc2}.csv", index=False)
    print(f"\n=== Prévision {args.atc2} ({args.horizon} mois) ===")
    print(forecast[["ds", "SeasonalNaive", "AutoETS"]].to_string(index=False))
    print(f"\nTout est dans : {outdir}/")


if __name__ == "__main__":
    main()
