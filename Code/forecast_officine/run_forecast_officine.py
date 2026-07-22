"""
LE script à lancer quand on branche (ou reconnecte) une base LGO d'officine :
connexion (.env) -> extraction des ventes -> contrôle de fraîcheur ->
segmentation Syntetos-Boylan -> (optionnel) backtest de validation des
modèles -> prévision jour / semaine / mois par produit -> rapport HTML
(graphiques + chiffres clés, à ouvrir dans un navigateur).

Le schéma LGO est identique d'une officine à l'autre (mono-officine par
base) : ce script est générique, il suffit de pointer .env vers la bonne
base (PG_HOST/PG_DBNAME/...) pour l'utiliser sur une autre officine.

USAGE :
    python run_forecast_officine.py                        # catalogue complet + rapport
    python run_forecast_officine.py --backtest              # + valide les modèles sur cette base
    python run_forecast_officine.py --produit doliprane     # prévision d'un seul produit

La première fois qu'on connecte une NOUVELLE base, lancer avec --backtest :
les choix de modèle par segment ont été calibrés sur une base d'exemple et
doivent être revalidés avant de faire confiance aux prévisions d'une autre
officine (catalogue, volumes, historique disponible peuvent différer).

Chaque base a ses propres résultats dans resultats/<nom de la base>/
(voir series_utils.dossier_resultats) — rien n'est jamais codé en dur pour
une officine en particulier, tout vient de .env (PG_DBNAME).
"""

import argparse
import os
from pathlib import Path

from backtest_multiproduit import executer_backtest
from db_connector import (
    charger_referentiel_articles,
    extraire_ventes_quotidiennes,
    get_engine,
    verifier_fraicheur_donnees,
)
from forecast_engine import prevoir_catalogue
from rapport import generer_rapport
from segmentation import classer_series
from series_utils import dossier_resultats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--produit", default=None,
                         help="Filtre le résultat affiché à un produit (recherche libre dans le libellé)")
    parser.add_argument("--outdir", default=None,
                         help="Dossier de sortie (par défaut : resultats/<nom de la base>)")
    parser.add_argument("--backtest", action="store_true",
                         help="Revalide le choix de modèle par segment sur cette base avant de prévoir "
                              "(recommandé à la première connexion d'une nouvelle officine)")
    args = parser.parse_args()

    engine = get_engine()
    nom_base = os.environ["PG_DBNAME"]
    outdir = Path(args.outdir) if args.outdir else dossier_resultats()
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"=== Officine : base '{nom_base}' ===")
    print("Extraction des ventes...")
    ventes = extraire_ventes_quotidiennes(engine)
    date_fin = ventes["date"].max()
    print(f"{ventes['id_serie'].nunique()} articles vendus, historique jusqu'au {date_fin.date()}")

    date_fin_fiable = verifier_fraicheur_donnees(ventes)
    alerte_fraicheur = None
    if date_fin_fiable < date_fin:
        alerte_fraicheur = (
            f"Données récentes suspectes (chute de volume après le {date_fin_fiable.date()}) — "
            f"prévisions basées sur l'historique jusqu'à cette date, pas jusqu'au {date_fin.date()}."
        )
        date_fin = date_fin_fiable

    print("Segmentation Syntetos-Boylan...")
    profils = classer_series(ventes, date_fin=date_fin)
    print(profils["profil"].value_counts().to_string())

    backtest_df = None
    if args.backtest:
        print("\nBacktest de validation des modèles (échantillon représentatif)...")
        backtest_df = executer_backtest(ventes, profils, date_fin)
        backtest_df.to_csv(outdir / "backtest_resultats.csv", index=False)

    print("\nPrévision jour / semaine / mois par produit...")
    catalogue = prevoir_catalogue(ventes, profils, date_fin=date_fin)

    ref = charger_referentiel_articles(engine)
    catalogue = catalogue.merge(ref[["id_serie", "libelle"]], on="id_serie", how="left")
    catalogue = catalogue[["id_serie", "libelle", "segment",
                            "prevision_jour", "prevision_semaine", "prevision_mois"]]

    out = outdir / "previsions.csv"
    catalogue.to_csv(out, index=False)
    print(f"\n[ok] {len(catalogue)} articles -> {out}")

    rapport = generer_rapport(outdir, nom_base, date_fin.date(), profils, catalogue,
                               backtest_df=backtest_df, alerte_fraicheur=alerte_fraicheur)
    print(f"[ok] rapport visuel -> {rapport}")

    affichage = catalogue.round({"prevision_jour": 2, "prevision_semaine": 1, "prevision_mois": 1})
    if args.produit:
        trouve = affichage[affichage["libelle"].str.contains(args.produit, case=False, na=False)]
        print(f"\n=== Résultat pour '{args.produit}' ({len(trouve)} correspondance(s)) ===")
        print(trouve.to_string(index=False))
    else:
        print("\n=== Top 15 produits (prévision mensuelle) ===")
        print(affichage.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
