"""
Prévision finale multi-horizon (jour / semaine / mois) par produit, sur
l'ensemble du catalogue actif d'une officine.

Modèle retenu par segment x horizon, choisi sur la base du backtest
rolling-origin réel (voir backtest_multiproduit.py -> backtest_resultats.csv,
WAPE sur échantillon représentatif) :
    smooth / erratic   -> AutoETS   (bat SeasonalNaive sur les 3 horizons)
    intermittent        -> TSB       (bat CrostonSBA et SeasonalNaive)
    lumpy                -> TSB (jour/semaine), ADIDA (mois : net gain vs TSB)
    inactif_ou_rare     -> pas de modèle, prévision = 0 (trop peu de ventes
                           récentes pour qu'un modèle soit fiable)

Un seul fit par segment, horizon h=30 jours : jour = h1, semaine =
somme(h1..7), mois = somme(h1..30) — pas besoin de refitter par granularité.

USAGE :
    python forecast_engine.py
"""

import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import ADIDA, AutoETS, TSB

from db_connector import charger_referentiel_articles, extraire_ventes_quotidiennes, get_engine
from segmentation import classer_series
from series_utils import densifier

H = 30
LONGUEUR_MIN_HISTORIQUE = 150  # jours ; sous ce seuil, prévision = 0 (pas de fit fiable)

MODELES_PAR_SEGMENT = {
    "smooth": [AutoETS(season_length=7)],
    "erratic": [AutoETS(season_length=7)],
    "intermittent": [TSB(alpha_d=0.2, alpha_p=0.2)],
    "lumpy": [TSB(alpha_d=0.2, alpha_p=0.2), ADIDA()],
}

COLONNE_RETENUE_PAR_HORIZON = {
    "smooth": {"jour": "AutoETS", "semaine": "AutoETS", "mois": "AutoETS"},
    "erratic": {"jour": "AutoETS", "semaine": "AutoETS", "mois": "AutoETS"},
    "intermittent": {"jour": "TSB", "semaine": "TSB", "mois": "TSB"},
    "lumpy": {"jour": "TSB", "semaine": "TSB", "mois": "ADIDA"},
}

HORIZONS = {"jour": (1, 1), "semaine": (1, 7), "mois": (1, 30)}


def prevoir_segment(ventes, ids, date_fin, segment):
    df_dense = densifier(ventes, ids, date_fin)

    longueurs = df_dense.groupby("unique_id").size()
    volumes = df_dense.groupby("unique_id")["y"].sum()
    # historique trop court, ou aucune demande positive (ex: lignes admin
    # systématiquement négatives, ramenées à 0 par densifier()) -> pas de fit,
    # laissé à 0 par le bucket "manquants" de prevoir_catalogue()
    ids_ok = longueurs[(longueurs >= LONGUEUR_MIN_HISTORIQUE) & (volumes > 0)].index
    df_dense = df_dense[df_dense["unique_id"].isin(ids_ok)]
    if df_dense.empty:
        return pd.DataFrame(columns=["id_serie", "prevision_jour", "prevision_semaine", "prevision_mois", "segment"])

    sf = StatsForecast(models=MODELES_PAR_SEGMENT[segment], freq="D", n_jobs=-1)
    fc = sf.forecast(df=df_dense, h=H).reset_index()
    fc = fc.sort_values(["unique_id", "ds"])
    fc["h"] = fc.groupby("unique_id").cumcount() + 1

    colonnes = COLONNE_RETENUE_PAR_HORIZON[segment]
    sortie = None
    for nom_h, (h_min, h_max) in HORIZONS.items():
        fen = fc[(fc["h"] >= h_min) & (fc["h"] <= h_max)]
        agg = fen.groupby("unique_id")[colonnes[nom_h]].sum().rename(f"prevision_{nom_h}")
        sortie = agg.to_frame() if sortie is None else sortie.join(agg.to_frame(), how="outer")

    # Garde-fou : une prévision ne devrait jamais dépasser de très loin le
    # pire jour jamais observé pour ce produit (protège contre toute autre
    # divergence numérique non anticipée d'un modèle, pas seulement la cause
    # déjà corrigée dans densifier()).
    plafond_jour = df_dense.groupby("unique_id")["y"].max().reindex(sortie.index).fillna(0)
    sortie["prevision_jour"] = sortie["prevision_jour"].clip(upper=plafond_jour * 10)
    sortie["prevision_semaine"] = sortie["prevision_semaine"].clip(upper=plafond_jour * 7 * 10)
    sortie["prevision_mois"] = sortie["prevision_mois"].clip(upper=plafond_jour * 30 * 10)

    sortie = sortie.reset_index().rename(columns={"unique_id": "id_serie"})
    sortie["segment"] = segment
    return sortie


def prevoir_catalogue(ventes, profils, date_fin=None):
    date_fin = pd.Timestamp(date_fin or ventes["date"].max())
    resultats = []
    for segment in MODELES_PAR_SEGMENT:
        ids = profils.loc[profils["profil"] == segment, "id_serie"]
        if ids.empty:
            continue
        print(f"Prévision segment {segment} ({len(ids)} séries)...")
        resultats.append(prevoir_segment(ventes, ids, date_fin, segment))

    catalogue = pd.concat(resultats, ignore_index=True)

    # séries "inactif_ou_rare" + séries écartées pour historique trop court -> prévision 0
    tous_ids = profils["id_serie"]
    manquants = tous_ids[~tous_ids.isin(catalogue["id_serie"])]
    if len(manquants):
        zero = pd.DataFrame({
            "id_serie": manquants.values,
            "prevision_jour": 0.0,
            "prevision_semaine": 0.0,
            "prevision_mois": 0.0,
            "segment": profils.set_index("id_serie").loc[manquants, "profil"].values,
        })
        catalogue = pd.concat([catalogue, zero], ignore_index=True)

    for c in ["prevision_jour", "prevision_semaine", "prevision_mois"]:
        catalogue[c] = catalogue[c].clip(lower=0)  # une prévision de vente négative n'a pas de sens

    return catalogue.sort_values("prevision_mois", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from series_utils import dossier_resultats

    engine = get_engine()
    print("Extraction des ventes...")
    ventes = extraire_ventes_quotidiennes(engine)
    date_fin = ventes["date"].max()

    print("Segmentation...")
    profils = classer_series(ventes, date_fin=date_fin)

    catalogue = prevoir_catalogue(ventes, profils, date_fin=date_fin)

    ref = charger_referentiel_articles(engine)
    catalogue = catalogue.merge(ref[["id_serie", "libelle"]], on="id_serie", how="left")

    out = dossier_resultats() / "previsions.csv"
    catalogue.to_csv(out, index=False)
    print(f"\n[ok] {len(catalogue)} articles prévus -> {out}")
    print(catalogue.head(15)[["id_serie", "libelle", "segment", "prevision_jour",
                               "prevision_semaine", "prevision_mois"]].to_string(index=False))
