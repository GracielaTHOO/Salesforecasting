"""
Backtest rolling-origin, vectorisé, par segment Syntetos-Boylan — sur un
échantillon représentatif avant tout engagement à l'échelle du catalogue
complet (~23k séries actives), conformément à la méthodologie du BRIEF.

Un seul modèle ne convient pas à tout le catalogue (voir segmentation.py) :
    smooth / erratic  -> AutoETS vs SeasonalNaive
    intermittent       -> CrostonSBA, TSB vs SeasonalNaive
    lumpy               -> TSB, ADIDA vs SeasonalNaive

StatsForecast.cross_validation() fait le rolling-origin nativement et de
façon vectorisée sur toutes les séries d'un même appel — c'est ce qui rend
le backtest praticable à ce volume.

WAPE calculé à 3 horizons cumulés à partir des mêmes prévisions
jour-par-jour (h=1..30) : jour suivant (h=1), semaine (somme h=1..7),
mois (somme h=1..30).

USAGE :
    python backtest_multiproduit.py
"""

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import ADIDA, AutoETS, CrostonSBA, SeasonalNaive, TSB

from db_connector import extraire_ventes_quotidiennes, get_engine
from segmentation import classer_series
from series_utils import densifier, dossier_resultats

N_PAR_SEGMENT = {"smooth": 72, "erratic": 12, "intermittent": 300, "lumpy": 200}
H = 30
N_WINDOWS = 3
STEP_SIZE = 30
SEED = 42

MODELES_PAR_SEGMENT = {
    "smooth": [SeasonalNaive(season_length=7), AutoETS(season_length=7)],
    "erratic": [SeasonalNaive(season_length=7), AutoETS(season_length=7)],
    "intermittent": [SeasonalNaive(season_length=7), CrostonSBA(), TSB(alpha_d=0.2, alpha_p=0.2)],
    "lumpy": [SeasonalNaive(season_length=7), TSB(alpha_d=0.2, alpha_p=0.2), ADIDA()],
}


def echantillonner(profils, n_par_segment=N_PAR_SEGMENT, seed=SEED):
    """Prend un échantillon par segment (poids nul aux segments à faible n <= taille dispo)."""
    parts = []
    for segment, n in n_par_segment.items():
        dispo = profils[profils["profil"] == segment]
        parts.append(dispo.sample(n=min(n, len(dispo)), random_state=seed))
    return pd.concat(parts, ignore_index=True)


def wape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true).sum()
    return np.nan if denom == 0 else np.abs(y_true - y_pred).sum() / denom


def agreger_horizons(cv, model_cols):
    """A partir des prévisions jour-par-jour (h=1..30) par (unique_id, cutoff),
    calcule les prévisions cumulées jour / semaine / mois et le WAPE associé."""
    cv = cv.sort_values(["unique_id", "cutoff", "ds"])
    cv["h"] = cv.groupby(["unique_id", "cutoff"]).cumcount() + 1

    lignes = []
    horizons = {"jour": (1, 1), "semaine": (1, 7), "mois": (1, 30)}
    for nom_h, (h_min, h_max) in horizons.items():
        fen = cv[(cv["h"] >= h_min) & (cv["h"] <= h_max)]
        agg = fen.groupby(["unique_id", "cutoff"]).agg(
            {**{"y": "sum"}, **{c: "sum" for c in model_cols}}
        ).reset_index()
        for c in model_cols:
            lignes.append({
                "horizon": nom_h,
                "modele": c,
                "wape": wape(agg["y"], agg[c]),
                "n_folds": len(agg),
            })
    return pd.DataFrame(lignes)


def executer_backtest(ventes, profils, date_fin):
    """Backtest rolling-origin par segment sur un échantillon représentatif.
    Retourne un DataFrame long : segment, horizon, modele, wape, n_folds.
    Réutilisable par n'importe quel script (pas seulement en CLI)."""
    echantillon = echantillonner(profils)
    print(echantillon["profil"].value_counts())

    resultats = []
    for segment, modeles in MODELES_PAR_SEGMENT.items():
        ids = echantillon.loc[echantillon["profil"] == segment, "id_serie"]
        if ids.empty:
            continue
        df_dense = densifier(ventes, ids, date_fin)

        longueur_min = H * N_WINDOWS + 60
        longueurs = df_dense.groupby("unique_id").size()
        ids_ok = longueurs[longueurs >= longueur_min].index
        n_ecartes = len(ids) - len(ids_ok)
        df_dense = df_dense[df_dense["unique_id"].isin(ids_ok)]
        print(f"\n--- Segment {segment} ({len(ids_ok)} séries, {n_ecartes} écartées "
              f"pour historique < {longueur_min} j) ---")
        if df_dense.empty:
            continue

        sf = StatsForecast(models=modeles, freq="D", n_jobs=-1)
        cv = sf.cross_validation(df=df_dense, h=H, n_windows=N_WINDOWS, step_size=STEP_SIZE)
        cv = cv.reset_index()
        model_cols = [m.__class__.__name__ for m in modeles]

        res_segment = agreger_horizons(cv, model_cols)
        res_segment.insert(0, "segment", segment)
        resultats.append(res_segment)
        print(res_segment.pivot(index="modele", columns="horizon", values="wape").round(3))

    return pd.concat(resultats, ignore_index=True)


if __name__ == "__main__":
    engine = get_engine()
    print("Extraction des ventes...")
    ventes = extraire_ventes_quotidiennes(engine)
    date_fin = ventes["date"].max()

    print("Segmentation...")
    profils = classer_series(ventes, date_fin=date_fin)

    print("Échantillonnage représentatif par segment...")
    resultats = executer_backtest(ventes, profils, date_fin)

    out = dossier_resultats() / "backtest_resultats.csv"
    resultats.to_csv(out, index=False)
    print(f"\n[ok] export -> {out}")
