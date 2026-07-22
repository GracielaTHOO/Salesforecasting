"""Utilitaires partagés entre les scripts de ce dossier."""

import os
from pathlib import Path

import pandas as pd


def dossier_resultats():
    """Dossier resultats/<nom de la base> (PG_DBNAME), créé si besoin. Chaque
    base a ses propres sorties, jamais de nom de base codé en dur — partagé
    par tous les scripts (db_connector, segmentation, backtest, forecast_engine,
    run_forecast_officine) pour que ce soit toujours au même endroit."""
    nom_base = os.environ["PG_DBNAME"]
    d = Path(__file__).resolve().parent / "resultats" / nom_base
    d.mkdir(parents=True, exist_ok=True)
    return d


def densifier(ventes, id_series, date_fin):
    """Grille journalière complète (0 les jours sans vente) par id_serie, de sa
    première vente jusqu'à date_fin. Format statsforecast : unique_id, ds, y.

    Les valeurs négatives sont ramenées à 0 : Croston/TSB/ADIDA supposent une
    demande non-négative, et certains "articles" du LGO sont en réalité des
    lignes administratives systématiquement négatives (ex: "DIVERS POUR
    RECYCLAGE", une ligne d'éco-participation, pas un vrai produit vendu) —
    les y injecter fait diverger ces modèles (constaté : prévision à 10^24 sur
    la base "antilles"). Un produit réel avec un jour net négatif (retours >
    ventes ce jour-là) est traité comme "pas de demande nette ce jour", ce qui
    est une approximation raisonnable pour la prévision."""
    sous = ventes[ventes["id_serie"].isin(id_series)]
    blocs = []
    for uid, g in sous.groupby("id_serie"):
        idx = pd.date_range(g["date"].min(), date_fin, freq="D")
        s = g.set_index("date")["valeur"].reindex(idx, fill_value=0).clip(lower=0)
        blocs.append(pd.DataFrame({"unique_id": uid, "ds": idx, "y": s.values}))
    return pd.concat(blocs, ignore_index=True)
