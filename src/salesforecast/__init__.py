"""Prévision des ventes journalières sur le jeu M5 (Walmart).

Modules :
    data          chargement M5 + générateur de données synthétiques au même format
    metrics       WAPE, biais, bootstrap apparié
    features      features décalées sans fuite (lags / moyennes mobiles)
    backtest      backtest annuel par magasin (SeasonalNaive vs MSTL)
    global_model  modèle global LightGBM, prévision directe à 28 jours
    eda           exploration du jeu de données
"""

__version__ = "1.0.0"
