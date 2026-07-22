"""
Segmentation Syntetos-Boylan des séries de vente (ADI, CV²).

Classe chaque produit selon la régularité et la variabilité de sa demande,
pour orienter le choix de modèle de prévision (voir BRIEF_sales_forecasting_LGO.md,
section "Segmentation à ajouter").

- ADI (Average Demand Interval) : nombre moyen de jours entre deux jours de
  vente non nulle, sur une fenêtre récente glissante (par défaut 12 mois).
  Fenêtre glissante plutôt que tout l'historique : un catalogue officine vit
  (arrêts, nouveautés), l'ADI doit refléter le régime de demande actuel, pas
  diluer un produit récent avec des mois où il n'existait pas encore.
- CV² (coefficient de variation au carré) : variabilité de la quantité
  vendue les jours où il y a eu vente = (écart-type / moyenne)².

Seuils Syntetos-Boylan (ADI=1.32, CV²=0.49) :
    Smooth        ADI<1.32  CV²<0.49
    Erratic       ADI<1.32  CV²>=0.49
    Intermittent  ADI>=1.32 CV²<0.49
    Lumpy         ADI>=1.32 CV²>=0.49

USAGE :
    from segmentation import classer_series
    profils = classer_series(ventes)   # id_serie, adi, cv2, profil, ...
"""

import pandas as pd

FENETRE_JOURS = 365
MIN_VENTES_FENETRE = 2  # sous ce seuil, CV² non estimable -> profil "inactif_ou_rare"


def classer_series(ventes, date_fin=None, fenetre_jours=FENETRE_JOURS):
    """ventes : DataFrame id_serie, date, valeur (1 ligne par jour où il y a eu
    vente, valeur = quantité vendue ce jour-là).

    Retourne un DataFrame avec une ligne par id_serie : adi, cv2, profil,
    n_ventes (nb de jours de vente dans la fenêtre), quantite_totale.
    """
    date_fin = pd.Timestamp(date_fin or ventes["date"].max())
    date_debut_fenetre = date_fin - pd.Timedelta(days=fenetre_jours - 1)

    recent = ventes[(ventes["date"] >= date_debut_fenetre) & (ventes["date"] <= date_fin)]

    g = recent.groupby("id_serie")
    stats = g.agg(
        n_ventes=("valeur", "size"),
        quantite_totale=("valeur", "sum"),
        quantite_moyenne=("valeur", "mean"),
        quantite_ecart_type=("valeur", "std"),
        premiere_vente_fenetre=("date", "min"),
    ).reset_index()

    jours_observes = (date_fin - stats["premiere_vente_fenetre"]).dt.days + 1
    stats["adi"] = jours_observes / stats["n_ventes"]
    stats["cv2"] = (stats["quantite_ecart_type"] / stats["quantite_moyenne"]) ** 2

    def profil(row):
        if row["n_ventes"] < MIN_VENTES_FENETRE:
            return "inactif_ou_rare"
        cv2 = row["cv2"] if pd.notna(row["cv2"]) else 0.0
        if row["adi"] < 1.32 and cv2 < 0.49:
            return "smooth"
        if row["adi"] < 1.32 and cv2 >= 0.49:
            return "erratic"
        if row["adi"] >= 1.32 and cv2 < 0.49:
            return "intermittent"
        return "lumpy"

    stats["profil"] = stats.apply(profil, axis=1)
    stats["cv2"] = stats["cv2"].fillna(0.0)
    return stats.drop(columns=["premiere_vente_fenetre"]).sort_values(
        "quantite_totale", ascending=False
    ).reset_index(drop=True)


if __name__ == "__main__":
    from db_connector import get_engine, extraire_ventes_quotidiennes
    from series_utils import dossier_resultats

    engine = get_engine()
    ventes = extraire_ventes_quotidiennes(engine)
    profils = classer_series(ventes)

    print(f"[ok] {len(profils)} articles vendus sur la fenêtre récente ({FENETRE_JOURS} j)")
    compte = profils["profil"].value_counts()
    part_volume = profils.groupby("profil")["quantite_totale"].sum() / profils["quantite_totale"].sum()
    resume = pd.DataFrame({
        "n_articles": compte,
        "part_articles_%": (compte / compte.sum() * 100).round(1),
        "part_volume_%": (part_volume * 100).round(1),
    }).sort_values("n_articles", ascending=False)
    print(resume)

    out = dossier_resultats() / "profils.csv"
    profils.to_csv(out, index=False)
    print(f"[ok] export -> {out}")
