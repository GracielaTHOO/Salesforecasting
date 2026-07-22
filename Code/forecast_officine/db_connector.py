"""
Connecteur base de données LGO (PostgreSQL) — extrait les ventes réelles
d'une officine et les transforme au format standard (id_serie, date, valeur,
métadonnées produit) attendu par le pipeline de prévision (voir BRIEF).

Identifiants de connexion lus depuis .env (PG_USER, PG_PASSWORD, PG_HOST,
PG_PORT, PG_DBNAME) — jamais en dur dans le code, jamais commités.

Notes sur le schéma réel, valables pour toute base LGO (constatées sur la
base d'exemple "europe", explorée le 2026-07-22 — le schéma étant identique
d'une officine à l'autre, ces notes s'appliquent en principe partout) :
- Base mono-officine : aucune table/colonne officine dans le schéma. La
  dimension officine est la connexion elle-même (pas besoin de la gérer
  en SQL tant qu'on travaille base par base).
- Identifiant produit natif : article.serial (= lignevente.serialarticle).
  Pas de CIP13 exploitable : la table censée le fournir (remonteprixphstat,
  serialarticle -> cip13) est vide (0 ligne) sur cette base.
- vente.etat='V' = ventes validées, seul filtre fiable pour la demande
  réelle (confirmé empiriquement, pas juste supposé) :
    - 'R' (retours) et 'G' : quantités quasi 100% négatives -> retours/reprises.
    - 'A' : notes explicites "en attente réception", "rupture à livrer dès
      réception" -> ventes non finalisées, pas de la demande réalisée.
    - 'S' : volume négligeable (4 lignes).
- Cas rencontré sur la base "europe" (peut ou non se reproduire ailleurs) :
  c'était un instantané figé, pas une base vivante — vente.inserttime,
  article.updatetime et les autres tables d'activité s'arrêtaient toutes le
  2025-08-28/29, avec des ventes datées après cette fenêtre qui étaient des
  artefacts du snapshot, pas de vraies ventes. Ce n'est PAS supposé être
  vrai sur une autre base : par défaut aucune troncature n'est appliquée
  (date_fin=None -> toutes les ventes jusqu'à la plus récente en base).
  Si une base présente le même symptôme, fixer DATE_FIN_OVERRIDE dans son
  .env (voir plus bas) plutôt que coder une date en dur ici.

USAGE :
    from db_connector import get_engine, extraire_ventes_quotidiennes, charger_referentiel_articles

    engine = get_engine()
    ventes = extraire_ventes_quotidiennes(engine)   # id_serie, date, valeur
    ref = charger_referentiel_articles(engine)      # id_serie, libelle, ...
"""

import os

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text

load_dotenv()

# Optionnel, par base : date au-delà de laquelle les données sont jugées non
# fiables (ex: fin d'un export figé) et doivent être ignorées. Absent par
# défaut -> pas de troncature, on utilise tout l'historique disponible.
# Voir verifier_fraicheur_donnees() pour détecter automatiquement ce cas.
DATE_FIN_OVERRIDE = os.environ.get("DATE_FIN_OVERRIDE")


def get_engine():
    url = (
        f"postgresql+psycopg2://{os.environ['PG_USER']}:{os.environ['PG_PASSWORD']}"
        f"@{os.environ['PG_HOST']}:{os.environ['PG_PORT']}/{os.environ['PG_DBNAME']}"
    )
    return create_engine(url)


def extraire_ventes_quotidiennes(engine, date_debut=None, date_fin=None):
    """Ventes journalières validées par article.

    date_fin=None (par défaut) : pas de troncature, utilise DATE_FIN_OVERRIDE
    (.env) si défini pour cette base, sinon toutes les ventes disponibles.

    Retourne un DataFrame long : id_serie (= article.serial), date, valeur
    (somme des quantités vendues ce jour-là) — prêt à ré-agréger à la
    granularité voulue (semaine...) et à segmenter (ADI/CV²) pour le
    pipeline de prévision.
    """
    date_fin = date_fin or DATE_FIN_OVERRIDE
    where_debut = "AND v.datevente >= :date_debut" if date_debut else ""
    where_fin = "AND v.datevente <= :date_fin" if date_fin else ""
    query = text(f"""
        SELECT
            lv.serialarticle AS id_serie,
            v.datevente AS date,
            SUM(lv.quantite) AS valeur
        FROM lignevente lv
        JOIN vente v ON v.serial = lv.serialvente
        WHERE v.etat = 'V'
          AND lv.serialarticle IS NOT NULL
          {where_debut}
          {where_fin}
        GROUP BY lv.serialarticle, v.datevente
    """)
    params = {}
    if date_debut:
        params["date_debut"] = date_debut
    if date_fin:
        params["date_fin"] = date_fin
    df = pd.read_sql(query, engine, params=params)
    df["date"] = pd.to_datetime(df["date"])
    df["id_serie"] = df["id_serie"].astype("int64")
    return df.sort_values(["id_serie", "date"]).reset_index(drop=True)


def verifier_fraicheur_donnees(ventes, seuil_fraction=0.5, marge_recente_jours=45):
    """Détecte un export figé (cas "europe") : cherche la dernière date où le
    volume glissant sur 30 jours est encore "normal" (>= seuil_fraction du
    niveau médian observé sur toute l'historique). Si cette date est
    nettement antérieure à la dernière date présente en base, alerte (sans
    rien modifier) et suggère la date à utiliser comme DATE_FIN_OVERRIDE.
    Une baisse progressive normale (produit en fin de vie, saisonnalité) ne
    déclenche pas l'alerte : seule une chute nette et durable le fait.
    A appeler après extraction, avant de faire confiance aux données
    récentes pour la segmentation ou la prévision."""
    par_jour = ventes.groupby("date")["valeur"].sum()
    idx = pd.date_range(par_jour.index.min(), par_jour.index.max(), freq="D")
    par_jour = par_jour.reindex(idx, fill_value=0)

    roulant = par_jour.rolling(30, min_periods=30).sum()
    niveau_normal = roulant.median()
    fin_reelle = par_jour.index.max()

    if pd.isna(niveau_normal) or niveau_normal == 0:
        return fin_reelle

    normal = roulant[roulant >= niveau_normal * seuil_fraction]
    if normal.empty:
        return fin_reelle
    derniere_date_normale = normal.index.max()

    if (fin_reelle - derniere_date_normale).days > marge_recente_jours:
        print(
            f"[attention] Le volume de vente glissant (30 j) retombe sous "
            f"{seuil_fraction:.0%} de son niveau médian après le "
            f"{derniere_date_normale.date()}, alors que les données vont jusqu'au "
            f"{fin_reelle.date()}. Ressemble à un export figé plutôt qu'à un vrai "
            f"déclin d'activité — à vérifier ; au besoin fixer "
            f"DATE_FIN_OVERRIDE={derniere_date_normale.date()} dans .env."
        )
    return derniere_date_normale if (fin_reelle - derniere_date_normale).days > marge_recente_jours else fin_reelle


def charger_referentiel_articles(engine):
    """Référentiel produit : id_serie, libelle, famille, prix de vente TTC."""
    query = text("""
        SELECT serial AS id_serie, libellearticle AS libelle,
               serialfamille, prixventettc
        FROM article
    """)
    return pd.read_sql(query, engine)


if __name__ == "__main__":
    from series_utils import dossier_resultats

    engine = get_engine()
    ventes = extraire_ventes_quotidiennes(engine)
    ref = charger_referentiel_articles(engine)

    print(
        f"[ok] {len(ventes)} lignes (id_serie x jour), "
        f"{ventes['id_serie'].nunique()} articles distincts vendus, "
        f"{ventes['date'].min().date()} -> {ventes['date'].max().date()}"
    )

    outdir = dossier_resultats()
    ventes.to_csv(outdir / "ventes_quotidiennes.csv", index=False)
    ref.to_csv(outdir / "referentiel_articles.csv", index=False)
    print(f"[ok] export -> {outdir / 'ventes_quotidiennes.csv'}, {outdir / 'referentiel_articles.csv'}")
