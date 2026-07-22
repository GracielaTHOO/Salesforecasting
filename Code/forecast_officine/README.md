# Prévision de ventes par officine (LGO)

Connecte la base PostgreSQL du LGO d'une officine, segmente le catalogue
(Syntetos-Boylan), et prévoit les ventes jour / semaine / mois par produit.
Voir `BRIEF_sales_forecasting_LGO.md` pour l'objectif final (suggestion de
commande automatique) et la méthodologie complète.

## Fichiers

- **`run_forecast_officine.py`** — **le script à lancer**, orchestre tout le reste.
- `db_connector.py` — connexion `.env`, extraction des ventes, référentiel produit,
  détection automatique d'un export figé (`verifier_fraicheur_donnees`).
- `segmentation.py` — classification ADI/CV² (Syntetos-Boylan : smooth / erratic /
  intermittent / lumpy).
- `backtest_multiproduit.py` — backtest rolling-origin par segment (WAPE, modèle vs
  baseline SeasonalNaive) sur un échantillon représentatif.
- `forecast_engine.py` — prévision finale (modèle choisi par segment × horizon).
- `rapport.py` — génère le rapport HTML (graphiques + chiffres clés).
- `series_utils.py` — utilitaires partagés (grille journalière dense, dossier de
  sortie par base).

## Configuration (`.env`, à la racine du repo)

```
PG_USER=...
PG_PASSWORD=...
PG_HOST=...
PG_PORT=5432
PG_DBNAME=nom_de_la_base_de_l_officine

# Optionnel, seulement si verifier_fraicheur_donnees() détecte un export figé
# sur CETTE base (voir le message [attention] au lancement) :
#DATE_FIN_OVERRIDE=AAAA-MM-JJ
```

`.env` est gitignoré — jamais commité. Le même code fonctionne pour n'importe
quelle officine : il suffit de changer `PG_DBNAME` (et `PG_HOST` si la base
n'est pas sur le même serveur) et de relancer. Rien n'est codé en dur pour une
officine en particulier.

## Usage rapide

```bash
cd "Code/forecast_officine"
pip install -r ../../requirements.txt   # sqlalchemy, psycopg2-binary, python-dotenv, statsforecast...

# 1ère connexion à une NOUVELLE base : --backtest revalide le choix de modèle
# par segment sur CETTE officine avant de faire confiance à la prévision
# (calibré à l'origine sur la base "europe" — pas garanti ailleurs).
python run_forecast_officine.py --backtest

# Usage courant (base déjà validée) : plus rapide, pas de backtest.
python run_forecast_officine.py

# Prévision d'un seul produit (recherche libre dans le libellé) :
python run_forecast_officine.py --produit doliprane
```

Résultats dans `resultats/<PG_DBNAME>/` (gitignoré, régénéré à chaque run) :
- `previsions.csv` — id_serie, libellé, segment, prévision jour/semaine/mois pour
  tout le catalogue actif.
- `rapport.html` — **à ouvrir dans un navigateur** : chiffres clés, répartition du
  catalogue par segment, top produits, backtest modèle vs baseline si `--backtest`.
- `backtest_resultats.csv` — WAPE détaillé par segment/horizon/modèle, si `--backtest`.

Temps d'exécution : quelques secondes à ~1 minute pour un catalogue de la taille
de "europe" (~20-30k articles actifs). `--backtest` ajoute ~1-2 minutes.

## Points d'attention connus

- **Pas de troncature de date par défaut.** Si la base semble avoir un export figé
  ou une rupture d'activité (le script imprime `[attention] ...` et le rapport
  affiche un badge), vérifier le volume mensuel réel avant de faire confiance
  aveuglément à la prévision :
  ```python
  ventes.groupby(ventes['date'].dt.to_period('M'))['valeur'].sum()
  ```
  La détection automatique suppose **une seule** rupture nette ; une base avec
  plusieurs épisodes de rupture (ex: officine fermée puis sursauts erratifs) peut
  donner un résultat basé sur une fenêtre de segmentation presque vide sans que le
  nombre d'articles classés (affiché au lancement) ne le rende évident — comparer
  ce nombre au total d'articles vendus extraits juste avant.
- **Les "articles" systématiquement en quantité négative** (lignes administratives type
  éco-participation/recyclage, pas de vrais produits) faisaient diverger les modèles
  Croston/TSB/ADIDA (constaté : prévision à 10^24 sur "antilles"). Corrigé dans
  `series_utils.densifier()` (les valeurs négatives sont ramenées à 0) + un garde-fou
  dans `forecast_engine.py` qui plafonne toute prévision à 10x le pire jour observé.
  Si un nombre aberrant réapparaît en tête de `previsions.csv` (trié par
  `prevision_mois` décroissant, donc toujours visible en premier), inspecter
  l'historique brut du produit avant de creuser ailleurs.
- **Toujours comparer un modèle à sa baseline naïve (WAPE)** — un modèle qui ne bat
  pas SeasonalNaive n'est pas retenu. Rolling-origin uniquement, jamais de split
  aléatoire sur une série temporelle.
- **Pas de CIP13** sur la base "europe" testée (table de mapping vide) : l'identifiant
  produit est l'ID interne LGO (`article.serial`). À revérifier si besoin de croiser
  avec Medic'AM.
- Le choix de modèle par segment (AutoETS / TSB / ADIDA) a été calibré sur "europe" —
  relancer avec `--backtest` avant de faire confiance à une nouvelle officine.

## Prochaines pistes (voir BRIEF)

- Stock de sécurité / point de commande à partir de ces prévisions (le brief demande
  une distribution, pas juste un point — actuellement le moteur ne sort qu'une
  moyenne ponctuelle par horizon, pas d'intervalle d'incertitude).
- Valider la distribution de segments et les choix de modèle sur une seconde
  officine réellement active (testé sur "monistrol" le 2026-07-22 : officine à
  l'arrêt depuis janvier 2025, pas un cas de validation utilisable).
