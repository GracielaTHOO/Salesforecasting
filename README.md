# Sales forecasting

Prévision de séries temporelles de ventes, exploré sur trois jeux de données :

- **Officines LGO** (`Code/forecast_officine/`) — prévision jour/semaine/mois par
  produit à partir de la vraie base PostgreSQL d'une officine (données terrain, pas
  publiques), segmentation Syntetos-Boylan + Croston/TSB/ADIDA pour l'intermittence.
  Voir `Code/forecast_officine/README.md` pour l'usage.
- **Medic'AM** (`Code/archive/`) — prévision des remboursements de médicaments en
  France par classe ATC2, avec `statsforecast` (SeasonalNaive vs AutoETS).
- **M5 Forecasting** (`Code/`) — exploration et prévision des ventes journalières
  Walmart (10 magasins, 30 490 séries produit x magasin), avec un backtest
  MSTL/AutoETS par magasin et un modèle global LightGBM.

## Structure

```
Code/
  forecast_officine/              Prévision par officine sur base LGO réelle (voir son README)
    run_forecast_officine.py      Script à lancer : connexion -> segmentation -> prévision -> rapport
    resultats/<nom_de_base>/      Sorties par officine (non versionné)
  eda_m5.py                      Exploration du dataset M5 (hiérarchie, saisonnalité,
                                  intermittence, prix) -> Code/eda_output/
  backtest_annual_stores.py      Backtest annuel par magasin (SeasonalNaive vs MSTL+AutoETS)
  ml_lightgbm_forecast.py        Modèle global LightGBM (objectif tweedie) sur toutes les séries
  GUIDE_ALGORITHMES_SERIES_TEMPORELLES.md   Notes sur le choix des algorithmes
  archive/                       Pipeline Medic'AM (premier jeu de données exploré)
    load_medicam.py              Parsing des fichiers Excel Medic'AM -> format long
    forecast_pipeline.py         Pipeline générique (exploration, backtest, prévision)
    run_forecast_medicam.py      Orchestration bout-en-bout pour une classe ATC2
    controle_independant.py      Recalcul indépendant du WAPE/biais à partir d'un export CSV
    README.md                    Détails d'usage du pipeline Medic'AM

Data/                            Non versionné (voir ci-dessous)
```

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
```

## Données

Le dossier `Data/` n'est pas versionné (trop volumineux — ~1 Go). À reconstituer localement :

- **M5 Forecasting** (`Data/M5 Forecast/`) : `calendar.csv`, `sales_train_evaluation.csv`,
  `sales_train_validation.csv`, `sell_prices.csv` — dataset public de la compétition
  Kaggle [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy).
- **Medic'AM** (`Data/*.xls`) : fichiers "par type de prescripteur, série mensuelle"
  téléchargeables sur [data.ameli.fr](https://data.ameli.fr).
- **Officines LGO** : pas un fichier, une connexion PostgreSQL — voir `.env` ci-dessous
  et `Code/forecast_officine/README.md`.

## `.env` (officines LGO uniquement, gitignoré)

```
PG_USER=...
PG_PASSWORD=...
PG_HOST=...
PG_PORT=5432
PG_DBNAME=nom_de_la_base_de_l_officine
#DATE_FIN_OVERRIDE=AAAA-MM-JJ   # seulement si le script signale un export figé sur cette base
```

## Usage rapide

```bash
# Officine LGO : connexion -> segmentation -> prévision jour/semaine/mois -> rapport HTML
python "Code/forecast_officine/run_forecast_officine.py" --backtest

# Exploration M5 -> Code/eda_output/
python Code/eda_m5.py

# Backtest annuel par magasin (M5)
python Code/backtest_annual_stores.py

# Modèle global LightGBM (M5)
python Code/ml_lightgbm_forecast.py

# Pipeline Medic'AM (voir Code/archive/README.md pour le détail)
python Code/archive/run_forecast_medicam.py --files "Data/*.xls" --atc2 R05 --horizon 6
```

## Points d'attention

- Toujours comparer un modèle à sa baseline naïve (WAPE) — un modèle qui ne bat pas
  la baseline n'est pas retenu.
- Validation en rolling-origin uniquement, jamais de split aléatoire sur une série
  temporelle (fuite de données).
- Les sorties générées (`Code/eda_output/`, `Code/archive/resultats_*/`) ne sont pas
  versionnées ; elles se régénèrent en relançant les scripts.
