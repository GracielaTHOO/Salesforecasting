# Pipeline de prévision des ventes — Pharmacie / Santé

## Fichiers

- **`load_medicam.py`** — transforme les fichiers Excel Medic'AM (format large, 1 ligne
  par CIP13 x colonnes mensuelles) en format long, et permet de consolider plusieurs
  fichiers semestriels/annuels en une série continue. Détecte automatiquement le bon
  onglet quel que soit le millésime (2022, 2023, 2024, 2025...).

- **`forecast_pipeline.py`** — pipeline générique : prend un CSV à 2 colonnes
  (`date`, `y`), fait l'exploration (saisonnalité), un backtest rolling-origin
  (baseline SeasonalNaive vs AutoETS), calcule le WAPE et le biais signé, et produit
  une prévision finale avec intervalle de confiance à 80 %.

- **`run_forecast_medicam.py`** — orchestration bout-en-bout : fichiers Medic'AM →
  série mensuelle pour une classe ATC2 donnée → pipeline de prévision complet.

- **`controle_independant.py`** — script de contrôle indépendant (recalcul WAPE,
  biais, alertes automatiques sur fuite de données / modèle plat) à partir d'un
  export CSV (`date, fold, y_true, y_pred`), utile pour vérifier les résultats de
  quelqu'un d'autre sans dépendre de son code.

## Usage rapide

```bash
pip install pandas numpy matplotlib statsforecast openpyxl xlrd

# 1. Explorer les classes ATC2 disponibles dans tes fichiers
python load_medicam.py data/*.xls

# 2. Lancer la prévision sur une classe donnée (ex: R05 = rhume/toux)
python run_forecast_medicam.py --files data/*.xls --atc2 R05 --horizon 6
```

## Points d'attention connus

- **AutoETS(season_length=12) exige ~24 mois minimum** pour détecter une saisonnalité
  annuelle. En dessous, `run_forecast_medicam.py` s'arrête proprement après
  l'exploration plutôt que de planter — il faut plus de fichiers Medic'AM (années
  supplémentaires) pour débloquer le backtest et la prévision.
- Medic'AM est agrégé au **national**, uniquement les **médicaments remboursés**
  délivrés en **pharmacie de ville** (pas l'hôpital, pas l'OTC, pas de prix/promo).
- Toujours comparer le modèle à la baseline naïve (`wape_baseline` vs `wape_modele`
  dans la sortie du backtest) — un modèle qui ne bat pas la baseline n'est pas un
  modèle utilisable.
- Rolling-origin uniquement pour la validation — jamais de split aléatoire sur une
  série temporelle (fuite de données).

## Prochaines pistes

- Croston's method (via `statsforecast.models.CrostonClassic`) pour les produits à
  demande intermittente (faible volume, beaucoup de mois à zéro).
- Hiérarchie de prévision (national → classe ATC → CIP13) avec réconciliation
  (`statsforecast` propose des utilitaires de reconciliation type MinT).
- Passer de `nb_boites` à `montant_rembourse` ou `base_remboursement` selon l'usage
  métier visé (volume vs valeur).
