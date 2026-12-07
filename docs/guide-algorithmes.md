# Guide — Types de séries temporelles, familles d'algorithmes, et choix du modèle

Ce document sert de référence pour choisir une méthode de prévision en fonction
des caractéristiques réelles de la série (pas des préférences ou de la mode).
Exemples concrets ancrés dans ce projet (Medic'AM et M5 Forecasting).

## 1. Types de séries temporelles

Avant de choisir un algorithme, il faut caractériser la série sur ces axes :

### 1.1 Régularité de la demande (le critère le plus discriminant)

Classification de Syntetos-Boylan, basée sur deux mesures :
- **ADI** (Average Demand Interval) = nombre moyen de périodes entre deux ventes non nulles
- **CV²** (coefficient de variation au carré) = variabilité de la quantité vendue quand il y en a

| | CV² < 0.49 (quantité stable) | CV² ≥ 0.49 (quantité variable) |
|---|---|---|
| **ADI < 1.32** (ventes fréquentes) | **Smooth** — lisse, facile | **Erratic** — erratique |
| **ADI ≥ 1.32** (ventes rares) | **Intermittent** — creux réguliers | **Lumpy** — rare ET irrégulier, le pire cas |

C'est exactement ce qu'on a calculé dans `src/salesforecast/eda.py` (§5) : 95% des séries M5
au niveau produit×magasin sont "Lumpy". Ce seul critère élimine d'office toute
une famille de modèles (voir §3).

### 1.2 Stationnarité

- **Stationnaire** : moyenne/variance stables dans le temps, pas de tendance.
- **Non-stationnaire** : tendance (croissance/déclin), variance qui change,
  ruptures de niveau (ex. CA_2 en 2015-06 dans le backtest M5 — extension
  d'assortiment qui change durablement le niveau de vente).

### 1.3 Saisonnalité

- **Aucune** (bruit + tendance seulement)
- **Simple** : une seule période dominante (ex. mensuel avec cycle annuel = 12)
- **Multiple** : plusieurs cycles superposés (ex. ventes journalières M5 :
  hebdomadaire période=7 **et** annuelle période=365 en même temps)

### 1.4 Fréquence et longueur d'historique

- Fréquence : journalière / hebdomadaire / mensuelle / irrégulière
- Longueur : nombre de cycles saisonniers complets disponibles. Règle
  empirique : **il faut au moins 2 cycles complets** pour qu'un modèle
  détecte fiablement une saisonnalité (ex. `AutoETS(season_length=12)` a
  besoin d'environ 24 mois — cf. contrainte notée dans `archive/medicam/README.md`
  pour Medic'AM).

### 1.5 Nombre de séries et structure hiérarchique

- **Une série isolée** (ex. un produit) vs **des milliers de séries corrélées**
  organisées en hiérarchie (ex. M5 : produit → département → catégorie,
  et produit → magasin → état → total). La hiérarchie ouvre la question de
  la **réconciliation** (les prévisions des niveaux bas doivent sommer aux
  niveaux hauts).

### 1.6 Variables exogènes disponibles

Prix, promotions, jours fériés, SNAP, météo... Une série "riche" en signaux
exogènes exploitables oriente vers des modèles capables de les intégrer
(régression, ML), pas vers des modèles purement univariés.

## 2. Comment mesurer tout ça rapidement

- Taux de valeurs à zéro, ADI, CV² → intermittence (§1.1)
- Décomposition STL / test de Dickey-Fuller → stationnarité, tendance
- Autocorrélation (ACF/PACF) à différents lags → détecter les périodes
  saisonnières présentes
- Nombre d'observations / période saisonnière suspectée → historique suffisant ?

## 3. Familles d'algorithmes

### 3.1 Baselines (toujours à calculer, jamais à sauter)

| Modèle | Principe | Quand l'utiliser |
|---|---|---|
| **Naive** | dernière valeur observée | séries sans saisonnalité ni tendance |
| **SeasonalNaive** | valeur du même point du cycle précédent | référence quasi obligatoire dès qu'il y a saisonnalité |
| **Drift** | Naive + extrapolation de la tendance moyenne | tendance linéaire simple |

**Règle du projet** (déjà appliquée sur Medic'AM et M5) : un modèle qui ne bat
pas sa baseline saisonnière n'est pas utilisable, quelle que soit sa
sophistication.

### 3.2 Modèles statistiques classiques (une saisonnalité, série "propre")

| Modèle | Principe | Bon pour | Limites |
|---|---|---|---|
| **ETS** (`AutoETS`) | lissage exponentiel état-espace (erreur/tendance/saisonnalité) | séries lisses à erratiques, 1 seule saisonnalité, historique moyen | ne gère qu'**une** période saisonnière |
| **ARIMA/SARIMA** (`AutoARIMA`) | autorégression + moyenne mobile + différenciation | séries stationnarisables, corrélations temporelles fines | plus sensible au bruit, coûteux à ajuster automatiquement sur bcp de séries |
| **Theta** | décomposition + extrapolation de la tendance long terme | benchmark solide, peu de réglage | performances moyennes en présence de saisonnalité multiple |

### 3.3 Saisonnalité multiple

| Modèle | Principe | Bon pour |
|---|---|---|
| **MSTL** | décompose en tendance + N composantes saisonnières (STL), prévoit chacune séparément (SeasonalNaive sur les saisons, ETS/ARIMA sur la tendance), puis recombine | données journalières/horaires avec plusieurs cycles (hebdo + annuel, ou journalier + hebdo) — **utilisé dans ce projet pour le backtest M5 par magasin** |
| **TBATS** | proche de MSTL avec transformation Box-Cox + Fourier pour saisons non entières | saisonnalités complexes/non entières (ex. 365.25 jours) |

### 3.4 Demande intermittente (Lumpy / Intermittent — le cas de la majorité des séries M5 au niveau produit×magasin)

| Modèle | Principe | Différence clé |
|---|---|---|
| **Croston Classic** | sépare la série en (taille des ventes) × (intervalle entre ventes), lisse chaque composante séparément | conçu spécifiquement pour les zéros fréquents, où ETS/ARIMA se dégradent |
| **SBA** (Syntetos-Boylan Approximation) | Croston corrigé d'un biais statistique | quasi toujours préférable à Croston classique |
| **TSB** | comme Croston, mais suit une probabilité de vente plutôt qu'un intervalle | mieux quand la demande peut s'arrêter durablement (obsolescence) |
| **ADIDA / agrégation temporelle** | agrège en périodes plus larges (ex. jour → semaine) pour réduire l'intermittence, prévoit, puis désagrège | simple et robuste, bonne première étape avant Croston/TSB |

Disponibles dans `statsforecast.models` (`CrostonClassic`, `CrostonSBA`, `TSB`, `ADIDA`, `IMAPA`).
C'est la piste prioritaire identifiée dans `src/salesforecast/eda.py` pour les séries M5 au
niveau produit×magasin (contrairement au niveau magasin agrégé, où MSTL
fonctionne déjà très bien — l'agrégation "lisse" l'intermittence).

### 3.5 Modèles globaux / Machine Learning (beaucoup de séries, features riches)

| Approche | Principe | Bon pour |
|---|---|---|
| **LightGBM/XGBoost sur features** (lags, moyennes mobiles, calendrier, prix, hiérarchie encodée) | un seul modèle entraîné sur **toutes** les séries à la fois, il apprend les régularités communes | gros catalogues (M5 : 30 490 séries), fortes variables exogènes (prix, promo, SNAP), cold-start sur produits récents — c'est l'approche qui a gagné la compétition M5 |
| **Deep learning** (DeepAR, N-BEATS, Temporal Fusion Transformer) | réseaux de neurones capturant des motifs partagés entre séries | très gros volumes de données, ressources de calcul disponibles, gains marginaux vs LightGBM pas toujours garantis |

Avantage clé sur ce projet : un modèle global peut apprendre "ce qui se passe
après une extension d'assortiment" à partir des cas déjà vus ailleurs dans le
catalogue, ce qu'aucun modèle univarié par série (ETS, MSTL, Croston) ne peut
faire — cf. la rupture CA_2 non anticipée dans le backtest.

### 3.6 Hiérarchie et réconciliation

Quand on prévoit à plusieurs niveaux (produit, magasin, catégorie, état,
total), les prévisions des niveaux ne s'additionnent pas naturellement.
Solutions :
- **Bottom-up** : prévoir le niveau le plus fin, sommer vers le haut (simple, propage le bruit du bas)
- **Top-down** : prévoir le total, redescendre au prorata (stable en haut, imprécis en bas si les proportions bougent)
- **MinT / réconciliation optimale** (`statsforecast.reconciliation`) : ajuste tous les niveaux simultanément pour qu'ils soient cohérents et statistiquement optimaux — **piste notée dans `archive/medicam/README.md` pour Medic'AM**, directement applicable à la hiérarchie M5 (item → dept → cat, et store → state → total)

## 4. Arbre de décision pratique

```
1. Une seule série (ou quelques dizaines) à prévoir manuellement ?
   NON -> beaucoup de séries (des centaines/milliers) avec features exogènes ?
          -> modèle global ML (LightGBM) + réconciliation hiérarchique si besoin
   OUI -> continuer

2. Taux de zéros élevé (ADI >= 1.32) ?
   OUI -> Croston / SBA / TSB (ou agrégation temporelle ADIDA d'abord)
   NON -> continuer

3. Plusieurs saisonnalités superposées (ex. hebdo + annuelle) ?
   OUI -> MSTL (ou TBATS si période non entière)
   NON -> continuer

4. Historique suffisant pour au moins 2 cycles saisonniers complets ?
   NON -> pas de modèle saisonnier fiable -> Naive/Drift, ou attendre plus de données
   OUI -> AutoETS ou AutoARIMA (comparer les deux, garder le meilleur sur backtest)

5. Dans tous les cas : comparer au SeasonalNaive. Un modèle qui ne le bat pas
   n'est pas retenu, quelle que soit sa sophistication apparente.
```

## 5. Comment choisir le meilleur modèle empiriquement (et pas seulement en théorie)

L'arbre ci-dessus **présélectionne** les candidats plausibles ; le choix final
se fait toujours par **backtest rolling-origin** (jamais de split aléatoire —
fuite de données garantie sur une série temporelle) :

1. Entraîner sur l'historique jusqu'à une date `T`.
2. Prévoir l'horizon réel voulu (ex. 1 an dans le backtest M5 de ce projet).
3. Comparer au réel avec une métrique adaptée au métier :
   - **WAPE** (Weighted Absolute Percentage Error) — utilisé dans ce projet, robuste aux séries à faible volume
   - éviter le MAPE classique si des périodes à zéro existent (division par zéro)
4. Répéter en avançant `T` (plusieurs folds : voir `src/salesforecast/backtest.py`,
   qui refait l'exercice pour 2014/2015/2016).
5. Garder le modèle qui bat la baseline **de façon stable sur tous les folds**,
   pas seulement en moyenne — un modèle qui gagne large sur 2 folds et perd
   largement sur le 3e est un modèle fragile.

## 6. Référence rapide — ce qui a déjà été testé dans ce projet

| Dataset | Niveau | Modèle retenu | Résultat |
|---|---|---|---|
| Medic'AM (ATC2 = N02) | national mensuel | AutoETS vs SeasonalNaive | AutoETS n'a **pas** battu la baseline — rester sur la baseline ou tester Croston/agrégation |
| M5 | par magasin (10 séries, journalier), horizon 1 an | MSTL(7, 365) vs SeasonalNaive 7 et 364 | WAPE moyen 11,9 % (MSTL) vs 13,6 % (SN364) vs 30,7 % (SN7) ; MSTL bat SN364 sur 19/30 folds seulement |
| M5 | par produit×magasin (30 490 séries), horizon 28 j | LightGBM global (tweedie, features décalées de 28 j) | WAPE produit 73,6 % vs 73,9 % (moyenne 28 j, écart non significatif) ; WAPE magasin×jour 6,8 % vs 9,7 % (SN7) |

Chiffres à jour : voir `results/m5/` et le README.
