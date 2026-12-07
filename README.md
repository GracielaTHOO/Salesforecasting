# Prévision des ventes : M5 / Walmart

[![CI](https://github.com/GracielaTHOO/Salesforecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/GracielaTHOO/Salesforecasting/actions/workflows/ci.yml)
[![Benchmark M5](https://github.com/GracielaTHOO/Salesforecasting/actions/workflows/benchmark-m5.yml/badge.svg)](https://github.com/GracielaTHOO/Salesforecasting/actions/workflows/benchmark-m5.yml)

Prévision des ventes journalières de 10 magasins Walmart (jeu public **M5**,
30 490 séries produit x magasin, 2011 à 2016) avec deux approches
complémentaires, toujours comparées à des baselines naïves et évaluées sans
fuite de données :

1. **Par magasin, à un an** : MSTL (saisonnalités hebdomadaire + annuelle) + AutoETS ;
2. **Par produit x magasin, à 28 jours** : un modèle global LightGBM entraîné sur toutes les séries.

Tous les chiffres ci-dessous sont produits par le workflow
[`benchmark-m5.yml`](.github/workflows/benchmark-m5.yml) sur les vraies données
et commités dans [`results/m5/`](results/m5) avec l'environnement d'exécution
([`environnement.txt`](results/m5/environnement.txt)). Ils sont reproductibles
avec une seule commande (voir [Reproduire](#reproduire)).

## Résultats en bref

| Question | Résultat | Où le vérifier |
|---|---|---|
| Prévoir l'année suivante d'un magasin | **WAPE moyen 11,9 %** pour MSTL contre 13,6 % pour « même jour l'an dernier » et 30,7 % pour « répéter la dernière semaine » (10 magasins x 3 années) | [`backtest_magasins.json`](results/m5/backtest/backtest_magasins.json) |
| Prévoir 28 jours de ventes totales d'un magasin | **WAPE 6,8 %** (magasin x jour) pour LightGBM contre 9,7 % (SeasonalNaive 7) et 13,8 % (moyenne 28 j) | [`global/metrics.json`](results/m5/global/metrics.json) |
| Prévoir 28 jours au niveau produit x magasin x jour | WAPE 73,6 % pour LightGBM contre 86,2 % (SeasonalNaive 7) : **-14,6 % d'erreur, IC 95 % [14,1 ; 15,1]**. Contre la moyenne 28 j (73,9 %) : **pas de différence significative** | idem |
| Mesurer l'effet d'une fuite de données | La v0 du projet lisait les ventes du holdout ; à code égal, ce défaut fait passer le WAPE de 73,6 % à 68,5 % : **un gain fictif de 5 points** | [`global_gap1/metrics.json`](results/m5/global_gap1/metrics.json) |

![Backtest annuel par magasin](results/m5/backtest/backtest_magasins.png)

## Ce que montre le projet

- **Une validation honnête avant tout.** Découpage strictement temporel
  (origine glissante), baselines calculées sur le seul passé, intervalle de
  confiance par bootstrap apparié, et des tests automatiques qui échouent si
  une feature lit une vente postérieure à la date de prévision.
- **Une fuite de données trouvée et corrigée.** Le premier script LightGBM
  utilisait `lag_7` et des moyennes mobiles s'arrêtant la veille : sur un
  holdout de 28 jours, le modèle voyait les ventes réelles du holdout. Il
  mesurait donc une prévision à J+1, pas à 28 jours. Toutes les features de
  ventes sont maintenant décalées de 28 jours
  ([`features.py`](src/salesforecast/features.py)), et la variante fautive est
  gardée comme témoin chiffré.
- **Des conclusions nuancées.** MSTL bat largement la baseline naïve
  hebdomadaire, mais seulement sur 19 folds sur 30 face à la baseline annuelle,
  plus exigeante. LightGBM apporte surtout au niveau magasin, pas au niveau
  produit, où le WAPE est dominé par le bruit (voir [Limites](#limites)).

## Données

[M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy)
(Kaggle, 2020) : ventes journalières du 29/01/2011 au 22/05/2016 (1 941 jours),
3 049 produits, 7 rayons, 3 catégories, 10 magasins en Californie, au Texas et
au Wisconsin, avec prix hebdomadaires, événements et jours SNAP (aide
alimentaire).

Points saillants de l'exploration ([rapport complet](results/m5/eda/EDA_summary.md)) :

- **68 % des jours sont à zéro vente** pour une série moyenne ; 95 % des séries
  sont « lumpy » au sens de Syntetos-Boylan (rares et irrégulières) ;
- 20 % des séries font 70 % du volume ;
- les jours SNAP font +8 à +10 % de ventes selon l'état ; le samedi vend
  38 % de plus que le mercredi ;
- 52 % des produits arrivent en cours d'historique (catalogue vivant).

## Méthode

### 1. Backtest annuel par magasin ([`backtest.py`](src/salesforecast/backtest.py))

Pour chaque année Y de 2014 à 2016, entraînement sur tout l'historique jusqu'au
31/12 de Y-1, puis prévision de l'année Y en une seule fois (365 jours, ou
143 jours pour 2016). 10 magasins x 3 années = 30 folds.

| Modèle | Rôle |
|---|---|
| SeasonalNaive(7) | répète la dernière semaine connue |
| SeasonalNaive(364) | même jour de la semaine un an plus tôt : baseline exigeante à un an |
| MSTL([7, 365]) + AutoETS sur la tendance | décompose saisonnalités hebdomadaire et annuelle |

| Année | SeasonalNaive 7 | SeasonalNaive 364 | MSTL | MSTL meilleur que SN364 |
|---|---|---|---|---|
| 2014 | 26,7 % | 12,4 % | **11,5 %** | 8 / 10 magasins |
| 2015 | 32,0 % | **12,7 %** | 12,9 % | 5 / 10 |
| 2016 (jan. à mai) | 33,5 % | 15,8 % | **11,2 %** | 6 / 10 |
| **Moyenne** | 30,7 % | 13,6 % | **11,9 %** | 19 / 30 |

WAPE moyen par magasin, plus bas = meilleur.

En 2015, MSTL sous-prévoit de 8 % en moyenne, et de 20 % pour CA_2 : ce magasin
change durablement de niveau à la mi-2015 (agrandissement probable), ce qu'un
modèle univarié ne peut pas anticiper.

### 2. Modèle global LightGBM à 28 jours ([`global_model.py`](src/salesforecast/global_model.py))

Un seul modèle pour les 30 490 séries, objectif Tweedie (adapté à une cible
positive avec beaucoup de zéros).

```
[ historique (features) | apprentissage : 364 j | early stopping : 28 j | holdout : 28 j ]
                                                                     25/04 au 22/05/2016
```

- **Holdout** : les 28 derniers jours (d_1914 à d_1941, la période d'évaluation
  officielle de M5), jamais vus ni pour l'apprentissage ni pour le réglage.
- **Features de ventes décalées de 28 jours** : moyennes mobiles 7, 28 et 56 j,
  même jour de semaine sur 4 semaines, lags 28/35/42/364, écart-type,
  part de jours à zéro, moyennes du rayon dans le magasin et du produit dans
  tous les magasins. La prévision des 28 jours se fait donc en une seule passe
  depuis le 24/04/2016.
- **Features connues à l'avance** : prix (planifiés dans M5), promotions
  relatives, calendrier, événements, SNAP, ancienneté du produit.
- **Baselines** : SeasonalNaive 7 (dernière semaine répétée) et moyenne des 28
  derniers jours, calculées sur le seul passé.
- **Incertitude** : bootstrap apparié sur les séries (1 000 tirages) pour
  l'IC 95 % du gain de WAPE.

| Modèle | WAPE produit x magasin x jour | RMSE produit x magasin x jour | WAPE magasin x jour | Biais |
|---|---|---|---|---|
| SeasonalNaive 7 | 86,2 % | 2,68 | 9,7 % | -7,4 % |
| Moyenne 28 j | 73,9 % | 2,24 | 13,8 % | -3,9 % |
| **LightGBM** | **73,6 %** | **2,24** | **6,8 %** | -4,4 % |
| *LightGBM avec fuite (v0, témoin)* | *68,5 %* | *1,94* | *5,3 %* | *+0,9 %* |

Lecture : au niveau d'un produit, LightGBM fait jeu égal avec la moyenne des
28 derniers jours (gain de WAPE de 0,3 %, IC 95 % [-0,04 ; 0,7], RMSE
identique). Son apport est le profil de la semaine et des événements : une fois
les produits additionnés par magasin, son erreur est deux fois plus faible
que celle de la moyenne 28 j (6,8 % contre 13,8 %) et 30 % plus faible que
celle de SeasonalNaive 7.

![Holdout 28 jours](results/m5/global/holdout_total.png)

Les features les plus utiles sont les moyennes mobiles décalées (56 j : 60 % du
gain, 28 j : 16 %) et l'identifiant produit
([graphique](results/m5/global/importance_features.png)).

## Limites

- **Le WAPE produit x jour est un juge sévère pour un modèle de moyenne.** Sur
  une série vendue un jour sur trois, la prévision qui minimise le WAPE est
  souvent 0 (la médiane), alors qu'un réapprovisionnement a besoin de la
  moyenne. Le RMSE est donc publié aussi (il donne le même verdict), et la
  compétition M5 utilisait une autre métrique (WRMSSE, non calculée ici).
- **Au niveau produit, LightGBM ne bat pas encore une moyenne mobile.** La
  demande d'un produit dans un magasin est dominée par le bruit ; les gains
  viendront plutôt de la réconciliation entre niveaux et du réglage du modèle.
- **Une seule fenêtre de holdout pour LightGBM** (28 jours fin avril à mai
  2016). Plusieurs origines donneraient une mesure plus robuste ; le coût de
  calcul a été privilégié (environ 3 minutes par entraînement sur un runner
  2 CPU).
- **Pas de réglage d'hyperparamètres** pour LightGBM, ni de réconciliation
  hiérarchique entre niveaux produit, rayon et magasin.
- **Prix supposés connus à l'avance**, ce qui est vrai dans M5 (prix
  planifiés) mais pas forcément dans un autre contexte.
- MSTL ne gère pas les ruptures de niveau (cas de CA_2 en 2015).

Pistes : validation sur plusieurs origines, WRMSSE, modèles pour demande
intermittente (Croston, TSB), réconciliation (MinT), intervalles de prévision
(régression quantile). Le [guide des algorithmes](docs/guide-algorithmes.md)
détaille ces choix.

## Reproduire

Python 3.10 ou plus récent.

```bash
pip install -e ".[dev]"

# Démo en 20 secondes sur des données synthétiques au format M5 (sans téléchargement)
python -m salesforecast synth --out data/synthetic
python -m salesforecast all --data-dir data/synthetic --out results/synthetic

# Vraies données (≈ 450 Mo, environ 10 minutes sur 2 CPU, 4,5 Go de RAM au maximum)
bash scripts/download_m5.sh data/m5
python -m salesforecast eda --data-dir data/m5 --out results/m5
python -m salesforecast all --data-dir data/m5 --out results/m5
python -m salesforecast global --data-dir data/m5 --out results/m5 --gap 1   # témoin avec fuite

# Tests et lint
pytest -q
ruff check src tests
```

Le générateur synthétique simule les mêmes mécanismes (saisonnalités, prix,
promotions, SNAP, lancements de produits, ruptures de niveau) : il sert à la
CI et à la démo, ses chiffres ne doivent pas être comparés à ceux de M5.

## Structure

```
src/salesforecast/
  data.py          chargement M5, agrégation par magasin, générateur synthétique
  features.py      lags et moyennes mobiles décalées (sans fuite)
  metrics.py       WAPE, biais, RMSE, bootstrap apparié
  backtest.py      backtest annuel par magasin (statsforecast)
  global_model.py  modèle global LightGBM, holdout 28 jours
  eda.py           exploration (figures + rapport)
  __main__.py      CLI : python -m salesforecast synth|eda|backtest|global|all
tests/             20 tests : anti-fuite, métriques, bout en bout
results/m5/        résultats de référence produits par le benchmark
docs/              guide de choix des algorithmes
archive/medicam/   première exploration : remboursements de médicaments (Medic'AM, Assurance Maladie)
.github/workflows/ CI (tests + démo) et benchmark M5
```

Le dossier [`archive/medicam`](archive/medicam) contient la première étape du
projet, sur les séries mensuelles de remboursements de médicaments Medic'AM ;
elle n'est plus maintenue.
