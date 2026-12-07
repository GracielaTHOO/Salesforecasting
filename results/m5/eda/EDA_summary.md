# Exploration M5 Forecasting - Rapport de synthese

## 1. Chargement des donnees

- calendar.csv        : 1969 lignes x 14 colonnes (2011-01-29 -> 2016-06-19)
- sales_train_evaluation.csv : 30490 series x 1941 jours (memoire ~119 Mo)
- sell_prices.csv     : 6,841,121 lignes (memoire ~76 Mo)
- valeurs manquantes : sales=0, prices=0, calendar (hors colonnes evenements, normalement vides)=0

## 2. Structure hierarchique

- 3 etats, 10 magasins, 3 categories, 7 departements, 3049 produits uniques, 30490 series (produit x magasin)
- produits par magasin : min=3049, max=3049 (assortiment identique d'un magasin a l'autre)
- produits par departement :
    HOBBIES    HOBBIES_1       416
    HOBBIES    HOBBIES_2       149
    HOUSEHOLD  HOUSEHOLD_1     532
    HOUSEHOLD  HOUSEHOLD_2     515
    FOODS      FOODS_1         216
    FOODS      FOODS_2         398
    FOODS      FOODS_3         823
  -> figure sauvegardee : 01_hierarchy_stores.png

## 3. Serie temporelle agregee et saisonnalite

- ventes totales (unites) : 66,927,173 sur 1941 jours, moyenne/jour=34,481, ecart-type/jour=7,426
  -> figure sauvegardee : 02_total_daily_sales.png
  -> figure sauvegardee : 03_daily_sales_by_state_id.png
  -> figure sauvegardee : 03_daily_sales_by_cat_id.png
  -> figure sauvegardee : 04_seasonality_weekday_month.png
- jour le plus vendeur en moyenne : Saturday (41,706 unites) vs Wednesday (30,130)
- amplitude saisonniere mensuelle : 1.09x entre le mois le plus fort (8) et le plus faible (12)

## 4. Effets evenements et SNAP

- vente moyenne un jour avec evenement : 33,030 vs sans evenement : 34,609
  -> figure sauvegardee : 05_event_type_effect.png
  -> figure sauvegardee : 06_snap_effect.png
- CA : +8.4% de ventes totales les jours SNAP vs non-SNAP
- TX : +9.9% de ventes totales les jours SNAP vs non-SNAP
- WI : +10.1% de ventes totales les jours SNAP vs non-SNAP

## 5. Intermittence de la demande

- fraction moyenne de jours a zero vente par serie : 68.0% (mediane 73.3%)
- classification Syntetos-Boylan (ADI = intervalle moyen entre ventes, CV2 = variabilite quantite) :
    Smooth           269 series (  0.9%) ->  10.3% du volume total
    Intermittent       0 series (  0.0%) ->   0.0% du volume total
    Erratic         1208 series (  4.0%) ->  19.6% du volume total
    Lumpy          29013 series ( 95.2%) ->  70.2% du volume total
  -> figure sauvegardee : 07_intermittency_classification.png
  -> figure sauvegardee : 08_zero_fraction_distribution.png

## 6. Concentration du volume (analyse Pareto)

- les 20% de series les plus vendues representent 70.2% du volume total
- 30.4% des series suffisent a couvrir 80% du volume
  -> figure sauvegardee : 09_pareto_volume.png

## 7. Analyse des prix

- prix : min=0.01, median=3.47, max=107.32, moyenne=4.41
  -> figure sauvegardee : 10_price_by_category.png
- nombre de niveaux de prix distincts par serie (produit x magasin) : moyenne=2.8, mediane=2, 27.0% des series n'ont jamais change de prix
  -> figure sauvegardee : 11_item_release_timing.png
- 1457 produits (47.8%) sont deja en vente des la premiere semaine disponible dans les donnees ; le reste du catalogue est introduit progressivement (catalogue vivant, pas figé)

## Synthese : implications pour la modelisation

- La demande est fortement intermittente/erratique pour une large part des 30 490 series
  (voir classification Syntetos-Boylan) : les modeles ETS/ARIMA classiques ne sont pas adaptes
  a toutes les series, des approches type Croston/ADIDA, agregation temporelle, ou modeles
  ML globaux (LightGBM avec features hierarchiques) sont a privilegier pour les series
  intermittentes/lumpy.
- Le volume est tres concentre (Pareto) : un petit sous-ensemble de series pese l'essentiel du
  volume - prioriser la precision sur ce sous-ensemble a un impact disproportionne sur le WAPE
  global.
- Effets calendaires marques (SNAP, evenements, saisonnalite hebdo/mensuelle) : ces variables
  exogenes doivent etre integrees comme regressors/features plutot que laissees a un modele
  univarie pur.
- Le catalogue de produits n'est pas statique (introductions progressives) : un modele doit
  gerer les series courtes/nouvelles differemment des series matures (cold start).
- Les prix varient dans le temps et par magasin : un signal prix/promotion est disponible et
  correle probablement aux pics de ventes (a creuser en cross-analyse prix x quantite).
