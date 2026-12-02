# Diagnostic et préparation des expériences d'ablation
## Projet : Predictive Maintenance MLOps – MetroPT-3

**Statut :** Phase de diagnostic terminée – Préparation des expériences d'ablation
**Algorithme étudié :** Logistic Regression
**Stratégie de validation :** Nested Leave-One-Event-Out (LOEO)

---

# 1. Objectif du diagnostic

L'objectif de cette phase est d'évaluer la capacité du modèle à détecter les événements de fuite d'air du compresseur industriel.

Après avoir construit un premier modèle de référence (Baseline), nous avons introduit de nouvelles variables issues du Feature Engineering.

Le diagnostic doit répondre à quatre questions :

1. Les nouvelles variables améliorent-elles réellement la détection des événements ?
2. Pourquoi certaines observations positives restent-elles mal détectées ?
3. Pourquoi certaines observations normales sont-elles classées comme des anomalies ?
4. Quelles familles de variables apportent le plus de valeur au modèle ?

L'objectif final est de construire un modèle robuste, capable de généraliser à des événements qui n'ont pas été utilisés pendant son entraînement.

# 2. Présentation du dataset

Dataset : MetroPT-3 – Air Compressor.

| Caractéristique | Valeur |
|---|---:|
| Observations | 1 516 948 |
| Variables initiales | 17 |
| Variables après labellisation | 19 |
| Période | 01/02/2020 – 01/09/2020 |
| Événements documentés | 4 |
| Observations positives | 29 954 |
| Observations négatives | 1 486 994 |
| Taux de positifs | 1,9746 % |
| Ratio négatif/positif | 49,64 |

La cible `target_event` identifie les observations situées dans les quatre intervalles documentés.

**Attention :** une observation négative signifie qu'elle ne chevauche aucun des quatre intervalles documentés. Cela ne prouve pas nécessairement l'absence de toute autre anomalie.

# 3. Diagnostic exploratoire et statistique

## 3.1 Qualité des données

Les contrôles réalisés ont permis de vérifier :

- L'absence de valeurs manquantes dans les variables initiales.
- L'absence de lignes dupliquées.
- L'absence de timestamps dupliqués.
- L'absence de valeurs infinies dans les variables initiales.
- La cohérence générale des timestamps.

Une particularité temporelle a été identifiée :

- Intervalle médian : 10 secondes.
- Intervalle moyen : 12,14 secondes.
- Intervalle maximal : 172 918 secondes.

Cette irrégularité impose de prendre en compte les interruptions temporelles lors de la création des variables glissantes et des différences.

Une incohérence documentaire a également été relevée : la documentation mentionne 15 169 480 points à 1 Hz, alors que le fichier exploité contient 1 516 948 observations. Cette différence doit être conservée dans la documentation du projet.

## 3.2 Analyse des relations entre variables

Plusieurs relations importantes ont été identifiées :

| Variables | Résultat | Interprétation |
|---|---|---|
| TP3 – Reservoirs | Corrélation Pearson : 0,999993 | Très forte redondance |
| COMP – MPG | Concordance : 99,5707 % | Comportements numériques très proches |
| Motor_current – TP2 | Pearson : 0,697480 | Relation positive globale |
| TP2 – TP3 | Relation variable selon l'état | Importance du contexte de fonctionnement |
| H1 – DV_pressure | Relation dépendante de l'état | Comportement non uniforme |

**Décision :** conserver provisoirement les variables corrélées et vérifier leur contribution par expérimentation. Une corrélation élevée ne suffit pas à justifier la suppression d'une variable.

## 3.3 Analyse temporelle des événements

L'analyse des périodes avant et pendant les événements a mis en évidence plusieurs évolutions :

- TP2 augmente fortement pendant les événements.
- La température d'huile présente des évolutions importantes.
- Le courant moteur varie selon les événements.
- Le comportement des signaux numériques n'est pas uniforme.

L'autocorrélation temporelle montre également une dépendance des observations successives :

| Variable | Autocorrélation à 10 minutes |
|---|---:|
| DV_pressure | 0,899877 |
| Oil_temperature | 0,698408 |
| H1 | 0,354973 |
| TP2 | 0,320094 |
| Motor_current | 0,248170 |

Ces résultats justifient une validation temporelle par événement plutôt qu'une séparation aléatoire classique.

# 4. Construction du modèle de référence

## 4.1 Baseline

Le premier modèle utilise les 15 variables initiales :

- 7 variables numériques.
- 8 variables numériques binaires ou digitales.

Pipeline :

1. StandardScaler.
2. Logistic Regression.

La gestion du déséquilibre des classes utilise `class_weight="balanced"`.

## 4.2 Protocole de validation

Nous avons choisi une validation imbriquée Nested LOEO.

**Validation externe :**

Quatre folds, chacun mettant un événement à l'écart.

**Validation interne :**

Trois événements servent à sélectionner le seuil optimal.

**Sélection du seuil :**

- Métrique : F2-score.
- Beta : 2.
- Recherche : 0,01 à 0,99.
- Pas : 0,01.
- En cas d'égalité : sélection du seuil le plus élevé.

Le modèle final est ensuite réentraîné sur les données d'entraînement externe et évalué sur l'événement externe.

Cette approche évite d'utiliser directement le test externe pour choisir le seuil.

# 5. Résultats du modèle Baseline

| Événement | Seuil | Precision | Recall | F1 | F2 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,20 | 0,9176 | 0,9889 | 0,9519 | 0,9738 | 0,9805 | 0,9448 |
| 2 | 0,02 | 0,6208 | 0,9962 | 0,7649 | 0,8887 | 0,9988 | 0,9879 |
| 3 | 0,17 | 0,9651 | 0,9988 | 0,9817 | 0,9919 | 0,9630 | 0,9339 |
| 4 | 0,26 | 0,0702 | 0,0049 | 0,0092 | 0,0061 | 0,9727 | 0,7068 |

## Conclusion Baseline

Les trois premiers événements présentent de bonnes performances.

En revanche, le quatrième événement présente un problème majeur :

- Recall : 0,49 %.
- F2 : 0,0061.
- Seulement 8 vrais positifs détectés sur 1 622.

Ce résultat montre que les bonnes performances globales ne garantissent pas une généralisation homogène à tous les événements.

# 6. Feature Engineering

Nous avons créé 11 variables dérivées.

## 6.1 Différences temporelles

- TP2_diff
- Oil_temperature_diff
- Motor_current_diff

Les différences sont calculées uniquement lorsque l'écart temporel est strictement positif et inférieur ou égal à 30 secondes.

## 6.2 Moyennes glissantes

Trois variables sont calculées sur deux fenêtres :

**Fenêtre de 1 minute :**
- TP2_rolling_mean_1min
- Oil_temperature_rolling_mean_1min
- Motor_current_rolling_mean_1min

**Fenêtre de 5 minutes :**
- TP2_rolling_mean_5min
- Oil_temperature_rolling_mean_5min
- Motor_current_rolling_mean_5min

Les fenêtres sont causales, avec fermeture à droite, et incluent l'observation courante.

Les calculs sont segmentés lorsque l'écart temporel dépasse 30 secondes.

## 6.3 Variables d'interaction

- pressure_gap_TP3_Reservoirs
- pressure_gap_TP2_TP3

Le modèle complet dispose ainsi de 26 variables explicatives : 15 initiales et 11 dérivées.

# 7. Comparaison Baseline / Engineered

| Événement | F2 Baseline | F2 Engineered | Évolution |
|---|---:|---:|---:|
| 1 | 0,9738 | 0,9735 | -0,0003 |
| 2 | 0,8887 | 0,9799 | +0,0912 |
| 3 | 0,9919 | 0,9912 | -0,0007 |
| 4 | 0,0061 | 0,2725 | +0,2664 |

Résultats agrégés :

| Métrique | Baseline | Engineered |
|---|---:|---:|
| Precision micro | 90,57 % | 92,22 % |
| Recall micro | 94,19 % | 95,51 % |
| F1 micro | 92,35 % | 93,84 % |
| F2 micro | 93,45 % | 94,83 % |

**Interprétation :**

Le Feature Engineering améliore les résultats agrégés et apporte une amélioration importante sur le quatrième événement.

Cependant, il ne constitue pas une amélioration uniforme : les performances des événements 1 et 3 diminuent légèrement.

Le quatrième événement reste difficile à détecter.

# 8. Diagnostic approfondi du quatrième événement

Le quatrième événement a fait l'objet d'une analyse spécifique.

## 8.1 Comparaison des matrices de confusion

| Indicateur | Baseline | Engineered |
|---|---:|---:|
| TN | 14 679 | 13 970 |
| FP | 106 | 815 |
| FN | 1 614 | 1 201 |
| TP | 8 | 421 |

Le modèle Engineered récupère 413 faux négatifs du Baseline, mais transforme également 788 observations auparavant correctement classées comme négatives en faux positifs.

Il corrige parallèlement 79 faux positifs du Baseline.

Bilan net :

- +413 vrais positifs.
- +709 faux positifs.
- Réduction de 413 faux négatifs.

Le gain en rappel s'accompagne donc d'une augmentation du nombre de fausses alertes.

## 8.2 Analyse des probabilités

| Indicateur | Baseline | Engineered |
|---|---:|---:|
| ROC-AUC | 0,9727 | 0,9011 |
| Average Precision | 0,7068 | 0,3492 |

La distribution des probabilités montre que :

- Les observations positives du modèle Engineered obtiennent globalement des scores plus faibles.
- Certaines observations négatives obtiennent des scores très élevés.
- Le classement des observations positives et négatives se dégrade.

**Conclusion :** le problème ne vient pas uniquement du choix du seuil. Le pouvoir de discrimination du modèle Engineered se dégrade également sur cet événement.

## 8.3 Analyse des groupes d'erreurs

Les groupes étudiés sont :

- FN communs : observations manquées par les deux modèles.
- FN récupérés : observations positives détectées par Engineered mais manquées par Baseline.
- FP Engineered : observations négatives classées positives uniquement par Engineered.
- TN communs : observations négatives correctement classées par les deux modèles.

Les moyennes glissantes montrent des différences descriptives entre ces groupes.

Par exemple, les médianes de TP2_rolling_mean_1min sont :

| Groupe | Médiane |
|---|---:|
| FN communs | 8,8357 |
| FN récupérés | 7,1709 |
| FP Engineered | -0,0126 |
| TN communs | -0,0089 |

Certaines variables dérivées semblent donc aider à différencier des sous-groupes, mais elles produisent aussi de fausses alertes.

## 8.4 Tests statistiques

Des tests de Mann-Whitney et des tailles d'effet de Cliff ont été calculés.

Ils montrent des différences descriptives entre certains groupes d'erreurs.

Cependant :

- Les observations sont temporellement autocorrélées.
- Les p-values peuvent surestimer la significativité.
- Les comparaisons multiples doivent être prises en compte.
- Les différences observées ne démontrent pas de causalité.

Ces résultats servent à formuler des hypothèses pour les expériences d'ablation, pas à supprimer directement des variables.

# 9. Hypothèses issues du diagnostic

Les observations précédentes conduisent aux hypothèses suivantes :

**H1 – Fenêtre courte :** les moyennes glissantes sur une minute pourraient améliorer la détection des changements locaux.

**H2 – Fenêtre longue :** les moyennes glissantes sur cinq minutes pourraient mieux représenter l'évolution progressive du fonctionnement.

**H3 – Différences et interactions :** les variations instantanées et les écarts de pression pourraient apporter une information complémentaire.

**H4 – Combinaison complète :** l'ensemble des variables dérivées pourrait améliorer certaines détections, mais aussi augmenter les faux positifs.

Ces hypothèses seront testées expérimentalement.

# 10. Préparation des expériences d'ablation

Nous allons comparer cinq configurations.

| Expérience | Variables de base | Variables dérivées | Total |
|---|---:|---:|---:|
| Baseline | 15 | 0 | 15 |
| Rolling 1 min | 15 | 3 | 18 |
| Rolling 5 min | 15 | 3 | 18 |
| Différences + interactions | 15 | 5 | 20 |
| Engineered complet | 15 | 11 | 26 |

Toutes les configurations utiliseront :

- Logistic Regression.
- StandardScaler.
- SimpleImputer pour les configurations avec variables dérivées.
- `class_weight="balanced"`.
- La validation imbriquée Nested LOEO.
- La sélection du seuil selon F2.

L'imputation et la standardisation seront ajustées uniquement sur les données d'entraînement, grâce au pipeline Scikit-learn.

## Organisation expérimentale

Nombre total d'entraînements externes :

**5 configurations × 4 folds = 20 runs MLflow.**

Chaque run conservera :

- La configuration de variables.
- Le nombre de features.
- Le seuil sélectionné.
- Les métriques internes et externes.
- La matrice de confusion.
- Les probabilités prédites.
- Le modèle entraîné.

# 11. Critères d'évaluation et de décision

Les résultats seront analysés selon plusieurs dimensions :

| Critère | Objectif |
|---|---|
| Recall | Limiter les fuites non détectées |
| F2-score | Donner davantage de poids au rappel |
| Precision | Limiter les fausses alertes |
| Average Precision | Évaluer la qualité du classement en contexte déséquilibré |
| ROC-AUC | Évaluer la discrimination globale |
| Balanced Accuracy | Équilibrer les performances entre classes |
| Stabilité entre événements | Évaluer la généralisation |

La sélection de la configuration devra être fondée sur les résultats des validations internes, selon une règle définie avant l'expérience.

Les résultats externes serviront à l'évaluation finale et à l'analyse de la généralisation, sans être réutilisés pour ajuster les modèles.

# 12. Validation technique du protocole

Avant les expériences :

- 60 tests unitaires réussis.
- 5 configurations de variables vérifiées.
- 15, 18, 18, 20 et 26 features confirmées.
- Absence de doublons dans les features.
- Absence de variables interdites dans les features.
- 4 folds LOEO préparés sur les données réelles.
- 29 colonnes retournées pour chaque train et test.
- Alignement des timestamps et des labels vérifié.
- Exclusion de l'événement externe du train vérifiée.
- Contrôles de chevauchement des fenêtres externes ajoutés.

Les résultats des quatre folds :

| Événement | Train | Test | Positifs test |
|---|---:|---:|---:|
| 1 | 1 493 435 | 23 513 | 8 657 |
| 2 | 1 499 866 | 17 082 | 2 360 |
| 3 | 1 490 135 | 26 813 | 17 315 |
| 4 | 1 500 541 | 16 407 | 1 622 |

# 13. Conclusion générale

Le diagnostic montre que le modèle Baseline possède de bonnes capacités de détection sur trois événements, mais échoue presque totalement sur le quatrième.

Le Feature Engineering améliore les performances agrégées et permet de récupérer une partie importante des anomalies du quatrième événement.

Cependant, cette amélioration s'accompagne d'une hausse des faux positifs et d'une baisse des métriques de classement sur cet événement.

Les résultats démontrent donc qu'ajouter des variables ne garantit pas une meilleure généralisation.

La prochaine étape consiste à isoler la contribution de chaque famille de variables grâce aux expériences d'ablation.

**Décision :** le protocole technique est préparé et les cinq configurations sont définies. Les 20 entraînements d'ablation constituent la prochaine étape expérimentale. Aucun résultat de ces nouvelles expériences n'est encore disponible.

---

**Fin du diagnostic – Passage aux expériences d'ablation.**