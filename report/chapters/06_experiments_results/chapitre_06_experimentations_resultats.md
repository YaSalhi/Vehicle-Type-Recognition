# Chapitre 6 — Expérimentations et résultats

> Rédaction : Membre 2. Relecture : Membre 1.
> Sources des chiffres : `notebooks/04_svm_experiments.ipynb` (premiers essais et recherche des hyperparamètres), `notebooks/05_model_evaluation.ipynb` (évaluation finale), `results/metrics/` (`svm_premiers_essais.csv`, `svm_grid_search_cv.csv`, `svm_t10_confirmation_val.csv`, `evaluation_finale.csv`, `evaluation_finale_par_classe.csv`, `matrice_confusion_test.csv`), `results/predictions/predictions_test.csv`.
> Statut : brouillon, à relire par le Membre 1. La configuration évaluée est proposée (décisions D004 et D005) et doit encore être validée par l'équipe.

## 6.1 Introduction

Ce chapitre présente les résultats des expériences menées selon le protocole du chapitre 4 (section 4.6), dans l'ordre où elles ont été réalisées :

- les **premiers essais**, évalués sur l'ensemble de validation (section 6.2) ;
- la **recherche des hyperparamètres** par validation croisée sur l'ensemble d'entraînement (section 6.3) ;
- l'**évaluation finale** du modèle retenu sur l'ensemble de test (section 6.4).

Les résultats sont ensuite discutés (section 6.5) et leurs limites précisées (section 6.6).

Toutes les expériences utilisent les ensembles définis au chapitre 3 : 3 355 images d'entraînement, 720 de validation et 720 de test, avec 120 images par classe en validation et en test. Sur 720 images, une image représente 0,14 point de précision. Les calculs ont été réalisés en Python avec scikit-learn 1.10 et NumPy 2.5 ; les temps indiqués dépendent de la machine et ne sont que des ordres de grandeur.

## 6.2 Premiers essais

Chaque configuration est entraînée sur l'ensemble d'entraînement et évaluée sur l'ensemble de validation (notebook 04, partie 1). Sauf mention contraire, le SVM utilise le réglage par défaut de scikit-learn pour γ (`gamma="scale"`), qui vaut 1/*n* après standardisation, *n* étant le nombre de caractéristiques.

### 6.2.1 Configuration de référence et standardisation

La configuration de référence utilise la DCT globale avec 256 coefficients, la standardisation et un SVM RBF avec *C* = 10. Elle atteint **85,8 %** sur la validation (tableau 6.1). Sans standardisation, la précision tombe à 84,2 %, et la précision d'entraînement chute de 100 % à 86,7 %. Sans standardisation, les coefficients de forte amplitude écrasent les autres dans le calcul des distances (chapitre 4, section 4.4.4), et le modèle exploite moins bien l'information disponible. La standardisation est donc conservée.

**Tableau 6.1 — Effet de la standardisation (DCT globale, 256 coefficients, RBF, *C* = 10)**

| Standardisation | Précision entraînement | Précision validation | F1 macro validation | Vecteurs de support |
|---|---|---|---|---|
| Oui | 100 % | **85,8 %** | 0,858 | 2 747 |
| Non | 86,7 % | 84,2 % | 0,840 | 1 891 |

### 6.2.2 Choix du noyau

Le tableau 6.2 compare les trois noyaux, avec les mêmes 256 coefficients et deux valeurs de *C*.

**Tableau 6.2 — Comparaison des noyaux (DCT globale, 256 coefficients, standardisation)**

| Noyau | *C* | Précision entraînement | Précision validation | F1 macro validation |
|---|---|---|---|---|
| Linéaire | 1 | 95,9 % | 76,0 % | 0,755 |
| Linéaire | 10 | 97,5 % | 74,4 % | 0,740 |
| Polynomial (degré 3) | 1 | 93,0 % | 73,1 % | 0,734 |
| Polynomial (degré 3) | 10 | 99,7 % | 78,2 % | 0,781 |
| RBF | 1 | 97,0 % | 84,9 % | 0,849 |
| RBF | 10 | 100 % | **85,8 %** | 0,858 |

Le noyau RBF dépasse les deux autres d'au moins 7 points. Le noyau linéaire atteint 96 à 97 % sur l'entraînement mais seulement 74 à 76 % sur la validation : un hyperplan dans l'espace des 256 coefficients ne sépare pas correctement les classes et surapprend. Le noyau polynomial fait à peine mieux. Seul le noyau RBF a été conservé pour la suite.

### 6.2.3 Sélection des coefficients DCT

Le tableau 6.3 et la figure 6.1 font varier le nombre de coefficients, pour la DCT globale et pour la DCT par blocs 8 × 8, avec un SVM RBF et *C* = 10.

**Tableau 6.3 — Précision selon la sélection DCT (RBF, *C* = 10, `gamma="scale"`)**

| Méthode | *n* | Dimension | Précision entraînement | Précision validation | Vecteurs de support |
|---|---|---|---|---|---|
| Globale | 16 | 16 | 96,3 % | 85,6 % | 1 768 |
| Globale | 32 | 32 | 99,4 % | 88,9 % | 1 769 |
| Globale | 48 | 48 | 99,8 % | 90,8 % | 1 898 |
| Globale | **64** | **64** | 99,9 % | **92,2 %** | 1 978 |
| Globale | 128 | 128 | 100 % | 89,9 % | 2 367 |
| Globale | 256 | 256 | 100 % | 85,8 % | 2 747 |
| Globale | 512 | 512 | 100 % | 82,2 % | 3 015 |
| Blocs 8 × 8 | 1 par bloc | 64 | 99,7 % | 89,3 % | 1 939 |
| Blocs 8 × 8 | 2 par bloc | 128 | 100 % | 89,3 % | 2 240 |
| Blocs 8 × 8 | 3 par bloc | 192 | 100 % | 88,8 % | 2 335 |
| Blocs 8 × 8 | 6 par bloc | 384 | 100 % | 87,4 % | 2 690 |
| Blocs 8 × 8 | 10 par bloc | 640 | 100 % | 84,3 % | 2 887 |

![Figure 6.1 — Précision selon la sélection DCT](../../figures/svm_selection_dct.png)

**Figure 6.1 — Précision d'entraînement (tirets) et de validation (traits pleins) selon le nombre de caractéristiques, pour la DCT globale et la DCT par blocs 8 × 8 (SVM RBF, *C* = 10).**

Le nombre de coefficients est le paramètre le plus influent : en DCT globale, la précision de validation varie de 10 points selon *n*. Elle monte de 85,6 % avec 16 coefficients à **92,2 % avec 64**, puis redescend régulièrement jusqu'à 82,2 % avec 512. Au-delà de 64 coefficients, la précision d'entraînement reste à 100 % alors que celle de validation baisse, et le nombre de vecteurs de support augmente (de 1 978 à 3 015, soit 90 % des images d'entraînement pour 512 coefficients) : le modèle apprend des détails propres aux images d'entraînement. Ce comportement confirme l'analyse du chapitre 4 (section 4.3.3) : l'information discriminante se trouve dans les quelque 64 premiers coefficients, et les suivants ajoutent surtout du bruit.

La DCT par blocs atteint au mieux 89,3 %, avec 1 ou 2 coefficients par bloc, et se dégrade elle aussi quand on ajoute des coefficients.

### 6.2.4 Bilan des premiers essais

La meilleure configuration de cette étape est la DCT globale avec 64 coefficients, RBF et *C* = 10 : **92,2 %** sur la validation (F1 macro 0,922). Deux réserves empêchent toutefois de la retenir telle quelle :

- **γ dépend de *n*.** Avec `gamma="scale"`, γ vaut 1/*n* : 0,016 pour 64 coefficients, 0,004 pour 256. La baisse observée au-delà de 64 coefficients peut donc venir en partie d'un γ trop petit, et non du nombre de coefficients lui-même.
- **Sélection sur la validation.** Le meilleur des 21 essais (18 configurations distinctes) a été choisi d'après son score sur la validation, ce qui rend ce score optimiste.

La recherche suivante règle donc *n*, *C* et γ conjointement, par validation croisée sur l'ensemble d'entraînement.

## 6.3 Recherche des hyperparamètres

La grille comporte 200 configurations (chapitre 4, section 4.6.2) :

- DCT globale avec *n* ∈ {32, 48, 64, 80, 96, 128} ;
- DCT par blocs avec 1 ou 2 coefficients par bloc ;
- *C* ∈ {1, 3, 10, 30, 100} ;
- γ ∈ {0,002 ; 0,005 ; 0,01 ; 0,02 ; 0,05}.

Chaque configuration est évaluée par validation croisée stratifiée à 5 plis sur l'ensemble d'entraînement (notebook 04, partie 2). Les 1 000 entraînements ont pris environ 8 minutes.

### 6.3.1 Meilleur réglage pour chaque sélection DCT

Le tableau 6.4 donne, pour chaque sélection de coefficients, le couple (*C*, γ) qui obtient la meilleure précision moyenne en validation croisée.

**Tableau 6.4 — Meilleure précision en validation croisée pour chaque sélection DCT (5 plis sur l'entraînement)**

| Méthode | *n* | *C* | γ | Précision CV (moyenne) | Écart-type entre plis | Précision entraînement |
|---|---|---|---|---|---|---|
| Globale | 32 | 3 | 0,05 | 88,3 % | 1,6 | 99,1 % |
| Globale | 48 | 10 | 0,02 | 88,5 % | 1,2 | 99,7 % |
| Globale | 64 | 3 | 0,02 | 89,6 % | 1,1 | 99,5 % |
| Globale | 80 | 10 | 0,01 | **89,7 %** | 1,4 | 99,9 % |
| Globale | 96 | 10 | 0,01 | 89,4 % | 1,7 | 100 % |
| Globale | 128 | 10 ¹ | 0,01 | 89,2 % | 1,3 | 100 % |
| Blocs 8 × 8 | 1 par bloc | 10 | 0,02 | 86,4 % | 1,3 | 99,9 % |
| Blocs 8 × 8 | 2 par bloc | 30 | 0,01 | 86,5 % | 1,2 | 100 % |

¹ À égalité exacte avec *C* = 30 et *C* = 100 (même précision et même écart-type) : on indique le plus petit *C*, le plus régulier.

![Figure 6.2 — Recherche des hyperparamètres](../../figures/svm_grid_search.png)

**Figure 6.2 — À gauche : précision en validation croisée (moyenne ± écart-type sur les 5 plis) du meilleur couple (*C*, γ) pour chaque *n*, comparée aux précisions de validation des premiers essais (*C* = 10, `gamma="scale"`). À droite : précision en validation croisée selon *C* et γ pour *n* = 80.**

Quatre constats ressortent de cette recherche.

- **Un plateau large entre 64 et 128 coefficients.** Une fois *C* et γ réglés pour chaque *n*, la précision varie de moins de 0,6 point entre 64 et 128 coefficients (89,2 à 89,7 %). Cet écart est plus petit que l'erreur standard de la validation croisée, d'environ 0,6 point : il n'est pas significatif. En dessous de 64 coefficients, en revanche, la précision baisse nettement (88,5 % pour 48, 88,3 % pour 32).
- **La DCT globale reste meilleure que la DCT par blocs**, de plus de 3 points (89,7 % contre 86,5 %).
- **γ compte plus que *C*.** Pour *n* = 80, la précision va de 79,6 % à 89,7 % selon le couple (*C*, γ) (figure 6.2, à droite). Avec γ = 0,05, elle reste entre 82 et 84 % quelle que soit la valeur de *C*. Le meilleur γ diminue quand *n* augmente : 0,05 pour 32 coefficients, 0,02 pour 48 et 64, 0,01 de 80 à 128. Une fois γ bien choisi, *C* peut varier de 3 à 100 sans effet notable ; seul *C* = 1 est nettement moins bon.
- **Le pic à 64 coefficients des premiers essais venait en partie de γ.** Avec `gamma="scale"`, γ valait 0,016 pour 64 coefficients, près de l'optimum, mais devenait trop petit pour 128 coefficients et plus. Une fois γ réglé, l'avantage de 64 coefficients sur 128 disparaît presque (89,6 % contre 89,2 %).

### 6.3.2 Choix par la règle « un écart-type » et confirmation

La meilleure configuration en validation croisée est la DCT globale avec **80 coefficients, *C* = 10 et γ = 0,01**, avec 89,75 % ± 0,61 (erreur standard). Dix-sept configurations obtiennent un score supérieur à 89,14 %, c'est-à-dire à moins d'une erreur standard de la meilleure. La règle « un écart-type » retient la plus simple d'entre elles : **DCT globale, 64 coefficients, *C* = 3, γ = 0,02**, avec 89,60 %. C'est la seule valeur de *n* inférieure à 80 dans cet ensemble, et *C* = 3 est la plus petite valeur de *C* parmi les configurations à 64 coefficients.

Les deux configurations ont ensuite été entraînées sur tout l'ensemble d'entraînement et évaluées sur la validation, qui n'avait servi à aucun choix dans cette étape (tableau 6.5).

**Tableau 6.5 — Confirmation sur l'ensemble de validation**

| Configuration | Précision CV (entraînement) | Précision validation | F1 macro validation | Vecteurs de support |
|---|---|---|---|---|
| Meilleure en CV : *n* = 80, *C* = 10, γ = 0,01 | 89,75 % | 89,9 % | 0,899 | 1 957 |
| **Retenue : *n* = 64, *C* = 3, γ = 0,02** | 89,60 % | **92,6 %** | 0,926 | 2 128 |

La configuration retenue est aussi la meilleure des deux sur la validation, avec 2,8 points d'avance, soit 20 images. Cet écart n'est cependant pas confirmé par la validation croisée, où les deux configurations sont équivalentes. Avec 720 images, la précision mesurée sur la validation a une incertitude d'environ ± 2 points, et un écart de cette taille peut venir du hasard. Il ne prouve donc pas que la configuration retenue est meilleure, mais il confirme qu'elle n'est pas moins bonne. La configuration retenue (tableau 4.4 du chapitre 4) a ensuite été figée avant l'évaluation finale.

## 6.4 Évaluation finale sur l'ensemble de test

Le pipeline retenu a été entraîné sur l'ensemble d'entraînement, en 1,2 s, puis appliqué **une seule fois** à l'ensemble de test (notebook 05). Aucun paramètre n'a été modifié après cette évaluation.

### 6.4.1 Résultats globaux

**Tableau 6.6 — Résultats du modèle retenu sur les trois ensembles**

| Ensemble | Images | Bien classées | Précision | IC 95 % (Wilson) | F1 macro | Précision macro | Rappel macro |
|---|---|---|---|---|---|---|---|
| Entraînement | 3 355 | 3 338 | 99,5 % | 99,2 – 99,7 % | 0,995 | 0,995 | 0,995 |
| Validation | 720 | 667 | 92,6 % | 90,5 – 94,3 % | 0,926 | 0,926 | 0,926 |
| **Test** | **720** | **670** | **93,1 %** | **91,0 – 94,7 %** | **0,931** | 0,932 | 0,931 |

**Le modèle classe correctement 670 des 720 images de test, soit 93,1 %**, avec un intervalle de confiance à 95 % de 91,0 à 94,7 %. Un classement au hasard donnerait 16,7 %. Les classes étant équilibrées, la précision équilibrée (moyenne des rappels par classe) est identique à la précision globale, et le rappel macro aussi.

Trois observations permettent de juger la fiabilité de ce résultat :

- **Validation et test concordent.** La précision de test (93,1 %) est très proche de celle de validation (92,6 %), et les deux intervalles de confiance se recouvrent largement. Le choix de la configuration n'a donc pas sur-ajusté l'ensemble de validation.
- **Le test dépasse la validation croisée.** La validation croisée annonçait 89,6 %, un peu en dessous de l'intervalle de confiance du test (91,0 à 94,7 %). Cette estimation était donc prudente. Une raison probable est qu'en validation croisée, chaque modèle n'était entraîné que sur 4/5 de l'ensemble d'entraînement (2 684 images, contre 3 355 pour le modèle final) ; un modèle entraîné sur plus de données est en général un peu meilleur.
- **La précision d'entraînement n'est pas une mesure de performance.** Les 99,5 % sur l'entraînement montrent que le modèle a presque mémorisé ses données d'apprentissage. L'écart de 6,4 points avec le test, et la proportion de vecteurs de support (2 128 sur 3 355, soit 63 % des images d'entraînement), indiquent une frontière de décision complexe. Elle généralise néanmoins correctement aux images de même origine.

### 6.4.2 Résultats par classe

**Tableau 6.7 — Précision, rappel et F1 par classe sur l'ensemble de test (120 images par classe)**

| Classe | Précision | Rappel | F1 | F1 en validation |
|---|---|---|---|---|
| `bike` | 0,991 | 0,950 | **0,970** | 0,963 |
| `juggernaut` | 0,983 | 0,950 | **0,966** | 0,950 |
| `car` | 0,958 | 0,942 | 0,950 | 0,933 |
| `minibus` | 0,911 | 0,933 | 0,922 | 0,938 |
| `truck` | 0,892 | 0,892 | 0,892 | 0,880 |
| `pickup` | 0,859 | 0,917 | **0,887** | 0,892 |

La précision d'une classe est la proportion de prédictions justes parmi les images prédites dans cette classe ; son rappel est la proportion de ses images correctement reconnues.

- **Classes les mieux reconnues** : `bike` et `juggernaut`, avec un F1 proche de 0,97. Ce sont les deux classes dont la silhouette est la plus caractéristique : un deux-roues étroit, un poids lourd articulé très long. Leurs spectres DCT moyens étaient d'ailleurs les plus distincts (chapitre 4, figure 4.4). Leur précision est très élevée (0,99 et 0,98) : le modèle ne prédit presque jamais ces classes à tort.
- **Classes intermédiaires** : `car` (0,950) et `minibus` (0,922).
- **Classes les plus difficiles** : `pickup` (0,887) et `truck` (0,892). `pickup` a la précision la plus faible (0,859) : c'est la classe vers laquelle vont le plus d'erreurs (18 images d'autres classes prédites `pickup`). `truck` est la classe dont les images sont le plus souvent mal classées (13 erreurs).

Le classement des classes est presque le même en validation et en test, à deux inversions près : `car` et `minibus`, `pickup` et `truck`. Les différences de F1 entre les deux ensembles ne dépassent pas 0,017, soit 2 images sur 120 environ.

### 6.4.3 Matrices de confusion

![Figure 6.3 — Matrices de confusion](../../figures/matrices_confusion_val_test.png)

**Figure 6.3 — Matrices de confusion du modèle retenu sur l'ensemble de validation (à gauche) et sur l'ensemble de test (à droite). Lignes : vraie classe ; colonnes : classe prédite ; entre parenthèses, proportion de la vraie classe.**

Les 50 erreurs de test se concentrent sur quelques paires de classes (tableau 6.8) : les cinq premières paires regroupent 42 erreurs, soit 84 %. La classe `truck` intervient dans plus de la moitié des erreurs (26 sur 50), avec `minibus`, `juggernaut` et `pickup`.

**Tableau 6.8 — Paires de classes confondues sur l'ensemble de test (erreurs dans les deux sens)**

| Paire | Erreurs | Détail |
|---|---|---|
| `truck` / `minibus` | 12 | 8 `truck` → `minibus`, 4 `minibus` → `truck` |
| `car` / `pickup` | 10 | 7 `car` → `pickup`, 3 `pickup` → `car` |
| `juggernaut` / `truck` | 7 | 5 `juggernaut` → `truck`, 2 `truck` → `juggernaut` |
| `pickup` / `truck` | 7 | 4 `pickup` → `truck`, 3 `truck` → `pickup` |
| `bike` / `pickup` | 6 | 5 `bike` → `pickup`, 1 `pickup` → `bike` |
| `minibus` / `pickup` | 4 | 2 dans chaque sens |
| Autres (`car` / `minibus`, `bike` / `minibus`, `juggernaut` / `pickup`) | 4 | 2, 1 et 1 |
| **Total** | **50** | |

L'exploration du dataset (chapitre 3, section 3.3.2) laissait prévoir des confusions entre `truck` et `pickup`, qui se retrouvent ici, et entre `car` et `minibus`, qui restent rares (2 erreurs). Elle n'avait pas anticipé les deux autres paires importantes : `truck` / `minibus` (camions à caisse fermée proches des fourgons) et `juggernaut` / `truck` (porteurs et poids lourds articulés). À l'inverse, certaines confusions sont absentes du test : aucune voiture n'y est prise pour un poids lourd, et aucun deux-roues pour une voiture.

D'un ensemble à l'autre, les paires confondues sont les mêmes, mais leur ordre change. En validation, les confusions les plus fréquentes étaient `pickup` → `car` (7) et `truck` → `juggernaut` (7) ; en test, ce sont `truck` → `minibus` (8) et `car` → `pickup` (7). Avec 1 à 8 erreurs par case, ces variations s'expliquent par le hasard de l'échantillonnage. Il ne faut donc pas sur-interpréter l'ordre exact des confusions.

### 6.4.4 Analyse des erreurs

La figure 6.4 montre 18 des 50 images de test mal classées, tirées au hasard.

![Figure 6.4 — Exemples d'erreurs](../../figures/exemples_erreurs_test.png)

**Figure 6.4 — Dix-huit images de test mal classées (tirage aléatoire, graine 42), après prétraitement, avec leur vraie classe et la classe prédite.**

L'examen de ces images suggère plusieurs causes d'erreur :

- **Silhouettes réellement ambiguës.** Plusieurs camions `truck` à caisse fermée claire ont la forme d'un fourgon et sont prédits `minibus`. Inversement, un minibus surélevé est prédit `truck`. Certains poids lourds `juggernaut` dont la remorque est peu visible ressemblent à des porteurs et sont prédits `truck`.
- **Cas limites de l'étiquetage.** Un véhicule à trois roues muni d'une benne, rangé dans `bike`, est prédit `pickup`. Ce type de véhicule avait déjà été signalé comme ambigu au chapitre 3.
- **Orientation.** Plusieurs véhicules mal classés sont vus en diagonale, par exemple des voitures prédites `pickup` ou un pick-up prédit `minibus`. La DCT globale décrit la répartition de l'intensité dans toute l'image : un véhicule orienté différemment produit des coefficients différents, ce qui rapproche des classes autrement distinctes (chapitre 4, section 4.7).
- **Perte des détails.** Les éléments qui distinguent un pick-up d'une voiture ou d'un petit camion, comme la benne ouverte, la séparation cabine-caisse ou le nombre d'essieux, sont des détails fins que les 64 coefficients de basse fréquence ne conservent qu'en partie.

Cette analyse reste qualitative : elle porte sur 18 exemples et n'a pas été quantifiée sur les 50 erreurs.

### 6.4.5 Temps de calcul et taille du modèle

La prédiction prend environ **0,54 ms par image** (DCT, standardisation et SVM, sans la lecture ni le prétraitement de l'image), soit près de 1 800 images par seconde. Le modèle enregistré occupe 1,3 Mo (`models/trained/dct_svm_pipeline.joblib`). Ces valeurs sont compatibles avec une application interactive et avec le traitement d'une vidéo image par image. Le module de prédiction de l'application, appliqué aux fichiers image bruts, redonne exactement les prédictions obtenues dans le notebook d'évaluation.

## 6.5 Discussion

### 6.5.1 Ce qui a le plus compté

Parmi tous les choix testés, **la sélection des coefficients DCT** est celui qui a le plus d'effet. Passer de 256 à 64 coefficients a fait gagner plus de 6 points lors des premiers essais (85,8 % à 92,2 %), alors que le choix du noyau RBF plutôt que polynomial en apportait environ 7, et la standardisation 1,7. Une fois γ correctement réglé, l'effet du nombre de coefficients s'atténue entre 64 et 128, mais garder peu de coefficients reste utile : à précision égale, le modèle est plus simple et plus rapide. Ce résultat valide la démarche du chapitre 4 : choisir les coefficients d'après leur pouvoir discriminant plutôt que d'après l'énergie conservée. 64 coefficients conservent seulement 70 % de l'énergie hors DC, mais l'essentiel de l'information qui distingue les classes.

Le réglage conjoint de γ et du nombre de coefficients a aussi évité une conclusion erronée. Les premiers essais semblaient montrer un optimum marqué à 64 coefficients ; la recherche sur grille montre qu'il s'agissait en partie d'un effet de γ, et que les performances sont en réalité stables entre 64 et 128 coefficients.

### 6.5.2 Comparaison avec les travaux des auteurs du dataset

Les auteurs du dataset [1] ont entraîné des réseaux de neurones sur les mêmes 4 800 images. Ils rapportent une précision de test de **92,9 %** avec le réseau de neurones convolutif léger qu'ils proposent (9 couches, environ 17 000 paramètres), et de **99,2 %** avec un réseau VGG16 pré-entraîné dont le dernier bloc de convolution est réentraîné (21 couches, environ 15,3 millions de paramètres) [1, section 3.3]. Ils ne donnent que la précision : ni score F1, ni résultats par classe, ni matrice de confusion.

Ces chiffres ne sont pas directement comparables aux nôtres :

- **Découpage** : ils utilisent 80 % des images pour l'entraînement (3 840), 10 % pour la validation et 10 % pour le test (480 images chacun) [1, section 3.2]. L'article ne précise pas si ce découpage est stratifié. Le nôtre est 70 / 15 / 15, stratifié.
- **Doublons** : nous avons retiré 5 doublons exacts ; l'article n'en parle pas.
- **Images** : ils utilisent les images à 100 × 100 pixels, sans préciser le traitement de la couleur ; les nôtres sont en niveaux de gris à 64 × 64 pixels.
- **Incertitude** : sur 480 images de test, une précision de 92,9 % est connue à environ ± 2,3 points ; la nôtre, sur 720 images, à environ ± 2 points.

Ils donnent néanmoins un ordre de grandeur. Notre approche DCT + SVM, avec 64 caractéristiques et un modèle de 1,3 Mo, atteint une précision du même niveau que leur CNN léger : 93,1 % contre 92,9 %, un écart bien inférieur à l'incertitude des deux mesures. Elle reste en revanche nettement en dessous du réseau VGG16 affiné. Celui-ci apprend des caractéristiques bien plus riches, au prix d'un modèle environ 900 fois plus grand que leur CNN léger et d'un entraînement plus long.

### 6.5.3 Surapprentissage

Le modèle atteint 99,5 % sur l'ensemble d'entraînement, contre 93,1 % sur le test, et utilise 63 % des images d'entraînement comme vecteurs de support. Ces deux indices montrent que la frontière de décision est complexe. La règle « un écart-type » a limité ce phénomène en préférant moins de coefficients et un *C* plus petit. La validation croisée montre toutefois qu'il n'existe pas, dans la grille explorée, de configuration nettement plus régulière qui serait aussi précise : à *C* = 1, la précision baisse.

### 6.5.4 Robustesse à des perturbations des images

Toutes les images viennent d'une seule caméra : les 93,1 % ne disent rien du comportement du modèle sur d'autres prises de vue. Faute d'un second dataset aux classes compatibles, nous avons mesuré sa sensibilité à des perturbations contrôlées. Chaque perturbation est appliquée aux 720 images de test brutes, avant le prétraitement commun, puis le modèle final, inchangé, les classe (`scripts/evaluate_robustness.py`, résultats dans `results/metrics/robustesse_test.csv`). Ces mesures ne servent à aucun choix : le modèle évalué reste celui de la section 6.4.

**Tableau 6.9 — Précision du modèle final sur les images de test perturbées (720 images, IC 95 % de Wilson)**

| Famille | Perturbation | Précision | IC 95 % |
|---|---|---:|---|
| — | Aucune (référence) | **93,1 %** | 91,0 – 94,7 % |
| Géométrie | Symétrie horizontale (véhicule tourné dans l'autre sens) | **30,0 %** | 26,8 – 33,4 % |
| Géométrie | Décalage horizontal de 5 % / 10 % / 20 % de la largeur | 86,8 % / 70,4 % / 41,5 % | — |
| Géométrie | Recadrage plus serré (zoom × 1,2) / plus large (× 0,8) | 74,7 % / 76,0 % | — |
| Géométrie | Rotation de 5° / 15° (coins remplis par la couleur du bord) | 90,4 % / 62,9 % | — |
| Éclairage | Luminosité × 0,6 / × 1,4 | 78,8 % / 87,6 % | — |
| Éclairage | Contraste × 0,6 | 86,2 % | 83,5 – 88,6 % |
| Qualité | Flou gaussien de rayon 1 / 2 pixels | 93,3 % / 93,1 % | — |
| Qualité | Compression JPEG, qualité 20 | 93,1 % | 91,0 – 94,7 % |
| Qualité | Bruit gaussien, écart-type 15 niveaux de gris | 93,2 % | 91,1 – 94,8 % |

![Figure 6.5 — Robustesse du modèle final à des perturbations des images de test](../../figures/robustesse_test.png)

**Figure 6.5 — Précision du modèle final sur les images de test perturbées.** La ligne pointillée marque la précision sans perturbation.

Trois enseignements se dégagent :

- **Le modèle est insensible à la qualité de l'image.** Le flou, une forte compression JPEG et le bruit ne changent rien. C'est la conséquence directe de la méthode : ces dégradations touchent surtout les hautes fréquences, que les 64 coefficients retenus ignorent (chapitre 4, section 4.2.2).
- **Il est très sensible à la géométrie.** Un décalage de 10 % de la largeur fait perdre 23 points, un recadrage différent environ 18 points, une rotation de 15° 30 points. La DCT globale décrit la répartition de l'intensité dans toute l'image : déplacer le véhicule change tous les coefficients (chapitre 4, section 4.7). Le résultat le plus frappant est celui de la **symétrie horizontale** : un véhicule tourné dans l'autre sens n'est plus reconnu qu'à 30 %, à peine plus que le hasard (16,7 %). Comme la caméra du dataset voit tous les véhicules sous le même angle, le modèle a appris leur orientation autant que leur forme.
- **Il est moyennement sensible à l'éclairage.** Une image plus sombre (luminosité × 0,6) fait perdre 14 points. La standardisation porte sur les coefficients, et non sur l'image : elle ne compense pas un changement global de luminosité, qui modifie le coefficient DC et l'amplitude de tous les autres.

Ces mesures confirment la limite principale du travail et la précisent. Le modèle convient à une caméra fixe, avec un cadrage semblable à celui de l'entraînement. Il ne convient pas à des photos prises librement. Deux améliorations simples en découlent (chapitre 7) : enrichir l'entraînement d'images retournées, décalées et assombries (augmentation de données), et normaliser la luminosité de l'image avant la DCT.

## 6.6 Limites des résultats

- **Une seule caméra.** Toutes les images, y compris celles du test, proviennent de la même caméra, avec le même angle et le même fond. Les 93,1 % mesurés valent pour des images de cette origine. Rien ne garantit ce niveau de précision avec une autre caméra, un autre point de vue ou d'autres conditions d'éclairage ; une baisse importante est probable. La section 6.5.4 montre qu'un véhicule vu dans l'autre sens n'est reconnu qu'à 30 %, et qu'un décalage de 10 % du cadrage coûte 23 points.
- **Vues proches d'un même véhicule.** Les images sont extraites de vidéos, sans identifiant de séquence. Des vues proches d'un même véhicule peuvent se trouver à la fois dans l'ensemble d'entraînement et dans celui de test, ce qui peut rendre le résultat légèrement optimiste (chapitre 3, section 3.7).
- **Incertitude statistique.** Avec 720 images de test, la précision est connue à environ ± 2 points (intervalle de 91,0 à 94,7 %). Les différences de quelques images entre classes ou entre paires de confusions ne sont pas significatives.
- **Un seul découpage.** Les résultats reposent sur un seul découpage aléatoire des données. Un autre découpage donnerait des chiffres un peu différents, de l'ordre de l'écart-type observé entre les plis de la validation croisée (1,1 à 1,7 point).
- **Test utilisé une seule fois pour l'évaluation.** Le test a servi à évaluer la configuration retenue, et à elle seule ; la mesure de robustesse (section 6.5.4) le réutilise sur ce même modèle, sans qu'aucun choix n'en découle. Toute modification ultérieure du modèle devrait être choisie par validation croisée ou sur l'ensemble de validation, et non d'après les résultats présentés ici.

## 6.7 Conclusion

Les expériences ont conduit à une configuration simple : DCT globale de l'image 64 × 64, 64 premiers coefficients zigzag, standardisation et SVM à noyau RBF avec *C* = 3 et γ = 0,02. Évaluée une seule fois sur 720 images de test qui n'avaient servi à aucun choix, elle classe correctement **93,1 %** des images (intervalle de confiance à 95 % : 91,0 à 94,7 %), avec un F1 macro de 0,931.

`bike` et `juggernaut` sont presque toujours reconnues. Les erreurs se concentrent sur des classes visuellement proches : `truck`, `minibus`, `pickup` et `car`. Le nombre de coefficients DCT est le paramètre le plus influent, et l'information utile se trouve bien dans les basses fréquences. Le modèle est léger et rapide, ce qui permet son intégration dans l'application décrite au chapitre 5. Il résiste au flou, à la compression et au bruit, mais il est très sensible au cadrage et à l'orientation du véhicule (section 6.5.4) : ses performances restent à confirmer sur des images d'autres sources.

## Références du chapitre

[1] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, « Deep Learning-Based Vehicle Classification for Low Quality Images », *Sensors*, vol. 22, n° 13, art. 4740, 2022. doi:10.3390/s22134740.
