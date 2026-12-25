# Chapitre 4 — Méthodologie

> Rédaction : Membre 2. Relecture : Membre 1.
> Sources des chiffres : `notebooks/03_dct_analysis.ipynb` (analyse DCT), `notebooks/04_svm_experiments.ipynb` (choix du noyau, de la sélection DCT et des hyperparamètres), `results/metrics/`, `docs/decision_log.md`.
> Statut : brouillon, à relire par le Membre 1. La configuration retenue est proposée (décisions D004 et D005) et doit encore être validée par l'équipe.

## 4.1 Introduction

Le chapitre 3 a produit, pour chaque image, un tableau de 64 × 64 pixels en niveaux de gris, à valeurs dans [0, 1]. Ce chapitre décrit comment ces images sont transformées en classes de véhicules. La méthode suit une chaîne classique en vision par ordinateur : on extrait d'abord des caractéristiques de l'image, puis on les donne à un classifieur.

- **Caractéristiques** : coefficients de la transformée en cosinus discrète (DCT), qui décrit l'image comme une somme de motifs de fréquences croissantes. On ne garde que les coefficients de basse fréquence.
- **Classifieur** : machine à vecteurs de support (SVM), précédée d'une standardisation des coefficients.

Le tableau 4.1 résume la chaîne. Les sections 4.2 et 4.3 présentent la DCT et l'analyse qui a guidé le choix des coefficients ; la section 4.4 présente le SVM ; la section 4.5 décrit le pipeline qui relie ces étapes, et la section 4.6 le protocole expérimental suivi pour régler et évaluer le système. Les résultats chiffrés complets des expériences sont présentés au chapitre 6.

**Tableau 4.1 — Chaîne de traitement, pour une image**

| Étape | Entrée | Sortie | Module |
|---|---|---|---|
| Prétraitement (chapitre 3) | Image JPEG, 100 × 100, RGB | Tableau 64 × 64 × 1, `float32`, [0, 1] | `src/preprocessing/image_preprocessor.py` |
| DCT globale | Tableau 64 × 64 | 4 096 coefficients | `src/features/dct_extractor.py` |
| Sélection zigzag | 4 096 coefficients | 64 coefficients de basse fréquence | `src/features/dct_extractor.py` |
| Standardisation | Vecteur de 64 valeurs | Vecteur de 64 valeurs centrées réduites | `StandardScaler` (scikit-learn) |
| SVM à noyau RBF | Vecteur de 64 valeurs | Indice de classe (0 à 5) | `SVC` (scikit-learn) |

## 4.2 La transformée en cosinus discrète

### 4.2.1 Définition

La DCT a été proposée par Ahmed, Natarajan et Rao [1]. Nous utilisons sa forme la plus courante, la DCT de type II, en version orthonormée. Pour une image *f* de taille *M* × *N* (ici 64 × 64), le coefficient de fréquence (*u*, *v*) vaut :

$$
C(u, v) = \alpha_M(u)\,\alpha_N(v) \sum_{x=0}^{M-1} \sum_{y=0}^{N-1} f(x, y)\,
\cos\!\left[\frac{\pi (2x+1) u}{2M}\right] \cos\!\left[\frac{\pi (2y+1) v}{2N}\right]
$$

avec $\alpha_M(0) = \sqrt{1/M}$ et $\alpha_M(u) = \sqrt{2/M}$ pour $u \geq 1$ (de même pour $\alpha_N$). On obtient autant de coefficients que de pixels : 4 096 pour une image 64 × 64.

Plusieurs propriétés justifient son emploi :

- **Coefficients réels.** Contrairement à la transformée de Fourier, la DCT ne produit pas de nombres complexes : chaque coefficient est directement une caractéristique numérique.
- **Séparabilité.** La DCT 2D se calcule comme une DCT 1D sur les lignes, puis une DCT 1D sur les colonnes, avec des algorithmes rapides dérivés de la FFT. L'extraction pour les 3 355 images d'entraînement prend environ 0,2 s.
- **Orthonormalité.** La transformée conserve l'énergie (somme des carrés des valeurs) et elle est inversible : on peut reconstruire l'image à partir de ses coefficients, ce qui permet de visualiser l'information conservée (section 4.3.2).
- **Interprétation fréquentielle.** Le coefficient *C*(0, 0), appelé coefficient DC, est proportionnel à la moyenne de l'image : avec la normalisation orthonormée, il vaut 64 fois la moyenne des pixels, soit environ 34 en moyenne sur nos images. Les coefficients de faibles indices (*u*, *v*) décrivent les variations lentes (forme générale, grandes zones claires ou sombres) ; les indices élevés décrivent les variations rapides (contours fins, texture, bruit, artefacts de compression).

Dans le code, la DCT est calculée par `scipy.fft.dctn` avec l'option `norm="ortho"`.

### 4.2.2 Intérêt pour la classification

Pour des images naturelles, dont les pixels voisins sont fortement corrélés, la DCT concentre l'essentiel de l'énergie dans un petit nombre de coefficients de basse fréquence : c'est la propriété de **compaction de l'énergie**, qui la rend proche de la transformée de Karhunen-Loève optimale [2]. C'est pour cette raison qu'elle est à la base de la compression JPEG [3] : on y conserve les basses fréquences et on quantifie fortement les hautes.

Pour la classification, cette propriété permet de résumer une image de 4 096 pixels par quelques dizaines de nombres qui décrivent sa structure globale. On réduit ainsi la dimension des données avant le SVM, ce qui accélère l'apprentissage et limite le surapprentissage, tout en écartant une partie du bruit, porté surtout par les hautes fréquences. Dans notre cas, la silhouette du véhicule (longueur, hauteur, présence d'une cabine ou d'une remorque) est une information de basse fréquence : c'est elle qui distingue les classes, plus que les détails fins, peu visibles à cette résolution (chapitre 3, section 3.7).

### 4.2.3 Ordre zigzag

Pour garder « les *n* coefficients de plus basse fréquence », il faut ordonner les coefficients. Nous reprenons l'ordre zigzag de JPEG [3] : on parcourt la matrice des coefficients diagonale par diagonale, à *u* + *v* croissant, en alternant le sens de parcours. Les dix premiers coefficients sont ainsi :

(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0)

où le premier indice est la ligne et le second la colonne. Garder les *n* premiers coefficients dans cet ordre revient à garder un triangle de basses fréquences dans le coin supérieur gauche de la matrice, en traitant de façon équilibrée les fréquences horizontales et verticales. Avec *n* = 64, on conserve les diagonales *u* + *v* ≤ 9 complètes (55 coefficients) et 9 coefficients de la diagonale suivante.

### 4.2.4 DCT globale et DCT par blocs

Deux façons d'appliquer la DCT ont été comparées (figure 4.1) :

- **DCT globale** : une seule DCT sur l'image 64 × 64 entière, dont on garde les *n* premiers coefficients zigzag. Le vecteur de caractéristiques a *n* composantes. Chaque coefficient décrit un motif qui s'étend sur toute l'image.
- **DCT par blocs** : l'image est découpée en 64 blocs de 8 × 8 pixels, comme dans JPEG. On calcule la DCT de chaque bloc, on garde ses *n* premiers coefficients zigzag, et on concatène les blocs ligne par ligne. Le vecteur a 64 × *n* composantes. Cette variante décrit le contenu local de chaque zone de l'image ; avec *n* = 1, elle se réduit à une vignette 8 × 8 de l'image (la moyenne de chaque bloc).

![Figure 4.1 — DCT globale et par blocs d'une image](../../figures/dct_exemple.png)

**Figure 4.1 — Une image d'entraînement (classe `car`), sa DCT globale et sa DCT par blocs 8 × 8 (logarithme de la valeur absolue des coefficients).**

Dans les deux cas, les grandes valeurs se trouvent en haut à gauche, c'est-à-dire aux basses fréquences ; pour la DCT par blocs, cette structure se répète dans chaque bloc.

L'extraction est implémentée dans la classe `DCTExtractor`, qui suit l'interface des transformateurs de scikit-learn (méthodes `fit` et `transform`). Elle mémorise la taille des images vues à l'entraînement et refuse une image de taille différente, ce qui empêche d'appliquer le modèle à une image mal prétraitée.

## 4.3 Analyse des coefficients DCT

Avant toute expérience de classification, nous avons étudié les coefficients DCT des 3 355 images d'**entraînement** (notebook 03). Les ensembles de validation et de test n'ont pas été utilisés à cette étape, afin que le choix des coefficients ne dépende pas des images d'évaluation.

### 4.3.1 Compaction de l'énergie

Le coefficient DC porte à lui seul 91,7 % de l'énergie totale de l'image en DCT globale, et 96,9 % en DCT par blocs. Or il ne code que la luminosité moyenne, dont le chapitre 3 a montré qu'elle varie surtout avec les conditions de prise de vue et distingue mal les classes. Le critère habituel, « part de l'énergie totale conservée », n'est donc pas adapté : un seul coefficient suffit à dépasser 90 %. Nous mesurons plutôt la part de l'énergie **hors DC**, qui correspond aux variations autour de la moyenne, donc à la forme du véhicule (tableau 4.2 et figure 4.2).

**Tableau 4.2 — Nombre de coefficients nécessaires pour conserver une part de l'énergie hors DC (moyenne sur l'ensemble d'entraînement)**

| Part de l'énergie hors DC | DCT globale : *n* | DCT par blocs 8 × 8 : *n* par bloc (dimension) |
|---|---|---|
| 90 % | 538 | 24 (1 536) |
| 95 % | 1 104 | 34 (2 176) |
| 99 % | 2 564 | 50 (3 200) |

![Figure 4.2 — Compaction de l'énergie](../../figures/dct_compaction_energie.png)

**Figure 4.2 — Part de l'énergie hors DC conservée selon le nombre de coefficients, pour la DCT globale (échelle logarithmique) et la DCT par blocs 8 × 8.**

La compaction est réelle mais progressive : en DCT globale, 64 coefficients conservent 70,4 % de l'énergie hors DC, 256 en conservent 83,8 % et 1 024 en conservent 94,5 %. En DCT par blocs, 10 coefficients par bloc (640 au total) en conservent 74,4 %. Si l'on raisonnait uniquement sur l'énergie, il faudrait plusieurs centaines de coefficients.

### 4.3.2 Reconstructions

La figure 4.3 montre des images reconstruites par DCT inverse à partir des seuls coefficients conservés, les autres étant mis à zéro.

![Figure 4.3 — Reconstructions avec peu de coefficients](../../figures/dct_reconstructions.png)

**Figure 4.3 — Une image d'entraînement par classe, reconstruite à partir des 16, 64, 256 et 1 024 premiers coefficients de la DCT globale, et de 1, 3 et 10 coefficients par bloc 8 × 8.**

Avec 64 coefficients globaux, l'image est floue mais la silhouette du véhicule reste reconnaissable ; avec 256, la forme et les grands détails sont restitués. En DCT par blocs, 10 coefficients par bloc donnent une image proche de l'originale, avec un effet de blocs visible.

### 4.3.3 Pouvoir discriminant des coefficients

Conserver de l'énergie n'est pas le but : il faut conserver ce qui **distingue les classes**. Pour le mesurer, nous avons calculé pour chaque coefficient *j* le rapport de Fisher [4], qui compare la dispersion des moyennes de classe à la dispersion à l'intérieur des classes :

$$
F_j = \frac{\sum_{k} n_k \left(\mu_{k,j} - \mu_j\right)^2}{\sum_{k} \sum_{i \in k} \left(x_{i,j} - \mu_{k,j}\right)^2}
$$

où $x_{i,j}$ est la valeur du coefficient *j* pour l'image *i*, $\mu_{k,j}$ sa moyenne dans la classe *k* (qui compte $n_k$ images) et $\mu_j$ sa moyenne générale. Un rapport élevé signifie que le coefficient prend des valeurs différentes selon la classe et voisines à l'intérieur d'une classe. Le calcul porte sur les 256 coefficients globaux du carré 16 × 16 de plus basse fréquence, ordonnés en zigzag et regroupés par tranches (tableau 4.3). Jusqu'au rang 119, cet ordre coïncide avec le parcours zigzag de toute la matrice ; au-delà, la dernière tranche du tableau en diffère légèrement.

**Tableau 4.3 — Rapport de Fisher moyen par tranche de coefficients zigzag (DCT globale, ensemble d'entraînement)**

| Coefficients (rang zigzag) | Rapport de Fisher moyen |
|---|---|
| 0 (DC) | 0,088 |
| 1 à 15 | 0,274 |
| 16 à 63 | 0,098 |
| 64 à 127 | 0,028 |
| 128 à 255 | 0,007 |

Le pouvoir discriminant est maximal pour les coefficients 1 à 15, encore notable de 16 à 63, puis s'effondre : par rapport à la tranche 16 à 63, il est divisé par 3,5 de 64 à 127, et par 14 de 128 à 255. Le coefficient DC est peu discriminant (0,088), ce qui confirme l'analyse de la luminosité du chapitre 3. **L'information utile au classement est donc concentrée dans les quelque 64 premiers coefficients**, alors que l'énergie, elle, est répartie sur plusieurs centaines. Au-delà, on ajoute surtout des détails propres à chaque image et du bruit, qui risquent de gêner le classifieur.

La figure 4.4 compare les spectres moyens des six classes.

![Figure 4.4 — Spectres DCT moyens par classe](../../figures/dct_spectres_par_classe.png)

**Figure 4.4 — En haut : moyenne par classe du logarithme de |C(u, v)| pour les 16 × 16 coefficients globaux de plus basse fréquence. En bas : écart de chaque classe à la moyenne générale (rouge : plus élevé, bleu : plus faible).**

Les classes `bike` et `juggernaut` ont les spectres les plus distincts : les deux-roues sont petits et étroits, les poids lourds articulés longs et massifs. Les spectres de `car`, `pickup` et `truck` sont proches, ce qui laisse prévoir des confusions entre ces classes, en accord avec l'inspection visuelle du chapitre 3.

### 4.3.4 Conséquences pour la méthode

Cette analyse a conduit à trois choix :

1. **Garder un petit nombre de coefficients de basse fréquence**, de l'ordre de quelques dizaines, plutôt que de viser une part d'énergie élevée. Les valeurs de *n* comparées ensuite avec le SVM vont de 16 à 512 en DCT globale, et de 1 à 10 coefficients par bloc en DCT par blocs.
2. **Conserver le coefficient DC.** Il est peu discriminant seul, mais il permet au classifieur de tenir compte de la luminosité globale pour interpréter les autres coefficients. Après standardisation (section 4.4.4), il ne pèse pas plus qu'un autre coefficient.
3. **Standardiser les coefficients.** Leurs ordres de grandeur sont très différents : sur l'ensemble d'entraînement, la valeur absolue moyenne est d'environ 34 pour le DC, 1,3 pour les rangs 1 à 15, 0,5 pour les rangs 16 à 63 et 0,01 pour les plus hautes fréquences. Sans standardisation, les distances calculées par le SVM seraient dominées par les tout premiers coefficients.

## 4.4 Classification par SVM

### 4.4.1 Principe

La machine à vecteurs de support [5] est un classifieur binaire qui sépare deux classes par l'hyperplan de **marge maximale**, c'est-à-dire l'hyperplan le plus éloigné des exemples les plus proches de chaque classe. Pour des données qui ne sont pas parfaitement séparables, la formulation à marge souple autorise des erreurs, pénalisées par un paramètre *C*. Avec des étiquettes $y_i \in \{-1, +1\}$, l'apprentissage résout :

$$
\min_{w,\,b,\,\xi}\; \frac{1}{2}\lVert w \rVert^2 + C \sum_{i=1}^{m} \xi_i
\quad \text{sous les contraintes} \quad
y_i\left(w^\top \phi(x_i) + b\right) \geq 1 - \xi_i,\;\; \xi_i \geq 0
$$

où $\phi$ envoie les caractéristiques dans un espace de plus grande dimension. Le premier terme élargit la marge, le second pénalise les exemples mal placés.

- Un **petit *C*** tolère davantage d'erreurs d'entraînement et donne une frontière plus régulière.
- Un **grand *C*** cherche à classer correctement tous les exemples d'entraînement, au risque de surapprendre.

La résolution de ce problème sous sa forme duale donne une fonction de décision qui ne dépend que de produits scalaires entre exemples :

$$
f(x) = \sum_{i=1}^{m} \alpha_i\, y_i\, K(x_i, x) + b
$$

Seuls les exemples pour lesquels $\alpha_i > 0$, appelés **vecteurs de support**, interviennent. La fonction $K(x, x') = \phi(x)^\top \phi(x')$ est le **noyau** : elle permet d'obtenir une frontière non linéaire sans jamais calculer $\phi$ explicitement.

### 4.4.2 Noyaux

Trois noyaux ont été comparés :

- **linéaire** : $K(x, x') = x^\top x'$ ; la frontière est un hyperplan dans l'espace des coefficients DCT ;
- **polynomial** : $K(x, x') = (\gamma\, x^\top x' + r)^d$, avec le degré par défaut de scikit-learn, *d* = 3 ;
- **gaussien (RBF)** : $K(x, x') = \exp\left(-\gamma \lVert x - x' \rVert^2\right)$.

Le noyau RBF mesure la ressemblance de deux images par la distance entre leurs vecteurs de coefficients. Le paramètre γ fixe la portée de cette ressemblance :

- **γ grand** : seules les images très proches se ressemblent ; la frontière suit de près les exemples d'entraînement (risque de surapprentissage).
- **γ petit** : la frontière devient très lisse, presque linéaire.

Les paramètres *C* et γ interagissent et doivent être réglés ensemble, par une recherche sur grille avec validation croisée, comme le recommandent les auteurs de LIBSVM [6].

Lors des premiers essais (chapitre 6), le noyau RBF a obtenu 84,9 à 85,8 % de précision sur l'ensemble de validation, contre 74,4 à 76,0 % pour le noyau linéaire et 73,1 à 78,2 % pour le noyau polynomial, avec les mêmes 256 coefficients. Les classes ne sont donc pas linéairement séparables dans l'espace des coefficients DCT, et seul le noyau RBF a été conservé pour la suite.

### 4.4.3 Passage à six classes

Le SVM est un classifieur binaire. L'implémentation utilisée, `SVC` de scikit-learn [7], qui repose sur LIBSVM [8], traite le cas multiclasse par la stratégie **un contre un** : elle entraîne un SVM pour chaque paire de classes, soit 6 × 5 / 2 = 15 classifieurs, et attribue à une image la classe qui recueille le plus de votes. Pour l'application, les votes et les valeurs des 15 fonctions de décision sont regroupés en un score par classe (forme « un contre tous » de `decision_function`). Ces scores ordonnent les classes mais ne sont pas des probabilités : le modèle n'est pas calibré, et l'application ne doit pas les présenter comme des pourcentages de confiance.

### 4.4.4 Standardisation

Chaque coefficient est centré et réduit :

$$
z_j = \frac{x_j - \mu_j}{\sigma_j}
$$

où $\mu_j$ et $\sigma_j$ sont la moyenne et l'écart-type du coefficient *j* **sur les images d'entraînement uniquement**. Ces deux valeurs sont apprises une fois, puis appliquées telles quelles aux images de validation, de test et de l'application.

Le noyau RBF repose sur une distance euclidienne, à laquelle chaque coefficient contribue en proportion de sa dispersion. Parmi les 64 coefficients retenus, l'écart-type va de 3,7 pour le DC à environ 1,3 pour les rangs 1 à 15 et 0,6 pour les rangs 16 à 63. Sans standardisation, la distance serait dominée par le DC et les tout premiers coefficients, et les rangs 16 à 63, qui portent encore une information discriminante (tableau 4.3), compteraient peu. Lors des premiers essais, la standardisation a apporté 1,7 point de précision sur l'ensemble de validation (85,8 % contre 84,2 %).

## 4.5 Pipeline

Les trois étapes apprises (extraction DCT, standardisation, SVM) sont réunies dans un objet `Pipeline` de scikit-learn, construit par la fonction `build_pipeline` (module `src/models/svm_classifier.py`) :

```
DCTExtractor  →  StandardScaler  →  SVC
   "dct"            "scaler"        "svm"
```

Ce choix a trois avantages :

- **Pas de fuite d'information.** Lors de la validation croisée, le pipeline entier est réentraîné sur chaque sous-ensemble d'apprentissage : la moyenne et l'écart-type de la standardisation ne sont jamais calculés sur les images servant à l'évaluation.
- **Un seul objet à enregistrer.** Le modèle final est un fichier unique (`models/trained/dct_svm_pipeline.joblib`) qui contient toutes les étapes apprises. L'application le charge et l'appelle sur une image prétraitée, sans réimplémenter la DCT ni la standardisation (`docs/integration_contract.md`).
- **Réglage uniforme.** Les paramètres de toutes les étapes se règlent de la même manière (par exemple `dct__n_coeffs` ou `svm__C`), ce qui permet de chercher conjointement la sélection DCT et les hyperparamètres du SVM.

La configuration retenue à l'issue du protocole décrit à la section 4.6 est donnée dans le tableau 4.4.

**Tableau 4.4 — Configuration retenue (proposée, décisions D004 et D005)**

| Paramètre | Valeur |
|---|---|
| DCT | Globale, type II orthonormée, sur l'image 64 × 64 |
| Coefficients conservés | 64 premiers dans l'ordre zigzag, DC compris |
| Dimension du vecteur de caractéristiques | 64 |
| Standardisation | Oui (`StandardScaler`, apprise sur l'entraînement) |
| Noyau | RBF |
| *C* | 3 |
| γ | 0,02 |
| Multiclasse | Un contre un (15 classifieurs binaires) |
| Données d'apprentissage | Ensemble d'entraînement (3 355 images) |

## 4.6 Protocole expérimental

### 4.6.1 Rôle des trois ensembles

Le protocole repose sur une séparation stricte des rôles des ensembles définis au chapitre 3 :

- **entraînement (3 355 images)** : analyse des coefficients DCT, apprentissage des modèles et validation croisée ;
- **validation (720 images)** : comparaison des premières configurations, puis confirmation de la configuration retenue ;
- **test (720 images)** : évaluation finale, **réalisée une seule fois**, après que tous les choix ont été arrêtés.

Une configuration choisie parce qu'elle obtient le meilleur score sur un ensemble donne, sur ce même ensemble, une estimation optimiste de ses performances. Réserver le test à une seule mesure garantit que la précision annoncée au chapitre 6 n'est pas biaisée par nos choix.

### 4.6.2 Étapes

Le réglage s'est déroulé en quatre étapes, chacune s'appuyant sur la précédente.

**1. Analyse des coefficients** (notebook 03, ensemble d'entraînement). Elle est décrite à la section 4.3 et a fixé les valeurs de *n* à comparer.

**2. Premiers essais** (notebook 04, partie 1). Chaque configuration est entraînée sur l'ensemble d'entraînement et évaluée sur la validation. Vingt et une configurations ont été essayées :

- une configuration de référence (DCT globale, 256 coefficients, RBF, *C* = 10) ;
- la même configuration avec et sans standardisation ;
- les trois noyaux, avec deux valeurs de *C* chacun ;
- la sélection DCT : globale avec *n* ∈ {16, 32, 48, 64, 128, 256, 512}, par blocs avec *n* ∈ {1, 2, 3, 6, 10}.

Ces essais ont montré que le nombre de coefficients est le paramètre le plus influent, et que la DCT globale fait mieux que la DCT par blocs. Ils avaient toutefois une limite : avec le réglage par défaut `gamma="scale"`, γ vaut 1/*n* après standardisation, si bien que changer *n* change aussi γ.

**3. Recherche conjointe des hyperparamètres** (notebook 04, partie 2). Pour séparer ces deux effets, *n*, *C* et γ ont été cherchés ensemble sur une grille de 200 configurations :

- DCT globale, *n* ∈ {32, 48, 64, 80, 96, 128} ;
- *C* ∈ {1, 3, 10, 30, 100} ;
- γ ∈ {0,002 ; 0,005 ; 0,01 ; 0,02 ; 0,05}, valeurs fixes indépendantes de *n* ;
- pour comparaison, DCT par blocs avec 1 ou 2 coefficients par bloc, avec les mêmes *C* et γ.

Chaque configuration est évaluée par **validation croisée stratifiée à 5 plis sur l'ensemble d'entraînement seul** (`StratifiedKFold`, mélange avec la graine 42). L'ensemble d'entraînement est partagé en 5 parties de même composition par classe ; le pipeline est entraîné 5 fois sur 4 parties et évalué sur la partie restante. Le score d'une configuration est la moyenne des 5 précisions, accompagnée de son erreur standard (écart-type divisé par √5). L'ensemble de validation n'intervient pas dans cette étape.

**4. Choix et confirmation.** Plutôt que de prendre simplement la configuration au meilleur score moyen, nous appliquons la **règle « un écart-type »** [9] : parmi les configurations dont le score est à moins d'une erreur standard de la meilleure, on retient la plus simple. Une configuration est jugée plus simple si elle utilise moins de coefficients, puis, à égalité, si elle a un *C* plus petit (marge plus souple), puis un γ plus petit (frontière plus lisse). Les écarts inférieurs à l'erreur standard ne sont pas significatifs, et à performances équivalentes, un modèle plus simple généralise en général mieux.

La meilleure configuration en validation croisée (*n* = 80, *C* = 10, γ = 0,01) obtient 89,75 % ± 0,61. Dix-sept configurations sont à moins d'une erreur standard de ce score ; la plus simple est **DCT globale, 64 coefficients, *C* = 3, γ = 0,02**, avec 89,60 %. Cette configuration a ensuite été entraînée sur tout l'ensemble d'entraînement et évaluée sur la validation, qui n'avait servi à aucun choix dans cette étape : elle y obtient 92,6 %, contre 89,9 % pour la meilleure configuration en validation croisée. Le détail de ces résultats est présenté au chapitre 6.

**Évaluation finale.** Le modèle retenu, entraîné sur l'ensemble d'entraînement, est appliqué une seule fois à l'ensemble de test (notebook 05).

### 4.6.3 Métriques

Les six classes étant équilibrées (chapitre 3), la **précision globale** (proportion d'images bien classées, *accuracy*) est la métrique principale. Elle est accompagnée de son **intervalle de confiance à 95 %**, calculé par la méthode de Wilson [10], car une précision mesurée sur 720 images reste incertaine d'environ ± 2 points. Pour *k* images bien classées sur *N*, avec $\hat{p} = k/N$ et *z* = 1,96 :

$$
\frac{\hat{p} + \frac{z^2}{2N} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{N} + \frac{z^2}{4N^2}}}{1 + \frac{z^2}{N}}
$$

Elle est complétée par :

- la **précision**, le **rappel** et le **score F1 de chaque classe**, ainsi que leurs moyennes non pondérées (« macro ») ;
- la **précision équilibrée** (moyenne des rappels par classe), qui diffère peu de la précision globale ici puisque les classes sont équilibrées ;
- la **matrice de confusion**, dont les lignes sont les vraies classes et les colonnes les classes prédites, pour identifier les paires de classes confondues ;
- le **temps de prédiction** par image, pour vérifier que le système convient à une utilisation interactive.

Ces métriques sont calculées par les modules `src/evaluation/metrics.py` et `src/evaluation/confusion_matrix.py`.

### 4.6.4 Reproductibilité

Toutes les sources d'aléa sont fixées :

- le découpage des données est enregistré dans `data/metadata/dataset_split.csv` ;
- la validation croisée utilise la graine 42 ;
- l'apprentissage du SVM est déterministe.

Chaque essai est ajouté au journal `results/logs/experiments.jsonl` (configuration, scores, temps), et les tableaux de résultats sont enregistrés dans `results/metrics/`. Le modèle final est accompagné d'une fiche (`dct_svm_pipeline.json`) qui donne sa configuration, ses classes, les versions des bibliothèques et ses résultats. Des tests automatiques vérifient :

- l'extraction DCT : dimensions, ordre zigzag, découpage en blocs ;
- le pipeline et la recherche d'hyperparamètres ;
- les métriques ;
- le module de prédiction de l'application, qui retrouve, à partir des fichiers image bruts, les prédictions de l'évaluation finale.

Enfin, le notebook 06 réentraîne la configuration retenue et vérifie que l'on retrouve à l'identique le modèle enregistré, les métriques, la matrice de confusion et les prédictions publiés.

## 4.7 Limites de la méthode

- **Sensibilité à la position.** La DCT globale décrit l'image entière : un même véhicule décalé ou à une autre échelle dans l'image donne des coefficients différents. La méthode fonctionne ici parce que les véhicules sont recadrés et vus sous le même angle (chapitre 3) ; elle serait moins robuste sur des images prises sous d'autres points de vue. Le chapitre 6 (section 6.5.4) le mesure : un décalage de 10 % de la largeur fait perdre 23 points de précision, et un véhicule retourné horizontalement n'est plus reconnu qu'à 30 %.
- **Information limitée.** Garder 64 coefficients de basse fréquence élimine volontairement les détails fins, comme les roues, les vitrages ou les inscriptions, qui pourraient aider à séparer des classes proches comme `pickup` et `truck`. L'image est en outre en niveaux de gris (chapitre 3).
- **Grille discrète.** *C* et γ n'ont été cherchés que sur 5 valeurs chacun ; un réglage plus fin pourrait gagner quelques dixièmes de point, du même ordre que l'incertitude des mesures.
- **Choix sur l'ensemble de validation lors des premiers essais.** L'étape 2 a sélectionné la meilleure configuration parmi 21 essais (18 configurations distinctes, la référence ayant été répétée) sur le même ensemble de validation, ce qui rend son score légèrement optimiste. C'est pour cette raison que le choix final repose sur la validation croisée et que l'estimation finale vient du test.
- **Un seul découpage.** Toutes les mesures reposent sur un seul découpage aléatoire des données, issues d'une seule caméra. Elles ne disent pas comment le modèle se comporterait sur des images d'une autre source.
- **Pas de probabilités.** Le SVM fournit une classe et des scores, mais pas de probabilité calibrée. Obtenir une probabilité demanderait une étape de calibration supplémentaire.

## 4.8 Conclusion

La méthode retenue représente chaque image prétraitée par les 64 premiers coefficients, dans l'ordre zigzag, de sa DCT globale. Elle standardise ces coefficients, puis les classe avec un SVM à noyau RBF (*C* = 3, γ = 0,02). Le choix des coefficients repose sur une analyse menée sur l'ensemble d'entraînement : l'information qui distingue les classes se concentre dans les basses fréquences, bien plus que l'énergie de l'image. Les hyperparamètres ont été choisis par validation croisée sur l'ensemble d'entraînement et par la règle « un écart-type », puis confirmés sur la validation. L'ensemble de test est resté réservé à une évaluation unique. Le chapitre 6 présente les résultats de ces expériences et cette évaluation finale.

## Références du chapitre

[1] N. Ahmed, T. Natarajan, K. R. Rao, « Discrete Cosine Transform », *IEEE Transactions on Computers*, vol. C-23, n° 1, p. 90-93, 1974. doi:10.1109/T-C.1974.223784.

[2] K. R. Rao, P. Yip, *Discrete Cosine Transform: Algorithms, Advantages, Applications*, Academic Press, 1990.

[3] G. K. Wallace, « The JPEG Still Picture Compression Standard », *IEEE Transactions on Consumer Electronics*, vol. 38, n° 1, p. xviii-xxxiv, 1992. doi:10.1109/30.125072.

[4] R. A. Fisher, « The Use of Multiple Measurements in Taxonomic Problems », *Annals of Eugenics*, vol. 7, n° 2, p. 179-188, 1936. doi:10.1111/j.1469-1809.1936.tb02137.x.

[5] C. Cortes, V. Vapnik, « Support-Vector Networks », *Machine Learning*, vol. 20, n° 3, p. 273-297, 1995. doi:10.1007/BF00994018.

[6] C.-W. Hsu, C.-C. Chang, C.-J. Lin, *A Practical Guide to Support Vector Classification*, rapport technique, Department of Computer Science, National Taiwan University, 2003 (révisé en 2016).

[7] F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *Journal of Machine Learning Research*, vol. 12, p. 2825-2830, 2011.

[8] C.-C. Chang, C.-J. Lin, « LIBSVM: A Library for Support Vector Machines », *ACM Transactions on Intelligent Systems and Technology*, vol. 2, n° 3, art. 27, 2011. doi:10.1145/1961189.1961199.

[9] T. Hastie, R. Tibshirani, J. Friedman, *The Elements of Statistical Learning*, 2ᵉ éd., Springer, 2009, section 7.10.

[10] E. B. Wilson, « Probable Inference, the Law of Succession, and Statistical Inference », *Journal of the American Statistical Association*, vol. 22, n° 158, p. 209-212, 1927. doi:10.1080/01621459.1927.10502953.
