# Chapitre 5 — Implémentation

> Responsable : Membre 3. Rédaction : Membre 2, le 25/12/2026. Statut : brouillon, **à relire par le Membre 3 (responsable) et par le Membre 1**.
> Sources : code du dépôt (`src/`, `app.py`, `scripts/`), `docs/architecture.md`, `docs/integration_contract.md`, `docs/rapport_tests.md`. Figures produites par `scripts/make_application_figures.py`.

## 5.1 Introduction

Les chapitres 3 et 4 ont décrit la préparation des données et la méthode. Ce chapitre présente leur mise en œuvre logicielle :
- l'environnement de développement (5.2) ;
- l'architecture et les modules (5.3) ;
- la sauvegarde du modèle et le module de prédiction (5.4) ;
- l'application (5.5) et l'indicateur d'hésitation (5.6) ;
- l'extension vidéo et webcam (5.7) ;
- les tests (5.8).

Un principe guide toute l'implémentation : **l'entraînement et l'utilisation partagent exactement le même code** de prétraitement et d'extraction des caractéristiques. Sans ce principe, une image donnerait des coefficients DCT différents à l'entraînement et à l'utilisation, et le modèle se tromperait sans que rien ne le signale.

## 5.2 Environnement

**Tableau 5.1 — Environnement de développement et d'exécution**

| Élément | Choix |
|---|---|
| Langage | Python 3.14 (3.12 au minimum, imposé par les versions de NumPy, SciPy et scikit-learn) |
| Calcul et apprentissage | NumPy 2.5, SciPy 1.18 (DCT : `scipy.fft.dctn`), scikit-learn 1.10 (`StandardScaler`, `SVC`, `Pipeline`, validation croisée), pandas 3.1 |
| Images et vidéo | Pillow 13 (lecture, redimensionnement bilinéaire), OpenCV 5.1 (vidéo et webcam) |
| Application | Streamlit 1.69 |
| Tests | pytest 9.2 ; `streamlit.testing` pour exécuter l'application sans navigateur |
| Expériences | Notebooks Jupyter 01 à 06, exécutés de bout en bout |
| Gestion de versions | Git et GitHub, une branche par membre, fusion par demandes de fusion relues |

Les versions exactes sont figées dans `requirements.txt`. Tout l'entraînement tourne sur un processeur ordinaire : un entraînement du modèle final prend quelques secondes.

## 5.3 Architecture et modules

Le code est organisé en paquets Python sous `src/`, un par étape de la chaîne (tableau 5.2). Les notebooks, les scripts et l'application n'implémentent rien eux-mêmes : ils appellent ces paquets. Chaque étape n'est donc écrite qu'une fois.

**Tableau 5.2 — Modules du projet**

| Paquet | Contenu | Responsable |
|---|---|---|
| `src/data/` | Liste des images, détection des fichiers corrompus et des doublons, découpage stratifié, correspondance classe ↔ indice, export des tableaux prétraités | Membre 1 |
| `src/preprocessing/` | `preprocess_image` : niveaux de gris, 64 × 64 bilinéaire, valeurs dans [0, 1] | Membre 1 |
| `src/features/` | `DCTExtractor` : DCT 2D globale ou par blocs, sélection zigzag ; transformateur compatible scikit-learn | Membre 2 |
| `src/models/` | Construction du pipeline, entraînement, journal des expériences, sauvegarde, `VehiclePredictor` | Membre 2 |
| `src/evaluation/` | Métriques, intervalle de Wilson, matrices de confusion, règle d'un écart-type | Membre 2 |
| `src/application/` | Interface image, traitement vidéo et webcam (sans dépendance à Streamlit) | Membre 3 |
| `src/utils/` | Chemins du projet, configuration de l'application, journalisation | Membre 3 |
| `app.py` | Interface Streamlit | Membre 3 |
| `scripts/` | Commandes en ligne : préparation, entraînement, évaluation, prédiction, application, webcam | Tous |

Les formats échangés entre modules ont été fixés **avant** le développement dans un contrat d'intégration (`docs/integration_contract.md`). Par exemple, le prétraitement produit un tableau `float32` de forme (64, 64, 1) en niveaux de gris dans [0, 1], et les étiquettes sont les indices de `class_mapping.json`. Les trois membres ont ainsi pu travailler en parallèle.

La logique de l'application est séparée de l'interface graphique. `src/application/` ne dépend pas de Streamlit et se teste comme n'importe quelle fonction Python. `app.py` ne fait que disposer les éléments à l'écran.

## 5.4 Sauvegarde du modèle et prédiction

Le modèle final est un objet `Pipeline` de scikit-learn qui enchaîne trois étapes nommées :
- `dct` : un `DCTExtractor` (DCT globale, 64 coefficients zigzag) ;
- `scaler` : un `StandardScaler` ;
- `svm` : un `SVC` (noyau RBF, *C* = 3, γ = 0,02).

Il est enregistré en un seul fichier (`models/trained/dct_svm_pipeline.joblib`, 1,3 Mo) avec une fiche JSON qui décrit :
- la configuration et les classes ;
- les versions des bibliothèques ;
- les résultats et les décisions qui ont conduit à ce choix.

Comme la moyenne et l'écart-type de la standardisation sont stockés dans le pipeline, il est impossible de les oublier ou de les recalculer par erreur sur d'autres données.

L'application n'utilise pas ce fichier directement. Elle passe par la classe `VehiclePredictor` (`src/models/model_predictor.py`), qui :
1. accepte un chemin, une image PIL ou un tableau NumPy (au format RGB, ou BGR pour OpenCV) ;
2. applique `preprocess_image`, la fonction utilisée pour préparer les données d'entraînement ;
3. appelle le pipeline et renvoie un objet `Prediction` (classe prédite, indice, scores des six classes).

Les scores sont les sorties de `decision_function` du SVM. **Ce ne sont pas des probabilités** : l'application ne les affiche jamais en pourcentage.

Un test vérifie le critère d'intégration du projet sur 12 images de test. Depuis le fichier brut, l'entrée 64 × 64 construite par l'application est **identique au bit près** à celle de l'entraînement, et le vecteur DCT aussi. Un autre test vérifie que le module redonne exactement les prédictions de l'évaluation finale sur 60 images (10 par classe) ; le notebook `06_final_results.ipynb` fait la même vérification sur les 720 images de test.

## 5.5 Application

L'application est écrite avec Streamlit, une bibliothèque qui produit une interface web à partir d'un script Python (décision D008). Elle se lance avec `python scripts/run_application.py` et comporte trois onglets :
- **Image** : l'utilisateur téléverse une image, prend une photo avec sa webcam (`st.camera_input`) ou choisit un exemple du jeu de test. Deux curseurs permettent de recadrer une zone d'intérêt.
- **Vidéo** : extension facultative (section 5.7).
- **À propos** : description de la chaîne et de ses limites (classification et non détection, une seule caméra à l'entraînement, scores qui ne sont pas des probabilités).

La barre latérale rappelle la configuration du modèle et sa précision sur le test.

Pour une image, l'application affiche :
- la classe prédite ;
- la vraie classe, s'il s'agit d'un exemple du test ;
- l'image 64 × 64 effectivement vue par le modèle ;
- le classement des six scores ;
- un avertissement en cas d'hésitation (section 5.6).

La figure 5.1 reproduit ces étapes avec les fonctions de l'application.

![Figure 5.1 — Chaîne de l'onglet Image sur une image du test : image fournie, zone d'intérêt, entrée 64 × 64 du modèle et scores du SVM](../../figures/application_chaine_image.png)

**Figure 5.1 — Chaîne de l'onglet Image, appliquée à une image de pick-up du test.** L'image est recadrée sur la zone choisie, puis passe par le prétraitement commun (niveaux de gris, 64 × 64). Le SVM donne le score le plus élevé à `pickup`, puis à `car`, la classe avec laquelle il le confond le plus souvent.

L'entrée de l'utilisateur est contrôlée avant toute prédiction :
- extension autorisée (JPEG, PNG, BMP, WebP) ;
- taille du fichier limitée à 10 Mo ;
- image lisible, d'au moins 8 × 8 pixels et sans nombre de pixels démesuré ;
- orientation EXIF des photos de téléphone appliquée ;
- modes de couleur convertis (RGBA, palette, CMJN…).

En cas de problème, un message explique la cause au lieu d'une erreur Python. La zone d'intérêt est découpée dans l'image d'origine **avant** le prétraitement, ce qui conserve le maximum de détails.

Le modèle est chargé une seule fois par session, grâce au cache de Streamlit, puis réutilisé. Une prédiction prend environ 0,5 ms pour la DCT et le SVM, et quelques millisecondes en comptant la lecture et le prétraitement de l'image. L'application est donc instantanée pour l'utilisateur.

## 5.6 Indicateur d'hésitation

Le SVM ne fournit pas de probabilité. Nous avons néanmoins voulu signaler à l'utilisateur les prédictions peu sûres.

Pour six classes, scikit-learn entraîne 15 SVM binaires, un par paire de classes. La classe prédite est celle qui gagne le plus de duels (vote « un contre un »). Le score « un contre tous » renvoyé pour chaque classe vaut son nombre de duels gagnés, corrigé d'une petite quantité (au plus ±1/3) qui reflète la confiance des SVM binaires.

L'écart entre les deux meilleurs scores mesure donc d'abord la différence de votes entre les deux premières classes :
- un écart d'au moins 1 signifie que la première classe a gagné au moins un duel de plus que la deuxième ;
- un écart inférieur à 1 signifie que les deux classes sont presque à égalité.

**L'application signale une hésitation quand cet écart est inférieur à 1.** Ce seuil a été choisi sur l'ensemble de validation (figure 5.2). Le test n'a servi qu'à vérifier, après coup, que l'indicateur se comporte de la même façon (tableau 5.3).

![Figure 5.2 — Taux d'erreur selon l'écart entre les deux meilleurs scores, sur l'ensemble de validation](../../figures/application_hesitation.png)

**Figure 5.2 — Taux d'erreur selon l'écart entre les deux meilleurs scores (validation).** En rouge, les images signalées. La tranche 1 – 1,5 regroupe la plupart des images : la classe gagnante y remporte généralement ses 5 duels et la deuxième 4. Le taux d'erreur de la dernière tranche (19 images, dont 2 erreurs) repose sur trop peu d'images pour être interprété.

**Tableau 5.3 — Comportement de l'indicateur d'hésitation (écart < 1)**

| Ensemble | Images signalées | Erreurs parmi les images signalées | Erreurs parmi les autres | Erreurs repérées |
|---|---:|---:|---:|---:|
| Validation (choix du seuil) | 48 sur 720 (6,7 %) | 14 sur 48 (29,2 %) | 39 sur 672 (5,8 %) | 14 sur 53 |
| Test (vérification) | 39 sur 720 (5,4 %) | 9 sur 39 (23,1 %) | 41 sur 681 (6,0 %) | 9 sur 50 |

Une image signalée a environ cinq fois plus de risques d'être mal classée qu'une autre (quatre fois sur le test). L'indicateur reste toutefois **partiel** : il ne repère qu'environ un quart des erreurs. Les autres sont commises avec une nette majorité de votes : le modèle se trompe alors avec assurance, par exemple sur des silhouettes réellement ambiguës (chapitre 6, section 6.4.4).

Dans 4 cas sur 720, la classe qui a le meilleur score « un contre tous » n'est pas celle du vote, car la correction de confiance peut inverser deux classes à égalité de votes. Ces 4 cas ont tous un écart inférieur à 1, donc ils sont toujours signalés. L'application affiche toujours la classe du vote, c'est-à-dire la prédiction du SVM.

## 5.7 Extension vidéo et webcam

Le cahier des charges proposait, en extension facultative, la classification sur une vidéo ou un flux de webcam à partir d'une zone d'intérêt. Le modèle a appris sur des images qui contiennent un seul véhicule recadré. Sans détecteur, il n'est donc fiable que sur une zone fixe où passent les véhicules. Nous avons retenu cette solution (décision D009, tableau 5.4) plutôt qu'une détection automatique, qui aurait demandé un second modèle (par exemple YOLO) et sortait du périmètre.

**Tableau 5.4 — Traitement d'une vidéo**

| Étape | Choix | Raison |
|---|---|---|
| Zone d'intérêt | Fixe, choisie par l'utilisateur sur la première trame | Pas de détection : le véhicule doit passer dans la zone |
| Échantillonnage | Une trame sur 5 (réglable), au plus 300 trames | Des trames successives sont presque identiques ; limite le temps de calcul |
| Classification | Zone recadrée, convertie de BGR (OpenCV) en RGB, puis `VehiclePredictor` | Même chaîne que pour une image |
| Lissage | Vote majoritaire sur les 5 dernières prédictions ; en cas d'égalité, la plus récente l'emporte | Évite que l'étiquette change à chaque trame |
| Résultat | Classe majoritaire, part des trames qui la donnent, frise trame par trame, vidéo annotée téléchargeable | — |

La conversion BGR → RGB est indispensable. OpenCV fournit les canaux dans l'ordre bleu-vert-rouge, et la conversion en niveaux de gris pondère différemment le rouge et le bleu : sans cette conversion, l'entrée du modèle serait différente (chapitre 3, section 3.6.4).

Aucune vraie vidéo de trafic issue de la caméra du dataset n'était disponible. Nous avons donc écrit une fonction qui fabrique une **vidéo de démonstration** : des images du test défilent au même endroit d'un fond gris, 1,5 seconde chacune. Elle sert à la fois à la démonstration dans l'application et aux tests automatiques. La figure 5.3 montre que la chaîne vidéo classe correctement chaque segment malgré la compression vidéo (mp4v). Le vote glissant introduit un retard de deux trames analysées à chaque changement de véhicule : c'est le prix de la stabilité de l'étiquette.

![Figure 5.3 — Vidéo de démonstration : une image de test par classe, et classe prédite au fil du temps](../../figures/application_video_demo.png)

**Figure 5.3 — Classe prédite au fil de la vidéo de démonstration.** En bleu, la prédiction de chaque trame analysée ; en rouge, après le vote sur les 5 dernières prédictions, décalée légèrement vers le haut pour rester visible.

Pour la webcam, le script `scripts/run_webcam.py` ouvre une fenêtre OpenCV. L'utilisateur dessine la zone d'intérêt à la souris, et l'étiquette lissée s'affiche en direct sur l'image. Les touches permettent de redessiner la zone ou d'enregistrer une capture. Dans l'application web, la webcam sert à prendre une photo, classée comme une image téléversée.

Cette extension a des limites claires :
- elle ne fonctionne que si un seul véhicule occupe la zone ;
- les performances sur des vidéos d'une autre caméra n'ont pas été mesurées ;
- le script webcam n'a pas été essayé avec une vraie caméra, seule sa logique de traitement est testée.

## 5.8 Tests

Le projet compte **214 tests automatiques**, tous réussis, exécutés par `python -m pytest` en une minute environ (tableau 5.5). Les tests qui ont besoin des images brutes ou du modèle final sont ignorés, et non en échec, quand ces fichiers sont absents.

**Tableau 5.5 — Tests automatiques**

| Niveau | Fichiers | Tests | Exemples de vérifications |
|---|---|---:|---|
| Unitaire, données | `test_data_loader.py`, `test_preprocessing.py` | 57 | Doublons retirés, split sans recouvrement et reproductible, prétraitement identique à PIL |
| Unitaire, méthode | `test_dct_extractor.py`, `test_svm_classifier.py`, `test_evaluation.py`, `test_model_comparator.py` | 62 | DCT inversible et conservant l'énergie, ordre zigzag de JPEG, pipeline dans l'ordre du contrat, intervalle de Wilson |
| Module de prédiction et commandes | `test_model_predictor.py`, `test_scripts_model.py`, `test_utils.py` | 41 | Prédictions identiques à l'évaluation finale, la configuration retenue redonne le modèle final |
| Application | `test_application.py` | 34 | Refus des entrées invalides, ROI appliquée avant le prétraitement, vidéo synthétique, webcam simulée, application lancée sans navigateur |
| Système | `test_systeme.py`, `test_robustesse.py` | 20 | Un test par critère d'acceptation, par les commandes qu'un utilisateur lance réellement ; outils de la mesure de robustesse |

Les tests système vérifient les six critères d'acceptation du cahier des charges :
1. une image fournie donne une classe ;
2. la chaîne de prédiction réutilise exactement le prétraitement et la DCT de l'entraînement ;
3. les résultats viennent d'un ensemble de test isolé ;
4. les expériences sont traçables ;
5. les instructions de reproduction existent et fonctionnent ;
6. l'application annonce ses limites.

Le compte rendu détaillé, avec ce qui n'a pas été testé, se trouve dans `docs/rapport_tests.md`. Le notebook `06_final_results.ipynb` complète ces tests : il réentraîne la configuration retenue et retrouve exactement le modèle et les résultats publiés.

## 5.9 Conclusion

L'implémentation relie les étapes des chapitres 3 et 4 en une chaîne unique et testée. Le même pipeline enregistré sert à l'évaluation et à l'application, et un test garantit que l'application construit exactement les mêmes entrées que l'entraînement. L'application permet de classer une image, une photo ou une vidéo sur une zone fixe. Elle indique quand le modèle hésite et rappelle ses limites. Le chapitre 6 présente les résultats obtenus avec ce système.
