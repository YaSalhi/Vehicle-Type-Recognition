# Plan de travail pour terminer le projet

> Rédigé le 25/12/2026 par le Membre 2 (SALHI Yassine), qui prend en charge, avec l'accord de l'équipe, les tâches restantes des trois rôles.
> Tout ce qui est produit dans ce cadre reste **à relire et à valider** par le membre responsable du rôle concerné (`docs/file_ownership.md`) : les statuts passent à « À relire », jamais directement à « Terminé », et les nouvelles décisions sont inscrites comme « Proposé ».

## 1. Point de départ

État de `develop` au 24/12/2026 (PR #1 à #25) :

| Domaine | État |
|---|---|
| Données (Membre 1) | Dataset, nettoyage, découpage, prétraitement et données préparées terminés (T03, T05–T07). T02 incomplète (pas de comparaison avec d'autres datasets). Blocage ouvert : `data/raw/dataset_primary/` (structure) contre `data/raw/Dataset_Vehicles/` (code). Deux commits du chapitre 3 sur `feature/member1-data`, sans PR |
| DCT, SVM, évaluation (Membre 2) | T08–T11 faites, à relire. Modèle final (93,1 % sur test), module de prédiction, notebooks 03–06, chapitres 4 et 6. Scripts `train_model.py` et `evaluate_model.py` sur `feature/member2-dct-svm`, sans PR. D004 et D005 proposées |
| Application (Membre 3) | Rien de fait : `app.py`, `src/application/*`, `src/utils/*`, `scripts/run_application.py`, `tests/test_application.py` vides (T04, T12–T15) |
| Rapport | Chapitres 3, 4 et 6 écrits ; chapitres 1, 2, 5 et 7 à écrire ; ni bibliographie commune, ni assemblage, ni PDF (T16, T17) |
| Dépôt | README encore celui du squelette (« fichiers Python volontairement vides ») ; dépendances non figées (T18) |

## 2. Organisation Git

- **Branche centrale** : `integration/projet-complet`, créée depuis `develop`. Elle reçoit toutes les tâches ci-dessous ; elle sera proposée ensuite en PR vers `develop`, puis de `develop` vers `main`, par l'équipe.
- **Une branche par tâche** : `task/NN-nom`, créée depuis la branche centrale, fusionnée dans la branche centrale (`--no-ff`) une fois la tâche terminée et les tests passés.
- **`main` et `develop` ne sont pas modifiées.**
- Les branches existantes non fusionnées (`feature/member1-data`, `feature/member2-dct-svm`) sont fusionnées dans la branche centrale pour ne rien perdre.
- Chaque fusion est précédée de `pytest` ; les notebooks modifiés sont réexécutés.

## 3. Tâches

| N° | Branche | Rôle d'origine | Tâche(s) du tableau | Contenu | Critère de fin |
|---|---|---|---|---|---|
| 00 | `task/00-plan-travail` | — | — | Ce plan | Plan relu dans la branche centrale |
| 01 | *(fusion)* `feature/member1-data`, `feature/member2-dct-svm` | M1, M2 | T16, T18 | Chapitre 3 complété ; scripts d'entraînement et d'évaluation | Fusion sans conflit, tests verts |
| 02 | `task/02-datasets-structure` | M1 | T02, blocage T06 | Comparaison du dataset retenu avec 3 à 4 datasets publics (taille, classes, origine, licence) dans `dataset_selection.md` ; décision sur le dossier des données brutes (D007) et mise à jour de la structure | Critères de choix explicites et sources vérifiables |
| 03 | `task/03-utils` | M3 | T04 | `src/utils/` : chemins, configuration de l'application, journalisation | Modules testés et utilisés par l'application |
| 04 | `task/04-interface-image` | M3 | T12, T13 | `src/application/image_interface.py` (lecture d'image téléversée, recadrage ROI, prédiction via `load_predictor`, mise en forme des scores) ; `app.py` (interface Streamlit) ; `scripts/run_application.py` ; décision D008 (interface Streamlit) | Une image fournie par l'utilisateur donne une classe prédite (critère d'acceptation 1) |
| 05 | `task/05-video-webcam` | M3 | T15 (optionnelle) | `video_processor.py` (lecture d'une vidéo, ROI fixe, échantillonnage des trames, vote temporel, vidéo annotée) ; `webcam_processor.py` (flux caméra avec ROI choisie à la souris) ; onglet vidéo dans l'application ; décision D009 | Vidéo de test classée image par image, sans réimplémenter le prétraitement |
| 06 | `task/06-tests-systeme` | Tous (M3 pilote) | T14 | `tests/test_application.py` : interface, vidéo, application Streamlit lancée sans navigateur (`AppTest`), chaîne complète fichier → classe ; compte rendu des tests | Tous les tests passent ; scénarios documentés |
| 07 | `task/07-documentation` | Tous (M3 pilote) | T04, T18 | README complet (installation, données, commandes, résultats, structure) ; `architecture.md`, contrat d'intégration (§5 vidéo, §7 application), `file_ownership.md`, `project_tree.txt` ; dépendances figées avec les versions testées | Un nouvel arrivant peut tout reproduire avec le README |
| 08 | `task/08-rapport-ch1-ch2` | M3, tous | T16 | Chapitre 1 (introduction) et chapitre 2 (état de l'art : reconnaissance de véhicules, DCT, SVM, travaux proches) | Références vérifiables |
| 09 | `task/09-rapport-ch5-ch7` | M3 | T16 | Chapitre 5 (implémentation : architecture, modules, application, tests) et chapitre 7 (conclusion, limites, perspectives) | Cohérents avec le code livré |
| 10 | `task/10-rapport-final` | M3 | T17 | Page de titre, résumé, abstract, table des matières, bibliographie commune ; script `scripts/build_report.py` qui assemble les chapitres ; rapport final en Markdown, DOCX et PDF dans `report/final/` | PDF lisible, figures et formules rendues |
| 11 | `task/11-suivi` | Tous | — | Mise à jour de `task_board.md`, `decision_log.md`, `report_plan.md` | Statuts cohérents avec l'état réel |
| 12+ | `task/12-revue-*` | — | — | Revues critiques successives de tout le projet et corrections | Voir section 5 |

## 3 bis. Avancement (25/12/2026)

Tâches 00 à 11 réalisées, chacune sur sa branche `task/NN-…` et fusionnée (`--no-ff`) dans `integration/projet-complet`. Suite de tests : 214 réussis. Rapport assemblé dans `report/final/` (61 pages). Les revues critiques (tâches 12 et suivantes) sont consignées dans la section 7.

## 4. Ordre et dépendances

1. 00 → 01 (base de travail complète).
2. 02 et 03 en premier (indépendantes).
3. 04 dépend de 03 ; 05 dépend de 04 ; 06 dépend de 04 et 05.
4. 07 après 04–06 (décrire ce qui existe réellement).
5. 08 et 09 après 06 (le chapitre 5 décrit l'application livrée) ; 10 après tous les chapitres ; 11 en dernier.

## 5. Revue critique continue

Après la dernière tâche, des revues complètes du dépôt sont menées à intervalles réguliers. Chacune vérifie :

- **Exactitude** : chaque chiffre du rapport et du README correspond à un fichier de `results/` ou à un notebook ;
- **Cohérence** : mêmes valeurs, mêmes noms et mêmes statuts dans le code, les documents et le rapport ;
- **Choix techniques** : pertinence et limites (prétraitement, sélection DCT, protocole, interface), alternatives non explorées ;
- **Qualité du code** : tests, cas d'erreur, duplication, dépendances ;
- **Reproductibilité** : commandes du README réellement exécutables.

Les corrections sont faites sur des branches `task/12-revue-…`, fusionnées dans la branche centrale.

## 6. Ce qui reste à l'équipe

Ces points ne peuvent pas être faits à la place des membres :

- valider en réunion les décisions proposées (D004, D005, D007 à D009) ;
- relire les tâches et chapitres produits pour un autre rôle, puis passer leurs statuts à « Terminé » ;
- ouvrir les PR `integration/projet-complet` → `develop`, puis `develop` → `main`.
- compléter la page de titre du rapport (`report/front/metadata.yaml` : établissement, encadrant), puis relancer `python scripts/build_report.py`.

## 7. Journal des revues critiques

| Revue | Branche | Constats | Corrections |
|---|---|---|---|
| 1 (25/12/2026) | `task/12-revue-1` | Audit indépendant des chiffres et renvois du rapport : aucun résultat principal faux ; imprécisions (nombre de prédictions vérifiées par les tests, 21 essais = 18 configurations, gain de la standardisation 1,7 et non 1,6 point, paires de confusion anticipées au chapitre 3, comparaison « mêmes images » avec Tas et al., nuance sur 256 coefficients, égalité de *C* dans le tableau 6.4, renvoi erroné du chapitre 2). L'application affirmait que le meilleur score désigne toujours la classe prédite (faux dans 4 cas sur 720). Limites notées : rotation des vidéos de téléphone non appliquée par OpenCV ; vidéo annotée mp4v lisible avec VLC mais pas toujours dans un navigateur | Chapitres 2, 4, 5, 6, 7 et D009 corrigés ; message et légende de l'application ; contrat §5 bis ; rapport final reconstruit |
| 2 (25/12/2026) | `task/13-revue-2` | Reproductibilité : toutes les commandes du README exécutées (vérification du dataset, entraînement de la configuration retenue → 92,64 % sur val comme publié, évaluation, prédiction, `--check`) ; scripts protégés contre l'écrasement. Écart : le README et le chapitre 5 annonçaient Python 3.11, alors que NumPy, SciPy et scikit-learn aux versions figées exigent 3.12 | README, chapitre 5 et `requirements.txt` corrigés ; option `--no-log` documentée ; `test_critere5_dependances_figees` vérifie désormais la version minimale de Python ; rapport reconstruit |
| 3 (25/12/2026) | `task/14-revue-3` | Rendu du rapport final (PDF, 61 pages) : aucun reste de syntaxe Markdown, 17 figures sur 17, formules rendues par Word, table des matières à jour, pages peu remplies = fins de chapitre. Seuls champs restants : établissement et encadrant (page de titre). Défaut : bibliographie justifiée, avec de grands blancs autour des DOI | Style « Bibliographie » aligné à gauche avec retrait suspendu dans `build_report.py` ; rapport reconstruit |
| 4 (25/12/2026) | `task/15-revue-4` | Qualité du code : deux imports inutilisés ; les captures webcam (touche s) étaient écrites dans `results/predictions/`, suivi par Git ; la vidéo annotée de l'application utilisait un nom de fichier temporaire fixe, partagé entre sessions. Restent acceptables : les vidéos téléversées restent dans le dossier temporaire du système jusqu'à son nettoyage ; la vidéo de démonstration est commune à toutes les sessions (contenu identique) | Imports retirés ; `results/predictions/webcam_*.png` ignoré par Git ; fichier temporaire propre à chaque analyse, supprimé après lecture ; tests application et système : 50 réussis |
| 5 (25/12/2026) | `task/16-revue-5` | Cohérence code / documents : valeurs par défaut de l'application, seuil d'hésitation, statuts des décisions et fiche du modèle cohérents. Documents restés dans l'état de départ : titre « Configuration initiale à décider » du contrat (§5, pourtant rempli), « Décisions à valider » du cahier des charges sans état, journal des réunions vide | Titre du §5 du contrat corrigé ; état des décisions ajouté au cahier des charges ; ordre du jour de la réunion de validation préparé dans `meeting_log.md` (aucune réunion inventée) |
| 6 (25/12/2026) | `task/17-revue-6` | Choix techniques : la sensibilité de la DCT globale au cadrage était affirmée (chapitre 4) mais jamais mesurée, et l'extension « test de robustesse » du cahier des charges n'était pas faite. Mesure sur les 720 images de test perturbées : flou, JPEG et bruit sans effet ; décalage de 10 % → 70,4 % ; recadrage → 75 % ; rotation 15° → 62,9 % ; luminosité × 0,6 → 78,8 % ; **symétrie horizontale → 30,0 %** (le modèle a appris l'orientation unique de la caméra). Un premier essai avec des coins noirs à la rotation exagérait la perte (18,5 %) : corrigé avant publication | `scripts/evaluate_robustness.py`, `results/metrics/robustesse_test.csv`, figure 6.5 ; section 6.5.4 ; chapitres 1, 4, 6, 7, résumé, README et onglet « À propos » mis à jour ; augmentation par symétrie désignée comme première amélioration ; 4 tests (`tests/test_robustesse.py`) ; 214 tests réussis |
