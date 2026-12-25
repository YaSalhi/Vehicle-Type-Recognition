# Plan du rapport et attribution de la rédaction

| Chapitre | Dossier | Responsable principal | Relecteur(s) | Contenu attendu |
|---|---|---|---|---|
| 1. Introduction générale | `report/chapters/01_introduction/` | Membre 3 | Tous | Contexte, problématique, objectifs, contributions et organisation |
| 2. État de l'art | `report/chapters/02_state_of_art/` | Tous, coordination M3 | Tous | Reconnaissance de véhicules, DCT, SVM, travaux proches et comparaison critique |
| 3. Dataset et prétraitement | `report/chapters/03_dataset_preprocessing/` | Membre 1 | Membre 2 | Source, licence, classes, exploration, nettoyage, split et préparation |
| 4. Méthodologie | `report/chapters/04_methodology/` | Membre 2 | Membre 1 | DCT, coefficients retenus, SVM, pipeline et protocole expérimental |
| 5. Implémentation | `report/chapters/05_implementation/` | Membre 3 | Membres 1 et 2 | Architecture logicielle, modules, environnement, interface et scénarios |
| 6. Expérimentations et résultats | `report/chapters/06_experiments_results/` | Membre 2 | Membre 1 | Paramètres, métriques, tableaux, matrices de confusion, analyse des erreurs |
| 7. Conclusion et perspectives | `report/chapters/07_conclusion/` | Membre 3, contributions de tous | Tous | Bilan, limites, améliorations et perspectives |

## État de la rédaction (25/12/2026)

| Chapitre | Fichier | Rédigé par | État |
|---|---|---|---|
| 1 | `chapitre_01_introduction.md` | Membre 2 | Brouillon, à relire par le Membre 3 et par tous |
| 2 | `chapitre_02_etat_de_l_art.md` | Membre 2 | Brouillon, références vérifiées, à relire par tous |
| 3 | `chapitre_03_dataset_pretraitement.md` | Membre 1 | Relu par le Membre 2 |
| 4 | `chapitre_04_methodologie.md` | Membre 2 | Brouillon, à relire par le Membre 1 |
| 5 | `chapitre_05_implementation.md` | Membre 2 | Brouillon, à relire par le Membre 3 et le Membre 1 |
| 6 | `chapitre_06_experimentations_resultats.md` | Membre 2 | Brouillon, à relire par le Membre 1 |
| 7 | `chapitre_07_conclusion.md` | Membre 2 | Brouillon, à relire par tous |

Pages liminaires : `report/front/` (page de titre à compléter : établissement et encadrant ; résumé ; abstract).

**Assembler le rapport** : `python scripts/build_report.py` produit `report/final/rapport_final.md`, `.docx` et `.pdf`. Chaque chapitre garde sa propre liste « ## Références du chapitre » numérotée [1], [2]… ; le script les fusionne en une bibliographie commune (`report/bibliography/references.md`) et renumérote les citations. Il faut donc corriger les références dans les chapitres, jamais dans les fichiers produits. Après une modification d'un chapitre, relancer le script.

## Règles de rédaction

- Chaque résultat chiffré doit être lié à une expérience identifiable.
- Chaque figure/tableau doit avoir un numéro, un titre et une source si elle n'est pas originale.
- Les références bibliographiques doivent être vérifiables et homogènes.
- Les résultats ne doivent pas être copiés depuis un projet similaire ; ils doivent provenir de vos expériences.
- Les limites du dataset et de la méthode doivent être discutées.

## Dossier final

Placer le PDF final et, si demandé, les sources éditables dans `report/final/`.
