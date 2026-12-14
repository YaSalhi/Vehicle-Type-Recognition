# Tableau de suivi des tâches

> Mettre à jour ce tableau pendant les réunions. Remplacer les responsables par les noms des membres.

Statuts proposés : `À faire` · `En cours` · `À relire` · `Bloqué` · `Terminé`.

| ID | Tâche | Responsable | Dépendance | Statut | Échéance | Lien / remarque |
|---|---|---|---|---|---|---|
| T01 | Valider la problématique et le périmètre | Tous | — | À faire | Semaine 1 | |
| T02 | Comparer les datasets et licences | Membre 1 | T01 | En cours | Semaine 1 | Le dataset retenu est documenté (source, licence CC-BY 4.0, critères) dans `docs/dataset_selection.md`. Il manque la comparaison avec les autres datasets envisagés. |
| T03 | Choisir le dataset principal et les classes | Tous (M1 pilote) | T02 | À relire | Semaine 1 | Proposé : Zenodo 6634554, 6 classes (`class_mapping.json`). Décisions D001 et D002 à valider en équipe. |
| T04 | Définir les formats d'entrée/sortie des modules | Tous (M3 pilote) | T01 | À faire | Semaine 1 | `integration_contract.md` |
| T05 | Explorer et contrôler le dataset | Membre 1 | T03 | Terminé | Semaine 2 | `notebooks/01_dataset_exploration.ipynb`, figures dans `report/figures/` (PR #1). Source du dataset corrigée (PR #2). |
| T06 | Préparer les splits et métadonnées | Membre 1 | T05 | À relire | Semaine 2 | PR #5 : `data/metadata/` contient `dataset_split.csv` (70/15/15 stratifié, graine 42, 5 doublons retirés), `class_mapping.json` et `dataset_info.json`. Script `scripts/prepare_dataset.py`. |
| T07 | Implémenter le prétraitement | Membre 1 | T04 | À relire | Semaine 2 | PR #5 : `src/preprocessing/` et `src/data/`, `load_processed`, tests (57) et contrat d'intégration §2 bis. Décisions D003 et D006 à valider. |
| T08 | Implémenter l'extraction DCT | Membre 2 | T04 | À faire | Semaine 2 | |
| T09 | Construire les premiers essais SVM | Membre 2 | T08 | À faire | Semaine 3 | |
| T10 | Comparer les paramètres et configurations | Membre 2 | T09 | À faire | Semaine 3-4 | |
| T11 | Produire les métriques et matrices de confusion | Membre 2 | T10 | À faire | Semaine 4-5 | |
| T12 | Construire l'interface de prédiction sur image | Membre 3 | T04 | À faire | Semaine 3 | |
| T13 | Intégrer le pipeline entraîné dans l'application | Membre 3 | T10 | À faire | Semaine 4 | |
| T14 | Tester le système complet | Tous (M3 pilote) | T11, T13 | À faire | Semaine 5 | |
| T15 | Réaliser l'extension vidéo/webcam si retenue | Membre 3 | T14 | À faire | Semaine 5 | Optionnelle |
| T16 | Rédiger les chapitres du rapport | Tous | Résultats disponibles | À faire | Semaine 3-6 | Voir `report_plan.md` |
| T17 | Assembler et relire le rapport final | Membre 3 | T16 | À faire | Semaine 6 | |
| T18 | Vérifier README, dépôt et reproductibilité | Tous (M3 pilote) | T14, T17 | À faire | Semaine 6 | |

## Blocages et actions

| Date | ID tâche | Blocage | Personne concernée | Action décidée | Responsable de l'action | État |
|---|---|---|---|---|---|---|
| 2026-12-14 | T03, T06, T07 | Décisions D001, D002, D003, D006 et contrat d'intégration proposés mais non validés ; ils bloquent le passage de ces tâches à « Terminé ». Le Membre 2 (T08) attend aussi le contrat validé (T04). | Tous | Valider en réunion, puis fusionner la PR #5 | Membre 3 (coordination), Membre 1 | Ouvert |
| 2026-12-14 | T06 | Choix entre `data/raw/dataset_primary/` (prévu par la structure) et `data/raw/Dataset_Vehicles/` (utilisé par le code) | Membre 1 | À trancher, puis consigner dans `decision_log.md` | Membre 1 | Ouvert |
