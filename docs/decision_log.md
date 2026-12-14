# Journal des décisions techniques

Toute décision qui modifie le dataset, les classes, le protocole d'évaluation, la chaîne DCT/SVM ou l'application doit être enregistrée ici.

| ID | Date | Sujet | Options considérées | Décision | Justification | Décideurs | Fichiers impactés |
|---|---|---|---|---|---|---|---|
| D001 | À compléter | Dataset principal | À compléter | À compléter | À compléter | Tous | `dataset_selection.md`, `dataset_info.json` |
| D002 | 2026-12-14 | Classes retenues | Garder les 6 classes du dataset ; en regrouper certaines (ex. `pickup` avec `truck`) | Proposé, **à valider par tous** : les 6 classes, indices fixés par ordre alphabétique : 0 `bike`, 1 `car`, 2 `juggernaut`, 3 `minibus`, 4 `pickup`, 5 `truck` | Dataset équilibré (800 images par classe) ; même ordre que celui déjà utilisé par `get_data`, donc aucun indice ne change | Tous | `data/metadata/class_mapping.json` |
| D003 | À compléter | Taille et prétraitement d'entrée | À compléter | À compléter | À compléter | Tous | `integration_contract.md` |
| D004 | À compléter | Sélection des coefficients DCT | À compléter | À compléter | À compléter | Tous | `integration_contract.md` |
| D005 | À compléter | Configuration SVM finale | À compléter | À compléter | À compléter | Tous | `model_trainer.py`, rapport |
