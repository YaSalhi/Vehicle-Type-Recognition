# Journal des décisions techniques

Toute décision qui modifie le dataset, les classes, le protocole d'évaluation, la chaîne DCT/SVM ou l'application doit être enregistrée ici.

| ID | Date | Sujet | Options considérées | Décision | Justification | Décideurs | Fichiers impactés |
|---|---|---|---|---|---|---|---|
| D001 | À compléter | Dataset principal | À compléter | À compléter | À compléter | Tous | `dataset_selection.md`, `dataset_info.json` |
| D002 | À compléter | Classes retenues | À compléter | À compléter | À compléter | Tous | `class_mapping.json` |
| D003 | À compléter | Taille et prétraitement d'entrée | À compléter | À compléter | À compléter | Tous | `integration_contract.md` |
| D004 | À compléter | Sélection des coefficients DCT | À compléter | À compléter | À compléter | Tous | `integration_contract.md` |
| D005 | À compléter | Configuration SVM finale | À compléter | À compléter | À compléter | Tous | `model_trainer.py`, rapport |
| D006 | 2026-12-12 | Nettoyage des doublons et découpage | Garder le `splits.csv` initial (5 doublons retirés) ; le régénérer depuis l'archive Zenodo officielle | Régénérer : 62 doublons exacts retirés, 4 738 images, split stratifié 70/15/15, graine 42 (**à valider par l'équipe**) | Sur `Dataset.rar` (Zenodo 8282760, MD5 `0a890092773714f5dcfcbfdf20112ce1`), l'ancien split laissait 26 paires de doublons à cheval sur deux ensembles, dont 11 entre train et test : fuite de données | À valider par tous | `data/splits.csv`, notebooks 01-02, `report/figures/` |
