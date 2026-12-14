# Journal des décisions techniques

Toute décision qui modifie le dataset, les classes, le protocole d'évaluation, la chaîne DCT/SVM ou l'application doit être enregistrée ici.

| ID | Date | Sujet | Options considérées | Décision | Justification | Décideurs | Fichiers impactés |
|---|---|---|---|---|---|---|---|
| D001 | 2026-12-14 | Dataset principal | Zenodo 6634554 (Tas et al., 2022) ; Zenodo 8282760 (version 2023) | Proposé, **à valider par tous** : Zenodo 6634554, copie déjà utilisée par le Membre 1 | Identique octet par octet à la copie du Membre 1 et cohérent avec le split. Le 8282760 a d'autres images, la classe `jaggernaut` et 62 doublons exacts | Tous | `docs/dataset_selection.md`, `data/metadata/dataset_info.json` |
| D002 | 2026-12-14 | Classes retenues | Garder les 6 classes du dataset ; en regrouper certaines (ex. `pickup` avec `truck`) | Proposé, **à valider par tous** : les 6 classes, indices fixés par ordre alphabétique : 0 `bike`, 1 `car`, 2 `juggernaut`, 3 `minibus`, 4 `pickup`, 5 `truck` | Dataset équilibré (800 images par classe) ; même ordre que celui déjà utilisé par `get_data`, donc aucun indice ne change | Tous | `data/metadata/class_mapping.json` |
| D003 | 2026-12-14 | Taille et prétraitement d'entrée | Garder 100 × 100 ou réduire ; gris ou RGB | Proposé, **à valider par tous** : niveaux de gris (PIL `convert("L")`), 64 × 64 px en bilinéaire (PIL), `float32` dans [0, 1] | Déjà utilisé par le code du Membre 1. Environ 59 % de pixels en moins que 100 × 100, une seule composante pour la DCT. Limite : l'information de couleur est perdue | Tous | `docs/integration_contract.md`, `src/preprocessing/image_preprocessor.py` |
| D004 | À compléter | Sélection des coefficients DCT | À compléter | À compléter | À compléter | Tous | `integration_contract.md` |
| D005 | À compléter | Configuration SVM finale | À compléter | À compléter | À compléter | Tous | `model_trainer.py`, rapport |
