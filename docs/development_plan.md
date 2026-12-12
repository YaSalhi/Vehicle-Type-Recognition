# Plan de développement — proposition sur 6 semaines

Estimation indicative : environ 10 à 12 heures par personne et par semaine. À adapter selon le calendrier du module et les disponibilités.

| Semaine | Objectif d'équipe | Membre 1 — Données | Membre 2 — DCT/SVM | Membre 3 — Application/intégration | Jalon de sortie |
|---|---|---|---|---|---|
| 1 | Cadrer et préparer le dépôt | Étudier les datasets et leur licence | Étudier DCT/SVM et proposer protocole d'expérimentation | Créer dépôt, structure et documents de pilotage | Dataset choisi et interfaces initiales convenues |
| 2 | Construire les premiers modules | Charger, analyser et prétraiter les images | Prototype DCT et premier essai SVM sur petit échantillon | Squelette de l'application et scénarios d'utilisation | Première chaîne partielle démontrable |
| 3 | Produire un modèle initial | Finaliser split et métadonnées | Entraîner, comparer blocs DCT et noyaux SVM | Préparer le chargement du modèle et l'écran image | Premiers résultats chiffrés |
| 4 | Intégrer le pipeline | Vérifier la cohérence des données | Finaliser pipeline et artefact candidat | Connecter l'application au vrai pipeline | Prédiction d'une image depuis l'application |
| 5 | Valider et améliorer | Vérifier les cas difficiles et le split | Évaluation finale, analyse des erreurs et mesures | Tests d'intégration ; vidéo/ROI facultative | Résultats reproductibles et application stabilisée |
| 6 | Livrer | Rédiger et relire le chapitre données | Rédiger méthode et résultats | Assembler rapport, README et démonstration | Code, rapport PDF et dépôt final |

## Mode de travail recommandé

### En parallèle

Pendant les semaines 1 à 3, les trois membres peuvent avancer en parallèle après avoir convenu des interfaces. Le Membre 2 peut utiliser un petit jeu d'images de test au début, sans attendre le dataset final. Le Membre 3 peut construire une interface avec un résultat temporaire clairement marqué comme fictif.

### Successivement

L'intégration doit ensuite suivre les dépendances :
1. dataset et prétraitement validés ;
2. extraction DCT et pipeline SVM validés ;
3. modèle connecté à l'application ;
4. tests globaux et rapport final.

## Réunions

- Deux points courts par semaine : avancement, blocages, dépendances.
- Une revue de fin de semaine : démonstration du livrable, contrôle de qualité, mise à jour du tableau des tâches.
- Les décisions techniques importantes sont inscrites dans `decision_log.md`.
