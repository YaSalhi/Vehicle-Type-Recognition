# Chapitre 7 — Conclusion et perspectives

> Responsable : Membre 3, contributions de tous. Rédaction : Membre 2, le 25/12/2026. Statut : brouillon, **à relire par tous**.

## 7.1 Bilan

Ce projet visait à reconnaître le type d'un véhicule à partir d'une image, avec des caractéristiques DCT et un classifieur SVM. La question posée dans l'introduction était la suivante : quelques dizaines de coefficients DCT de basse fréquence suffisent-ils à distinguer six types de véhicules, et avec quelle précision par rapport aux réseaux de neurones ?

La réponse est **oui, avec une précision du même ordre qu'un petit réseau convolutif, mais nettement inférieure à celle d'un grand réseau pré-entraîné**. Le système final s'appuie sur le dataset de Tas et al. (4 795 images après retrait des doublons, six classes équilibrées). Il fonctionne en quatre étapes :
1. il convertit chaque image en niveaux de gris de 64 × 64 pixels ;
2. il en calcule la DCT globale et garde les 64 premiers coefficients dans l'ordre zigzag ;
3. il standardise ces coefficients ;
4. il les classe avec un SVM à noyau RBF (*C* = 3, γ = 0,02).

Sur 720 images de test qui n'avaient servi à aucun choix, il atteint **93,1 %** de précision (intervalle de confiance à 95 % : 91,0 à 94,7 %), avec un F1 macro de 0,931. Sur le même dataset, les auteurs rapportent 92,9 % pour leur réseau convolutif léger et 99,2 % pour un VGG16 affiné [1]. Les découpages diffèrent, et la comparaison n'indique donc qu'un ordre de grandeur.

Les points saillants des expériences sont les suivants :
- **L'information utile est dans les basses fréquences**, mais il ne faut pas en garder trop. Avec 64 coefficients, la précision de validation est de 92 % ; avec 256, elle descend à 86 %. Une partie de cet écart venait toutefois du réglage de γ : une fois γ réglé pour chaque nombre de coefficients, les résultats sont stables entre 64 et 128 coefficients (89,2 à 89,7 % en validation croisée). Le nombre de coefficients reste le paramètre qui a le plus compté.
- **La standardisation aide, sans être décisive** : sans elle, les coefficients de grande amplitude dominent le noyau RBF, et la précision de validation passe de 85,8 % à 84,2 % dans la configuration de référence.
- **Les erreurs se concentrent sur des classes proches** : `truck` / `minibus` et `pickup` / `car`. Les motos et les poids lourds articulés sont presque toujours reconnus.
- **Le modèle est léger et rapide** : 1,3 Mo et environ 0,5 ms par image, sans processeur graphique.

Au-delà du score, le projet livre une chaîne logicielle complète et vérifiable :
- un pipeline unique, partagé par l'évaluation et l'application ;
- une application qui classe une image, une photo ou une vidéo sur une zone fixe, et signale les prédictions hésitantes ;
- 214 tests automatiques, dont un par critère d'acceptation ;
- un journal des expériences et un journal des décisions ;
- un notebook qui reproduit exactement le modèle et les résultats publiés.

## 7.2 Limites

Ces limites sont détaillées aux chapitres 3, 4 et 6. Les plus importantes sont les suivantes :

- **Une seule caméra.** Toutes les images viennent d'une caméra de surveillance fixe, avec le même angle et le même fond. Les 93,1 % valent pour des images de cette origine ; sur une autre caméra, une baisse importante est probable. C'est la limite principale du travail.
- **Une description globale de l'image.** La DCT globale dépend de la position, de l'échelle et de l'orientation du véhicule. La méthode suppose des véhicules recadrés et vus sous le même angle. Sur les images de test perturbées (chapitre 6, section 6.5.4), un décalage de 10 % du cadrage coûte 23 points, et un véhicule vu dans l'autre sens n'est reconnu qu'à 30 %. À l'inverse, le flou, la compression et le bruit n'ont aucun effet.
- **Des détails perdus.** Les 64 coefficients de basse fréquence et le passage en niveaux de gris éliminent des indices utiles pour séparer les classes proches, comme la benne d'un pick-up, le nombre d'essieux ou la couleur.
- **Classification, pas détection.** Le système ne localise pas les véhicules. Dans une vidéo, l'utilisateur doit indiquer une zone fixe où passe un seul véhicule.
- **Évaluation sur un seul découpage**, avec un risque de vues proches d'un même véhicule de part et d'autre du découpage, faute d'identifiant de séquence dans le dataset.
- **Pas de probabilités calibrées.** L'indicateur d'hésitation est utile, mais il ne repère qu'environ un quart des erreurs.

## 7.3 Perspectives

Les pistes ci-dessous sont classées de la plus simple à la plus ambitieuse.

1. **Mesurer la robustesse sur d'autres caméras.** C'est la priorité : les perturbations simulées du chapitre 6 indiquent une forte sensibilité au cadrage et à l'orientation, qu'il faut confirmer sur de vraies images. Les classes communes avec BIT-Vehicle ou MIO-TCD (voiture, bus ou minibus, pick-up, camion) permettraient de tester le modèle sans le réentraîner, et donc de chiffrer la baisse de précision hors de la caméra d'origine.
2. **Augmenter les données d'entraînement** : symétrie horizontale, petites translations, changements d'échelle, variations de luminosité. La mesure de robustesse du chapitre 6 en fait la piste la plus prometteuse : ajouter les images retournées devrait à elle seule corriger la chute à 30 % sur les véhicules vus dans l'autre sens. Une normalisation de la luminosité de l'image avant la DCT réduirait aussi la perte de 14 points observée sur les images assombries.
3. **Enrichir les caractéristiques.** Plusieurs pistes sont possibles :
   - ajouter quelques coefficients DCT par blocs pour garder une information de position ;
   - combiner la DCT avec des descripteurs de forme (HOG) ou de texture (LBP) ;
   - réintroduire la couleur, par exemple la DCT de chaque canal.

   Chaque ajout devrait être évalué par validation croisée, comme dans ce travail.
4. **Calibrer les scores** (méthode de Platt ou régression isotonique sur la validation) pour afficher une vraie probabilité et améliorer la détection des prédictions incertaines.
5. **Ajouter un détecteur** de véhicules en amont, par exemple un détecteur pré-entraîné comme YOLO. L'application vidéo pourrait alors classer chaque véhicule détecté, sans zone fixe. Le classifieur DCT + SVM resterait inchangé : seule l'étape qui fournit les recadrages changerait.
6. **Comparer avec un réseau convolutif entraîné sur notre découpage**, pour une comparaison directe sur les mêmes images de test, au lieu de s'appuyer sur les chiffres publiés.

## 7.4 Conclusion générale

Une approche classique, fondée sur une transformée connue depuis cinquante ans et sur un classifieur bien établi, reconnaît six types de véhicules sur des images petites et de faible qualité avec une précision supérieure à 90 %. Le modèle est très léger et chaque étape s'explique. Le projet montre aussi qu'un bon résultat ne suffit pas : il faut un protocole qui protège l'ensemble de test, un code partagé entre l'entraînement et l'utilisation, et une présentation honnête des limites. La prochaine étape logique est de confronter le modèle à des images d'autres caméras.

## Références du chapitre

[1] S. Tas, O. Sari, Y. Dalveren, S. Pazar, A. Kara, M. Derawi, « Deep Learning-Based Vehicle Classification for Low Quality Images », *Sensors*, vol. 22, n° 13, art. 4740, 2022. doi:10.3390/s22134740.
