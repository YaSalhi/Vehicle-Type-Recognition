# Résumé {.unnumbered}

Ce projet étudie la reconnaissance du type d'un véhicule (moto, voiture, poids lourd articulé, minibus, pick-up, camion) à partir d'une image, par une approche classique : des caractéristiques fréquentielles fixes et un classifieur à marge maximale. Nous utilisons le dataset public de Tas et al. (2022), qui comprend 4 800 petites images de faible qualité issues d'une caméra de surveillance. Après retrait de 5 doublons, il est découpé en ensembles d'entraînement, de validation et de test (70 / 15 / 15 %, stratifié).

Chaque image est convertie en niveaux de gris de 64 × 64 pixels. Nous en calculons la transformée en cosinus discrète (DCT) globale et gardons les 64 premiers coefficients dans l'ordre zigzag. L'analyse montre que l'information qui distingue les classes se concentre dans les basses fréquences. Les coefficients sont standardisés, puis classés par une machine à vecteurs de support (SVM) à noyau gaussien. Ses hyperparamètres sont choisis par validation croisée sur l'entraînement avec la règle « un écart-type ».

Évalué une seule fois sur 720 images de test, le modèle atteint 93,1 % de précision (intervalle de confiance à 95 % : 91,0 – 94,7 %). C'est un niveau comparable au réseau convolutif léger des auteurs du dataset (92,9 %), mais inférieur à leur réseau VGG16 affiné (99,2 %). Le modèle occupe 1,3 Mo et classe une image en 0,5 ms environ. Les erreurs portent surtout sur les paires camion / minibus et pick-up / voiture.

Le système est livré avec une application web qui classe une image, une photo de webcam ou une vidéo sur une zone fixe, et qui signale les prédictions hésitantes. Il est couvert par 214 tests automatiques. Sa principale limite est que toutes les images viennent d'une seule caméra. Sur des images de test perturbées, le modèle résiste au flou, à la compression et au bruit, mais il est très sensible au cadrage et à l'orientation : un véhicule vu dans l'autre sens n'est reconnu qu'à 30 %.

**Mots-clés :** reconnaissance de véhicules, transformée en cosinus discrète, machine à vecteurs de support, classification d'images, vision par ordinateur.

# Abstract {.unnumbered}

This project studies vehicle type recognition from a single image (motorcycle, car, articulated truck, minibus, pickup, truck) with a classical approach: fixed frequency-domain features and a maximum-margin classifier. We use the public dataset of Tas et al. (2022), which contains 4,800 small, low-quality images from a surveillance camera. After removing 5 duplicates, it is split into training, validation and test sets (70/15/15 %, stratified).

Each image is converted to a 64 × 64 grayscale image. We compute its global discrete cosine transform (DCT) and keep the first 64 coefficients in zigzag order. Our analysis shows that the information separating the classes is concentrated in the low frequencies. The coefficients are standardized and classified by a support vector machine (SVM) with a Gaussian kernel. Its hyperparameters are chosen by cross-validation on the training set with the one-standard-error rule.

Evaluated once on 720 test images, the model reaches 93.1 % accuracy (95 % confidence interval: 91.0–94.7 %). This is comparable to the lightweight convolutional network of the dataset authors (92.9 %), but below their fine-tuned VGG16 (99.2 %). The model takes 1.3 MB and classifies an image in about 0.5 ms. Most errors involve the truck/minibus and pickup/car pairs.

The system comes with a web application that classifies an image, a webcam photo or a video within a fixed region, and flags uncertain predictions. It is covered by 214 automated tests. Its main limitation is that all images come from a single camera. On perturbed test images, the model is robust to blur, compression and noise, but very sensitive to framing and orientation: a vehicle facing the other way is recognized only 30 % of the time.

**Keywords:** vehicle recognition, discrete cosine transform, support vector machine, image classification, computer vision.
