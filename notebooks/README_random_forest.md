# Random Forest — demande horaire BIXI

Ce notebook entraîne et compare des Random Forest pour prévoir les départs et les arrivées par station et par heure, avec et sans variables météo. Il compare aussi une référence naïve qui reprend la valeur de la même heure une semaine plus tôt.

## Données nécessaires

Le notebook lit le CSV prétraité `bixi-stations-heures-mai-aout-2025.csv`. Le jeu de données n'est pas inclus dans Git. Dans Google Colab, placez le fichier dans votre Google Drive et vérifiez le chemin `CSV_DRIVE` dans la première cellule de code.

## Exécution

1. Ouvrez `notebooks/random_forest_bixi.ipynb` dans Google Colab.
2. Montez Google Drive et adaptez `CSV_DRIVE` au chemin du CSV.
3. Exécutez les cellules dans l'ordre.

Le notebook utilise Python avec `pandas`, `numpy`, `scikit-learn`, `matplotlib` et `joblib`.

Le découpage temporel entraîne sur les observations antérieures au 1er août 2025 et évalue à partir du 1er août. Le CSV doit se terminer en août 2025 pour que le test corresponde uniquement à ce mois.

## Résultats et limite

Les tableaux et graphiques SVG de `results/random_forest/` résument l'exécution. Le CSV d'entrée, les prédictions détaillées compressées et les modèles `.joblib` ne sont pas versionnés, car ils sont volumineux ou constituent les données d'entrée. Le notebook peut les régénérer dans le dossier Drive `resultats_random_forest_bixi`.

Les cinq configurations sont comparées sur le bloc test. Comme août sert aussi à choisir les réglages, les scores du réglage retenu sont exploratoires et ne constituent pas une évaluation finale indépendante.
