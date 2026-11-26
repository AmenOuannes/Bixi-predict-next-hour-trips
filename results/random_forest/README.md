# Résultats Random Forest BIXI

Ces fichiers résument les résultats produits par `notebooks/random_forest_bixi.ipynb`.

- `tableau_comparatif_modeles.csv` : une ligne par modèle et par cible.
- `comparaison_hyperparametres.csv` : scores et paramètres des cinq essais, avec et sans météo.
- `metriques.json` : mesures complètes au format JSON.
- `comparaison_MAE_hyperparametres.svg` : MAE comparée entre configurations.
- `graphique_comparatif_departs.svg` et `graphique_comparatif_arrivees.svg` : observations et meilleures prédictions journalières.

Les fichiers de données d'entrée, les prédictions détaillées compressées et les modèles `.joblib` ne sont pas inclus ici. Ils sont volumineux et peuvent être régénérés en exécutant le notebook avec le CSV prétraité fourni séparément. Les scores d'août servent au choix des configurations et doivent être interprétés comme une comparaison exploratoire.
