# KitLearn

Application de bureau (Python / PySide6 / scikit-learn) pour explorer un dataset CSV, le préparer,
entraîner des modèles et prédire, sans écrire de code.

## Lancer
    pip install -r requirements.txt
    python main.py

## Créer le .exe (sous Windows)
Double-cliquer sur `build_exe.bat`. Résultat : `dist\KitLearn\KitLearn.exe`
(distribuer **tout le dossier** `dist\KitLearn`).
Test du .exe : `KitLearn.exe --selftest` écrit `selftest.txt` ("TOUT EST OK" si le moteur fonctionne).

## Parcours dans l'application
1. **Données** : ouvrir un CSV (ou le glisser dans la fenêtre). Séparateur, encodage et présence d'en-têtes détectés.
2. **Exploration** : manquants, zéros suspects, asymétrie, statistiques descriptives.
3. **Visualisation** : histogrammes, boîtes, corrélations, classes, variable selon la classe, nuage de points (export PNG).
4. **Prétraitement** : zéros → NaN, imputation (médiane/moyenne/fréquente/suppression), log(1+x),
   standardisation / min-max, création de catégories (ex. IMC) ; aperçu avant/après.
5. **Modèles** : choix de la cible, des variables, de l'algorithme et de ses paramètres ; classification
   ou régression (détectée automatiquement) ; matrice de confusion, ROC, importance des variables,
   arbre, validation croisée, historique des essais pour comparer les modèles.
6. **Prédiction** : saisie manuelle ou fichier CSV, export des prédictions, sauvegarde / chargement du modèle (.joblib).

## Garanties méthodologiques
- Séparation entraînement / test avant tout apprentissage (stratifiée pour la classification).
- Imputation, log et mise à l'échelle appris **uniquement sur l'entraînement** (Pipeline scikit-learn) : pas de fuite.
- Validation croisée calculée sur l'entraînement seulement ; le test sert à l'évaluation finale.
- Mise à l'échelle ignorée pour les arbres/forêts (inutile).
- Ne chargez que des modèles .joblib de confiance (le format peut exécuter du code).

## Limites
Variables explicatives numériques uniquement ; cible numérique ou texte. Pas d'encodage automatique des colonnes texte.
