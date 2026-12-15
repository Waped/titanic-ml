# Titanic : prédire la survie des passagers

## Installation

Placer `train.csv` et `test.csv` (compétition Kaggle Titanic) dans `data/`, puis :

```bash
pip install -r requirements.txt
python train.py
python predict.py
```

## Fichiers

- `features.py` : création des variables, partagée par les deux scripts
- `train.py` : comparaison des modèles, optimisation, sauvegarde dans `model.joblib`
- `predict.py` : prédictions sur `test.csv`, écrites dans `predictions.csv`

## Démarche

1. Variables ajoutées : titre extrait du nom, taille de la famille, passager seul, cabine connue.
2. Prétraitement dans un pipeline : imputation, standardisation, encodage one-hot. Il est appris sur l'entraînement uniquement.
3. Trois modèles optimisés par GridSearchCV (5 folds) sur 80 % des données.

| Modèle | Accuracy moyenne en validation croisée |
|---|---|
| Logistic Regression | 0,829 |
| Random Forest | 0,836 |
| Gradient Boosting | 0,834 |

Le Random Forest est retenu. Il obtient 0,793 d'accuracy sur les 20 % mis de côté. L'écart entre les modèles est faible.

## Limites

Le modèle manque davantage de survivants (rappel 0,67) que de victimes (rappel 0,87). Le dataset est petit (891 passagers), donc les scores varient selon le découpage.
