"""Création des variables, partagée par train.py et predict.py."""
import pandas as pd

NUMERIQUES = ["Age", "Fare", "SibSp", "Parch", "TailleFamille"]
CATEGORIELLES = ["Pclass", "Sex", "Embarked", "Titre", "Seul", "CabineConnue"]


def preparer(df):
    X = df.copy()
    X["TailleFamille"] = X["SibSp"] + X["Parch"] + 1
    X["Seul"] = (X["TailleFamille"] == 1).astype(int)
    X["CabineConnue"] = X["Cabin"].notna().astype(int)
    titre = X["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    titre = titre.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    X["Titre"] = titre.where(titre.isin(["Mr", "Mrs", "Miss", "Master"]), "Autre")
    return X[NUMERIQUES + CATEGORIELLES]
