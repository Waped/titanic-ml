"""Compare plusieurs modèles, optimise le meilleur et le sauvegarde."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORIELLES, NUMERIQUES, preparer

df = pd.read_csv("data/train.csv")
X, y = preparer(df), df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

preprocess = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIQUES),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), CATEGORIELLES),
])

candidats = {
    "Logistic Regression": (LogisticRegression(max_iter=2000), {"model__C": [0.1, 0.3, 1, 3]}),
    "Random Forest": (RandomForestClassifier(random_state=42), {
        "model__n_estimators": [200], "model__max_depth": [4, 6, 8],
        "model__min_samples_leaf": [1, 3, 5]}),
    "Gradient Boosting": (GradientBoostingClassifier(random_state=42), {
        "model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [2, 3]}),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
recherches = {}
for nom, (modele, grille) in candidats.items():
    pipe = Pipeline([("preprocess", preprocess), ("model", modele)])
    recherches[nom] = GridSearchCV(pipe, grille, cv=cv, scoring="accuracy", n_jobs=-1).fit(X_train, y_train)
    print(f"{nom:20s} CV {recherches[nom].best_score_:.4f}  {recherches[nom].best_params_}")

meilleur = max(recherches, key=lambda n: recherches[n].best_score_)
model = recherches[meilleur].best_estimator_
y_pred = model.predict(X_test)
print("\nModèle retenu :", meilleur)
print(f"Accuracy sur les 20 % mis de côté : {accuracy_score(y_test, y_pred):.4f}")
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Réentraînement sur toutes les données étiquetées avant sauvegarde
model.fit(X, y)
joblib.dump(model, "model.joblib")
print("Modèle sauvegardé dans model.joblib")
