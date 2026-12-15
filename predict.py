"""Prédit la survie des passagers de data/test.csv et écrit predictions.csv."""
import joblib
import pandas as pd

from features import preparer

model = joblib.load("model.joblib")
df = pd.read_csv("data/test.csv")
predictions = pd.DataFrame({
    "PassengerId": df["PassengerId"],
    "Survived": model.predict(preparer(df)).astype(int),
})
predictions.to_csv("predictions.csv", index=False)
print(f"{len(predictions)} prédictions écrites dans predictions.csv")
