import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

print("Starting evaluation...")

X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv")

model = joblib.load("model.pkl")

preds = model.predict(X_test)

acc = accuracy_score(y_test, preds)

print(f" Accuracy: {acc}")