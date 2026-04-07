import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestClassifier

print(" Training started...")

# SageMaker gives training data here
train_path = os.path.join("/opt/ml/input/data/train", "train.csv")

df = pd.read_csv(train_path)

# Same preprocessing logic
df = df.drop("Loan_ID", axis=1)

df['Gender'] = df['Gender'].fillna(df['Gender'].mode()[0])
df['Married'] = df['Married'].fillna(df['Married'].mode()[0])
df['Dependents'] = df['Dependents'].fillna(df['Dependents'].mode()[0])
df['Self_Employed'] = df['Self_Employed'].fillna(df['Self_Employed'].mode()[0])
df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].mean())
df['Loan_Amount_Term'] = df['Loan_Amount_Term'].fillna(df['Loan_Amount_Term'].mean())
df['Credit_History'] = df['Credit_History'].fillna(df['Credit_History'].mode()[0])

# Encode
df = pd.get_dummies(df)

# Split
X = df.drop("Loan_Status_Y", axis=1)
y = df["Loan_Status_Y"]

model = RandomForestClassifier()
model.fit(X, y)

# Save model to SageMaker output directory
model_path = os.path.join("/opt/ml/model", "model.pkl")
joblib.dump(model, model_path)

print(" Model training completed")