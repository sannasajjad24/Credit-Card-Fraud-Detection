
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("dataset/creditcard_cleaned.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Create the same test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load saved XGBoost model
model = joblib.load("models/xgboost.pkl")

# Select one unseen test transaction
sample = X_test.iloc[[0]]
actual = y_test.iloc[0]

# Make prediction
prediction = model.predict(sample)[0]
probability = model.predict_proba(sample)[0][1]

# Display result
print("===== TRANSACTION PREDICTION =====")

print("Actual Class:", "Fraud" if actual == 1 else "Normal")
print("Predicted Class:", "Fraud" if prediction == 1 else "Normal")
print("Fraud Probability:", round(probability * 100, 2), "%")
