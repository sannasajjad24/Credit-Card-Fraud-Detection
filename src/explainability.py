
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Load trained XGBoost model
model = joblib.load("models/xgboost.pkl")

# Load test transactions
data = pd.read_csv("dataset/test_transactions.csv")

# Match model feature order
expected_columns = list(model.feature_names_in_)
data = data[expected_columns]

# Create SHAP explainer
explainer = shap.TreeExplainer(model)

# Calculate SHAP values
shap_values = explainer(data)

# Predictions
predictions = model.predict(data)
probabilities = model.predict_proba(data)[:, 1]

print("SHAP Analysis Completed!")

for i in range(len(data)):
    result = "Fraud" if predictions[i] == 1 else "Normal"
    print(f"Transaction {i+1}: {result}")
    print(f"Fraud Probability: {probabilities[i] * 100:.2f}%")

# Explain first transaction
shap.plots.waterfall(
    shap_values[0],
    max_display=10,
    show=False
)

plt.tight_layout()
plt.savefig(
    "shap_explanation.png",
    dpi=200,
    bbox_inches="tight"
)
plt.close()

print("SHAP explanation graph saved successfully!")
