
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score
)
# for 2nd model
from sklearn.ensemble import RandomForestClassifier
# for3rd model
from xgboost import XGBClassifier
# for save trained models
import joblib


# Load cleaned dataset
df = pd.read_csv("dataset/creditcard_cleaned.csv")

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display dataset information
print("Dataset Splitting Completed!")

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())


# Feature Scaling

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)

X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed!")

print("Scaled Training Data:", X_train_scaled.shape)
print("Scaled Testing Data:", X_test_scaled.shape)


# Logistic Regression Model

print("\nTraining Logistic Regression Model...")

model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

# Train the model
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Get fraud probabilities
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# Evaluate the model
print("\nLogistic Regression Results")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("PR-AUC:", average_precision_score(y_test, y_prob))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

# 2nd model 
# Random Forest Model

print("\nTraining Random Forest Model...")

rf_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1
)

# Train the model
rf_model.fit(X_train, y_train)

# Make predictions
rf_pred = rf_model.predict(X_test)

# Get fraud probabilities
rf_prob = rf_model.predict_proba(X_test)[:, 1]

# Evaluate the model
print("\nRandom Forest Results")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))

print("\nClassification Report:")
print(classification_report(y_test, rf_pred))

print("PR-AUC:", average_precision_score(y_test, rf_prob))
print("ROC-AUC:", roc_auc_score(y_test, rf_prob))

# for 3rd model
# XGBoost Model

print("\nTraining XGBoost Model...")

# Calculate class imbalance ratio
scale_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_weight,
    objective="binary:logistic",
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

# Train the model
xgb_model.fit(X_train, y_train)

# Make predictions
xgb_pred = xgb_model.predict(X_test)

# Get fraud probabilities
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]

# Evaluate the model
print("\nXGBoost Results")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, xgb_pred))

print("\nClassification Report:")
print(classification_report(y_test, xgb_pred))

print("PR-AUC:", average_precision_score(y_test, xgb_prob))
print("ROC-AUC:", roc_auc_score(y_test, xgb_prob))

# Model Comparison

comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],
    "PR-AUC": [
        average_precision_score(y_test, y_prob),
        average_precision_score(y_test, rf_prob),
        average_precision_score(y_test, xgb_prob)
    ],
    "ROC-AUC": [
        roc_auc_score(y_test, y_prob),
        roc_auc_score(y_test, rf_prob),
        roc_auc_score(y_test, xgb_prob)
    ]
})

print("\n===== MODEL COMPARISON =====")
print(comparison.to_string(index=False))

# Save comparison results
comparison.to_csv("models/model_comparison.csv", index=False)

print("\nModel comparison saved successfully!")

# Save Trained Models

joblib.dump(model, "models/logistic_regression.pkl")
joblib.dump(rf_model, "models/random_forest.pkl")
joblib.dump(xgb_model, "models/xgboost.pkl")

# Save Scaler
joblib.dump(scaler, "models/scaler.pkl")

print("\nAll models and scaler saved successfully!")