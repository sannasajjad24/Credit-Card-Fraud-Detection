
import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score
)

from xgboost import XGBClassifier


# 1. Load Dataset

df = pd.read_csv("dataset/creditcard_cleaned.csv")

X = df.drop("Class", axis=1)
y = df["Class"]

print("Dataset Loaded:", df.shape)


# 2. Train, Validation and Test Split

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.20,
    random_state=42,
    stratify=y_temp
)

print("\nDataset Split Completed")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# 3. Feature Scaling
# Fit scaler ONLY on training data

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Completed")


# 4. Define Models

scale_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

models = {
    "Logistic Regression": LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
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
}


# 5. Train Models and Evaluate on Validation Set

trained_models = {}
validation_results = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        val_prob = model.predict_proba(X_val_scaled)[:, 1]

    else:
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]

    trained_models[name] = model

    validation_results[name] = {
        "PR-AUC": average_precision_score(y_val, val_prob),
        "ROC-AUC": roc_auc_score(y_val, val_prob)
    }

    print("Validation PR-AUC:",
          validation_results[name]["PR-AUC"])

    print("Validation ROC-AUC:",
          validation_results[name]["ROC-AUC"])


# 6. Select Best Model Using Validation PR-AUC

best_model_name = max(
    validation_results,
    key=lambda name: validation_results[name]["PR-AUC"]
)

print("\nBest Model Based on Validation PR-AUC:",
      best_model_name)


# 7. Final Evaluation on Unseen Test Set

comparison_rows = []

for name, model in trained_models.items():

    if name == "Logistic Regression":
        test_prob = model.predict_proba(X_test_scaled)[:, 1]
    else:
        test_prob = model.predict_proba(X_test)[:, 1]

    # Default classification threshold: 0.5
    test_pred = (test_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_pred, labels=[0, 1]
    ).ravel()

    precision = precision_score(
        y_test, test_pred, zero_division=0
    )

    recall = recall_score(
        y_test, test_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, test_pred, zero_division=0
    )

    pr_auc = average_precision_score(y_test, test_prob)
    roc_auc = roc_auc_score(y_test, test_prob)

    print(f"\n===== {name} TEST RESULTS =====")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, test_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test, test_pred, zero_division=0
    ))

    comparison_rows.append({
        "Model": name,
        "Validation PR-AUC": validation_results[name]["PR-AUC"],
        "Validation ROC-AUC": validation_results[name]["ROC-AUC"],
        "PR-AUC": pr_auc,
        "ROC-AUC": roc_auc,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })


# 8. Save Model Comparison

comparison = pd.DataFrame(comparison_rows)

os.makedirs("models", exist_ok=True)

comparison.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\n===== FINAL MODEL COMPARISON =====")
print(comparison.to_string(index=False))

print("\nComparison Results Saved!")


# 9. Save Trained Models

joblib.dump(
    trained_models["Logistic Regression"],
    "models/logistic_regression.pkl"
)

joblib.dump(
    trained_models["Random Forest"],
    "models/random_forest.pkl"
)

joblib.dump(
    trained_models["XGBoost"],
    "models/xgboost.pkl"
)

joblib.dump(scaler, "models/scaler.pkl")

print("\nAll Models and Scaler Saved Successfully!")
