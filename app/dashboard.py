

import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

# Load saved model
model = joblib.load("models/xgboost.pkl")

st.title("💳 Credit Card Fraud Detection System")
st.write("Machine Learning Based Fraud Detection Dashboard")

st.divider()

# Model Performance
st.header("Model Performance")

comparison = pd.read_csv("models/model_comparison.csv")

xgb_results = comparison[
    comparison["Model"] == "XGBoost"
].iloc[0]

col1, col2 = st.columns(2)

col1.metric(
    "XGBoost PR-AUC",
    f"{xgb_results['PR-AUC']:.4f}"
)

col2.metric(
    "XGBoost ROC-AUC",
    f"{xgb_results['ROC-AUC']:.4f}"
)

st.subheader("Model Comparison")
st.dataframe(comparison, use_container_width=True)

st.bar_chart(
    comparison.set_index("Model")[["PR-AUC", "ROC-AUC"]]
)

st.divider()

# Transaction Upload
st.header("Transaction Fraud Detection")

uploaded_file = st.file_uploader(
    "Upload transaction CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Transaction Data")
    st.dataframe(data, use_container_width=True)

    if st.button("Detect Fraud", type="primary"):

        expected_columns = list(model.feature_names_in_)

        missing_columns = [
            col for col in expected_columns
            if col not in data.columns
        ]

        extra_columns = [
            col for col in data.columns
            if col not in expected_columns
        ]

        if missing_columns or extra_columns:
            st.error(
                "CSV columns do not match the model's expected features."
            )

            if missing_columns:
                st.write("Missing columns:", missing_columns)

            if extra_columns:
                st.write("Unexpected columns:", extra_columns)

        else:
            data = data[expected_columns]

            predictions = model.predict(data)
            probabilities = model.predict_proba(data)[:, 1]

            results = data.copy()

            results["Prediction"] = [
                "Fraud" if p == 1 else "Normal"
                for p in predictions
            ]

            results["Fraud Probability (%)"] = (
                probabilities * 100
            ).round(2)

            st.success("Prediction completed successfully!")

            st.subheader("Detection Summary")

            fraud_count = int((predictions == 1).sum())
            normal_count = int((predictions == 0).sum())

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Transactions", len(results))
            col2.metric("Normal Transactions", normal_count)
            col3.metric("Fraud Predictions", fraud_count)

            st.subheader("Prediction Results")
            st.dataframe(results, use_container_width=True)

            st.subheader("Prediction Distribution")

            chart_data = pd.DataFrame({
                "Transaction Type": ["Normal", "Fraud"],
                "Count": [normal_count, fraud_count]
            })

            st.bar_chart(
                chart_data.set_index("Transaction Type")
            )

            st.subheader("Fraud Probability Distribution")

            st.bar_chart(
                results["Fraud Probability (%)"]
            )

            csv = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Prediction Results",
                data=csv,
                file_name="fraud_detection_results.csv",
                mime="text/csv"
            )

