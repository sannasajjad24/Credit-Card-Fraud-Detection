
import hashlib
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="FraudGuard | Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "xgboost.pkl"
COMPARISON_PATH = BASE_DIR / "models" / "model_comparison.csv"
EDA_GRAPHS = {
    "Transaction Distribution": "transaction_distribution.png",
    "Transaction Amount Analysis": "transaction_amount_analysis.png",
    "Feature Correlation with Fraud Class": "feature_correlation.png"
}


def find_graph(filename):
    matches = list(BASE_DIR.rglob(filename))
    return matches[0] if matches else None


# ============================================================
# PROFESSIONAL DARK THEME
# ============================================================

st.markdown("""
<style>

:root {
    --background: #0b1220;
    --surface: #121e32;
    --surface-light: #192943;
    --border: #263b59;
    --text: #edf4ff;
    --muted: #9db0ca;
    --blue: #4f8cff;
    --purple: #9272ff;
    --green: #35c99a;
    --red: #ff657a;
}

.stApp {
    background:
        radial-gradient(
            circle at 85% 0%,
            rgba(79,140,255,.12),
            transparent 28%
        ),
        var(--background);
    color: var(--text);
}

[data-testid="stHeader"] {
    background: rgba(11,18,32,.85);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #111e33 0%,
        #0d1728 100%
    );
    border-right: 1px solid var(--border);
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label {
    color: #dce8fa;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

.brand-box {
    padding: 12px 8px 18px;
    text-align: center;
}

.brand-icon {
    font-size: 48px;
    line-height: 1.3;
}

.brand-name {
    color: #f2f6ff;
    font-size: 27px;
    font-weight: 800;
    letter-spacing: .5px;
}

.brand-tagline {
    color: #9db0ca;
    font-size: 10px;
    letter-spacing: 1.2px;
    text-transform: uppercase;
}

.page-eyebrow {
    color: #7faeff;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1.8px;
    text-transform: uppercase;
    margin-bottom: 5px;
}

.hero-title {
    color: #f1f6ff;
    font-size: clamp(27px, 3vw, 38px);
    font-weight: 800;
    line-height: 1.15;
    margin: 0;
}

.hero-subtitle {
    color: var(--muted);
    font-size: 15px;
    margin-top: 8px;
}

.section-title {
    color: #eaf2ff;
    font-size: 20px;
    font-weight: 700;
    margin: 8px 0 12px;
}

.metric-card {
    background: linear-gradient(
        145deg,
        #172943,
        #132239
    );
    border: 1px solid #2a4264;
    border-radius: 15px;
    padding: 17px 18px;
    min-height: 112px;
    box-shadow: 0 8px 24px rgba(0,0,0,.14);
}

.metric-label {
    color: #a9bdd8;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: .8px;
    text-transform: uppercase;
}

.metric-value {
    color: #f4f7ff;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
    overflow-wrap: anywhere;
}

.metric-note {
    color: #8da6c7;
    font-size: 11px;
    margin-top: 5px;
}

.info-panel {
    background: #121f33;
    border: 1px solid #263b59;
    border-radius: 14px;
    padding: 17px 19px;
}

.status-pill {
    display: inline-block;
    background: rgba(53,201,154,.12);
    border: 1px solid rgba(53,201,154,.35);
    color: #66e0b7;
    border-radius: 30px;
    padding: 5px 11px;
    font-size: 11px;
    font-weight: 700;
}

div[data-testid="stFileUploader"] {
    background: #121f33;
    border: 1px dashed #42618b;
    border-radius: 14px;
    padding: 12px;
}

div.stButton > button,
div.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid #527fca;
    background: linear-gradient(
        100deg,
        #3478e5,
        #7659dc
    );
    color: white;
    font-weight: 700;
    min-height: 42px;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    border-color: #91b7ff;
    color: white;
    filter: brightness(1.08);
}

div[data-testid="stDataFrame"] {
    border: 1px solid #263b59;
    border-radius: 10px;
    overflow: hidden;
}

.small-muted {
    color: #91a7c4;
    font-size: 12px;
}

hr {
    border-color: #263b59;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)


@st.cache_data
def load_comparison():
    return pd.read_csv(COMPARISON_PATH)


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def page_header(eyebrow, title, subtitle):
    st.markdown(
        f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <div class="hero-title">{title}</div>
        <div class="hero-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True
    )


def format_metric(value, percentage=False):
    if pd.isna(value):
        return "N/A"

    if percentage:
        return f"{float(value):.2%}"

    return f"{float(value):.4f}"


# ============================================================
# LOAD PROJECT RESOURCES
# ============================================================

try:
    model = load_model()
    comparison = load_comparison()
    explainer = load_explainer(model)

except Exception as error:
    st.error(
        "Project resources could not be loaded. "
        "Please check the models folder and required files."
    )
    st.exception(error)
    st.stop()


if "Model" not in comparison.columns:
    st.error("model_comparison.csv must contain a Model column.")
    st.stop()


xgb_rows = comparison[
    comparison["Model"].astype(str).str.lower() == "xgboost"
]

if xgb_rows.empty:
    st.error("XGBoost results were not found in model_comparison.csv.")
    st.stop()

xgb_results = xgb_rows.iloc[0]


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand-box">
            <div class="brand-icon">🛡️</div>
            <div class="brand-name">FraudGuard</div>
            <div class="brand-tagline">
                AI-powered fraud detection
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard Overview",
            "Model Comparison",
            "Fraud Detection",
            "About Project"
        ]
    )

    st.divider()

    st.markdown(
        '<div class="small-muted">PROJECT STATUS</div>'
        '<span class="status-pill">● ML MODEL READY</span>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.caption(
        "Built with Python · Streamlit · XGBoost · SHAP"
    )


# ============================================================
# DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    page_header(
        "FRAUDGUARD / OVERVIEW",
        "Credit Card Fraud Detection",
        "Monitor model performance and review evaluation results."
    )

    st.write("")

    st.markdown(
        '<div class="section-title">Selected Model · XGBoost</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "PR-AUC",
            format_metric(xgb_results.get("PR-AUC", np.nan))
        )

    with col2:
        metric_card(
            "ROC-AUC",
            format_metric(xgb_results.get("ROC-AUC", np.nan))
        )

    with col3:
        metric_card(
            "Precision",
            format_metric(
                xgb_results.get("Precision", np.nan),
                True
            )
        )

    with col4:
        metric_card(
            "Recall",
            format_metric(
                xgb_results.get("Recall", np.nan),
                True
            )
        )

    st.write("")

    left, right = st.columns([1.05, 1])

    with left:

        st.markdown(
            '<div class="section-title">Confusion Matrix</div>',
            unsafe_allow_html=True
        )

        matrix_columns = ["TN", "FP", "FN", "TP"]

        if all(column in xgb_results.index for column in matrix_columns):

            matrix = pd.DataFrame(
                [
                    [
                        int(xgb_results["TN"]),
                        int(xgb_results["FP"])
                    ],
                    [
                        int(xgb_results["FN"]),
                        int(xgb_results["TP"])
                    ]
                ],
                index=["Actual Normal", "Actual Fraud"],
                columns=["Predicted Normal", "Predicted Fraud"]
            )

            st.dataframe(
                matrix,
                use_container_width=True
            )

            st.caption(
                "TN: Correct normal · FP: False alarm · "
                "FN: Missed fraud · TP: Correct fraud"
            )

        else:
            st.info("Confusion matrix values are unavailable.")

    with right:

        with st.container(border=True):
            st.markdown("**PR-AUC**")
            st.caption(
                "Summarizes precision and recall across thresholds."
            )

            st.markdown("**ROC-AUC**")
            st.caption(
                "Measures how well the model separates two classes."
            )
            
            st.markdown("**Precision**")
            st.caption(
                "Of predicted fraud transactions, how many were fraud."
            )

            st.markdown("**Recall**")
            st.caption(
                "Of actual fraud transactions, how many were detected."
            )

        st.markdown(
            """
            <div class="info-panel">
                <b style="color:#8fb8ff">PR-AUC</b>
                <p class="small-muted">
                Summarizes precision and recall across thresholds.
                </p>

                <b style="color:#8fb8ff">ROC-AUC</b>
                <p class="small-muted">
                Measures how well the model separates two classes.
                </p>

                <b style="color:#8fb8ff">Precision</b>
                <p class="small-muted">
                Of predicted fraud transactions, how many were fraud.
                </p>

                <b style="color:#8fb8ff">Recall</b>
                <p class="small-muted">
                Of actual fraud transactions, how many were detected.
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")
    st.divider()

    st.markdown(
        '<div class="section-title">Exploratory Data Analysis</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Visual analysis of the credit card transaction dataset."
    )

    for graph_title, filename in EDA_GRAPHS.items():

        graph_path = find_graph(filename)

        if graph_path is not None:

            st.markdown(
                f'<div class="section-title">{graph_title}</div>',
                unsafe_allow_html=True
            )

            st.image(
                str(graph_path),
                use_container_width=True
            )

        else:
            st.warning(
                f"Graph not found: {filename}"
            )

    st.markdown(
        '<div class="section-title">Project Snapshot</div>',
        unsafe_allow_html=True
    )

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "ML Algorithms",
            "03",
            "Logistic Regression · Random Forest · XGBoost"
        )

    with b:
        metric_card(
            "Explainability",
            "SHAP",
            "Feature contribution explanations"
        )

    with c:
        metric_card(
            "Interface",
            "Streamlit",
            "Interactive web dashboard"
        )


# ============================================================
# MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    page_header(
        "FRAUDGUARD / MODEL ANALYTICS",
        "Model Performance Comparison",
        "Compare the three trained machine learning classifiers."
    )

    st.write("")

    st.markdown(
        '<div class="section-title">Evaluation Results</div>',
        unsafe_allow_html=True
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.write("")

    st.markdown(
        '<div class="section-title">Metric Visualization</div>',
        unsafe_allow_html=True
    )

    preferred_metrics = [
        "PR-AUC",
        "ROC-AUC",
        "Precision",
        "Recall",
        "F1-Score"
    ]

    available_metrics = [
        metric for metric in preferred_metrics
        if metric in comparison.columns
    ]

    if available_metrics:

        metric_choice = st.selectbox(
            "Select evaluation metric",
            available_metrics
        )

        chart_frame = comparison[
            ["Model", metric_choice]
        ].copy()

        chart_frame[metric_choice] = pd.to_numeric(
            chart_frame[metric_choice],
            errors="coerce"
        )

        chart_frame = chart_frame.dropna().set_index("Model")

        if not chart_frame.empty:
            st.bar_chart(
                chart_frame,
                use_container_width=True
            )
        else:
            st.info("No numeric values available for this metric.")

    else:
        st.warning("No recognized evaluation metrics were found.")

    st.caption(
        "Values are read from models/model_comparison.csv."
    )


# ============================================================
# FRAUD DETECTION
# ============================================================

elif page == "Fraud Detection":

    page_header(
        "FRAUDGUARD / LIVE ANALYSIS",
        "Transaction Fraud Detection",
        "Upload a CSV containing transaction features and run XGBoost."
    )

    st.write("")

    st.markdown(
        """
        <div class="info-panel">
            <b style="color:#dceaff">Before uploading</b>
            <p class="small-muted">
            Your CSV must contain the same feature columns used
            during model training. The optional Class column is
            removed automatically. Feature values must be numeric
            and must not contain missing or infinite values.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose transaction CSV file",
        type=["csv"],
        help="Upload transaction features required by the trained model."
    )

    current_file_key = None

    if uploaded_file is not None:

        file_bytes = uploaded_file.getvalue()
        current_file_key = hashlib.md5(file_bytes).hexdigest()

        # Clear old results when a different CSV is uploaded.
        if st.session_state.get("active_upload_key") != current_file_key:

            st.session_state["active_upload_key"] = current_file_key

            for key in [
                "fraud_results",
                "shap_values",
                "shap_count",
                "results_upload_key"
            ]:
                st.session_state.pop(key, None)

        try:

            data = pd.read_csv(uploaded_file)

            if "Class" in data.columns:
                data = data.drop(columns=["Class"])

            expected_columns = list(model.feature_names_in_)

            st.markdown(
                '<div class="section-title">Uploaded Data Preview</div>',
                unsafe_allow_html=True
            )

            st.caption(
                f"{len(data):,} transaction rows · "
                f"{len(data.columns)} columns"
            )

            st.dataframe(
                data.head(8),
                use_container_width=True
            )

            missing_columns = [
                col for col in expected_columns
                if col not in data.columns
            ]

            extra_columns = [
                col for col in data.columns
                if col not in expected_columns
            ]

            if missing_columns:

                st.error(
                    f"Missing required columns: {missing_columns}"
                )

            elif extra_columns:

                st.error(
                    f"Unexpected columns found: {extra_columns}"
                )

            elif data.empty:

                st.error("Uploaded CSV contains no transactions.")

            else:

                data = data[expected_columns].copy()

                # Convert feature values to numeric.
                for column in expected_columns:
                    data[column] = pd.to_numeric(
                        data[column],
                        errors="coerce"
                    )

                if data.isnull().values.any():

                    st.error(
                        "Some values are missing or non-numeric. "
                        "Please correct the CSV and upload again."
                    )

                elif not np.isfinite(data.to_numpy(dtype=float)).all():

                    st.error(
                        "CSV contains infinite or invalid numeric values."
                    )

                else:

                    if st.button(
                        "🔍  Detect Fraud",
                        type="primary",
                        use_container_width=True
                    ):

                        with st.spinner(
                            "Analyzing transactions and preparing explanations..."
                        ):

                            predictions = model.predict(data)

                            probabilities = model.predict_proba(data)[:, 1]

                            results = data.copy()

                            results["Prediction"] = [
                                "Fraud" if prediction == 1 else "Normal"
                                for prediction in predictions
                            ]

                            results["Fraud Probability (%)"] = (
                                probabilities * 100
                            ).round(2)

                            explanation_data = data.head(
                                min(100, len(data))
                            )

                            shap_values = explainer(explanation_data)

                            st.session_state["fraud_results"] = results

                            st.session_state["shap_values"] = shap_values

                            st.session_state["shap_count"] = len(
                                explanation_data
                            )

                            st.session_state["results_upload_key"] = (
                                current_file_key
                            )

                        st.success("Transaction analysis completed!")

        except Exception as error:

            st.error(
                f"Unable to process the uploaded CSV: {error}"
            )

    # Display results only for the current uploaded file.

    if (
        uploaded_file is not None
        and st.session_state.get("results_upload_key") == current_file_key
        and "fraud_results" in st.session_state
    ):

        results = st.session_state["fraud_results"]

        fraud_count = int(
            (results["Prediction"] == "Fraud").sum()
        )

        normal_count = int(
            (results["Prediction"] == "Normal").sum()
        )

        total_count = len(results)

        st.write("")

        st.markdown(
            '<div class="section-title">Detection Summary</div>',
            unsafe_allow_html=True
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            metric_card(
                "Total Transactions",
                f"{total_count:,}",
                "Transactions analyzed"
            )

        with c2:
            metric_card(
                "Normal Predictions",
                f"{normal_count:,}",
                "Predicted as normal"
            )

        with c3:
            metric_card(
                "Fraud Predictions",
                f"{fraud_count:,}",
                "Flagged for review"
            )

        st.write("")

        st.markdown(
            '<div class="section-title">Prediction Results</div>',
            unsafe_allow_html=True
        )

        st.dataframe(
            results,
            use_container_width=True,
            hide_index=True
        )

        csv_data = results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇  Download Prediction Results",
            data=csv_data,
            file_name="fraud_detection_results.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.write("")

        left, right = st.columns(2)

        with left:

            st.markdown(
                '<div class="section-title">Prediction Distribution</div>',
                unsafe_allow_html=True
            )

            distribution = pd.DataFrame(
                {
                    "Transactions": [
                        normal_count,
                        fraud_count
                    ]
                },
                index=["Normal", "Fraud"]
            )

            st.bar_chart(
                distribution,
                use_container_width=True
            )

        with right:

            st.markdown(
                '<div class="section-title">Fraud Probability Distribution</div>',
                unsafe_allow_html=True
            )

            probability_chart = results[
                ["Fraud Probability (%)"]
            ].reset_index(drop=True)

            probability_chart.index = (
                probability_chart.index + 1
            )

            probability_chart.index.name = "Transaction"

            st.line_chart(
                probability_chart,
                use_container_width=True
            )

        # ----------------------------------------------------
        # SHAP EXPLAINABILITY
        # ----------------------------------------------------

        st.write("")
        st.divider()

        st.markdown(
            '<div class="section-title">🧠 SHAP Explainable AI</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<p class="small-muted">'
            'Explore which features contributed to an individual '
            'transaction prediction.'
            '</p>',
            unsafe_allow_html=True
        )

        shap_count = st.session_state.get("shap_count", 0)

        if shap_count > 0 and "shap_values" in st.session_state:

            selected_transaction = st.selectbox(
                "Choose a transaction to explain",
                range(shap_count),
                format_func=lambda index: (
                    f"Transaction {index + 1}"
                )
            )

            selected_result = results.iloc[selected_transaction]

            info1, info2 = st.columns(2)

            with info1:

                metric_card(
                    "Model Prediction",
                    selected_result["Prediction"],
                    "XGBoost output"
                )

            with info2:

                metric_card(
                    "Fraud Probability",
                    f"{selected_result['Fraud Probability (%)']:.2f}%",
                    "Estimated model probability"
                )

            st.markdown(
                '<div class="section-title">SHAP Waterfall Explanation</div>',
                unsafe_allow_html=True
            )

            try:

                shap.plots.waterfall(
                    st.session_state["shap_values"][
                        selected_transaction
                    ],
                    max_display=10,
                    show=False
                )

                shap_figure = plt.gcf()

                st.pyplot(
                    shap_figure,
                    clear_figure=True,
                    use_container_width=True
                )

                plt.close(shap_figure)

            except Exception as error:

                st.error(
                    f"Unable to display SHAP explanation: {error}"
                )

            st.caption(
                "SHAP values show each feature's contribution "
                "to the model output. They are not transaction probabilities."
            )

        else:

            st.info("No SHAP explanation is available for this upload.")


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "About Project":

    page_header(
        "FRAUDGUARD / PROJECT INFORMATION",
        "About FraudGuard",
        "An academic machine learning project for credit card fraud detection."
    )

    
    st.write("")

    st.markdown("### Project Overview")

    st.write(
        "FraudGuard is an academic credit card fraud detection "
        "prototype. It uses supervised machine learning "
        "classification algorithms to analyze transaction "
        "features and identify transactions that may require "
        "further review."
    )

    st.write("")

    st.markdown(
        '<div class="section-title">Implemented Machine Learning Algorithms</div>',
        unsafe_allow_html=True
    )

    model_col1, model_col2, model_col3 = st.columns(3)

    with model_col1:
        metric_card(
            "Model 01",
            "Logistic Regression",
            "Classification algorithm"
        )

    with model_col2:
        metric_card(
            "Model 02",
            "Random Forest",
            "Ensemble learning algorithm"
        )

    with model_col3:
        metric_card(
            "Model 03",
            "XGBoost",
            "Gradient boosting algorithm"
        )

    st.write("")

    st.markdown(
        '<div class="section-title">System Features</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
        - Model performance comparison using evaluation metrics.
        - CSV upload for transaction analysis.
        - Fraud and normal prediction summaries.
        - Downloadable prediction results.
        - SHAP-based feature contribution explanations.
        """
    )

    st.write("")

    st.markdown(
        '<div class="section-title">Technology Stack</div>',
        unsafe_allow_html=True
    )

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.markdown("**Programming & Data**")
        st.write("Python · Pandas")

    with tech2:
        st.markdown("**Machine Learning**")
        st.write("Scikit-learn · XGBoost · SHAP")

    with tech3:
        st.markdown("**Application**")
        st.write("Streamlit · Joblib · Matplotlib")

    st.warning(
        "Academic prototype only. This project is not a production "
        "banking security system. Its predictions should not be "
        "treated as final financial decisions."
    )
