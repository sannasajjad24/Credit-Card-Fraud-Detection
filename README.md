# Credit Card Fraud Detection System

## 1. Project Introduction
This project detects potentially fraudulent credit card transactions using Machine Learning. It compares three classification models and provides a Streamlit dashboard for transaction prediction and model evaluation.

## 2. Development Environment
- Operating System: Windows
- Programming Language: Python 3.14.3
- Code Editor: Visual Studio Code
- Version Control: Git and GitHub

## 3. Libraries Used
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- XGBoost

## 4. Dataset Information
Dataset: European Credit Card Fraud Detection

Original dataset:
- Total records: 284,807
- Features: 30
- Target column: Class
- Normal transactions: 284,315
- Fraudulent transactions: 492

After preprocessing and duplicate removal:
- Cleaned records: 283,726
- Normal transactions: 283,253
- Fraudulent transactions: 473
- Missing values: 0
- Duplicate records removed: 1,081

## 5. Data Preprocessing and Methodology
- Loaded and inspected the original dataset.
- Removed duplicate records.
- Separated features and target variable.
- Split the cleaned dataset into training, validation and testing sets.
- Used stratified splitting to preserve class distribution.
- Applied StandardScaler to Logistic Regression features. The scaler was fitted on training data only.
- Handled class imbalance using class weights and XGBoost's scale_pos_weight.
- Used validation PR-AUC to select the best-performing model.
- Evaluated final model performance on the separate test set.

## 6. Dataset Splitting
- Training samples: 181,584
- Validation samples: 45,396
- Testing samples: 56,746

## 7. Exploratory Data Analysis (EDA)
Three visualizations were generated:
- Normal vs Fraud Transaction Distribution
- Transaction Amount Analysis
- Feature Correlation with Fraud Class

## 8. Machine Learning Models
Three classification models were implemented:
- Logistic Regression
- Random Forest
- XGBoost

## 9. Final Test Results

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6871 | 0.9617 | 0.0519 | 0.8737 | 0.0980 |
| Random Forest | 0.8104 | 0.9289 | 0.9710 | 0.7053 | 0.8171 |
| XGBoost | 0.8161 | 0.9690 | 0.8837 | 0.8000 | 0.8398 |

XGBoost achieved the highest test PR-AUC and F1-score among the three models.

## 10. XGBoost Confusion Matrix

| | Predicted Normal | Predicted Fraud |
|---|---:|---:|
| Actual Normal | 56,641 | 10 |
| Actual Fraud | 19 | 76 |

## 11. Web Application Features
- CSV transaction upload
- Fraud prediction
- Fraud probability display
- Model performance metrics
- Model comparison table and chart
- XGBoost confusion matrix
- Prediction distribution visualization
- Downloadable prediction results
- SHAP-based Explainable AI visualization
- Transaction-level feature contribution analysis

## 12. How to Run

1. Activate the virtual environment:
   `.\.venv\Scripts\Activate.ps1`

2. Install dependencies:
   `pip install -r requirements.txt`

3. Run the dashboard:
   `streamlit run app/dashboard.py`

4. Open the local URL displayed in the terminal.

## 13. Project Limitations
- The system uses three Machine Learning classification models: Logistic Regression, Random Forest, and XGBoost.
- Predictions are based on the dataset's available features.
- The system is an academic prototype and should not be treated as a production banking fraud detection service.

## 14. Future Improvements
- Add transaction prediction history using SQLite.
- Improve dashboard design and usability.
- Perform additional testing and validation.
- Explore additional Machine Learning techniques.
- Improve Explainable AI visualization and reporting.
