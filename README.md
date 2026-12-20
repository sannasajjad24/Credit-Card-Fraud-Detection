
# Credit Card Fraud Detection System

## 1. Project Introduction
This project aims to detect fraudulent credit card transactions using Machine Learning and Deep Learning techniques.

## 2. Development Environment
- Operating System: Windows
- Programming Language: Python 3.14.3
- Code Editor: Visual Studio Code 1.147.0 (64-bit)
- Git Version: 2.53.0

## 3. Virtual Environment
A Python virtual environment named `.venv` was created to manage project dependencies separately.

## 4. Installed Libraries
The following libraries were installed:
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- XGBoost

## 5. Dataset Information
Dataset: European Credit Card Fraud Detection

Dataset file: `creditcard.csv`

Dataset shape: 284,807 rows and 31 columns.

- Normal transactions (Class 0): 284,315
- Fraudulent transactions (Class 1): 492

## 6. Dataset Quality Check
- Missing values: 0
- Duplicate rows: 10,81
- Float64 columns: 30
- Int64 columns: 1

Duplicate records will be investigated during data preprocessing.

## 7. Project Folder Structure
- dataset/
- notebooks/
- models/
- src/
- app/
- requirements.txt
- README.md
- .gitignore

## 8. Current Progress
- Development environment configured.
- Python virtual environment created.
- Required libraries installed.
- Git repository initialized.
- Project folders and files created.
- Dataset downloaded and loaded successfully.
- Initial dataset inspection completed.


## 7. Exploratory Data Analysis (EDA)

Three visualizations were created:
- Normal vs Fraud Transaction Distribution
- Transaction Amount Analysis
- Feature Correlation with Fraud Class

## 8. Machine Learning Models

Three models were trained:
- Logistic Regression
- Random Forest
- XGBoost

## 9. Model Comparison

| Model | PR-AUC | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.671924 | 0.965655 |
| Random Forest | 0.805866 | 0.944371 |
| XGBoost | 0.818819 | 0.978521 |

XGBoost achieved the best overall results.

## 10. Web Application Features

- CSV transaction upload
- Fraud prediction
- Fraud probability display
- Model performance comparison
- Interactive charts
- Downloadable prediction results

## 11. How to Run

1. Activate the virtual environment.
2. Install dependencies using:

   pip install -r requirements.txt

3. Run the dashboard:

   streamlit run app/dashboard.py

4. Open the local URL in your browser.
