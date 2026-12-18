# CreditWise — Intelligent Loan Approval System

An end-to-end Machine Learning classification project built for **SecureTrust Bank** to automate and standardize loan approval decisions (`Approved` / `Rejected`) before final human verification.

---

## Problem Statement

A mid-sized financial institution, **SecureTrust Bank**, offers personal and home loans to customers across urban and rural regions of India. Every day, hundreds of customers apply for loans through online and branch applications.

Until now, SecureTrust Bank has relied on a **manual verification process**, where loan officers evaluate applications by checking income proofs, employment details, credit history, and other documents. This process is time-consuming, biased, and inconsistent.

As a result, the bank faces two major challenges:
1. **Good customers sometimes get rejected**, leading to loss of business.
2. **High-risk customers sometimes get approved**, leading to financial losses.

To solve this problem, this project implements an **intelligent loan approval system** powered by Machine Learning that analyzes historical applicant data, learns hidden patterns from previous customer records, and predicts whether a loan should be **Approved** or **Rejected** prior to final human review.

---

## Dataset Overview

The notebook [`credit_wise.ipynb`](credit_wise.ipynb) uses `loan_approval_data.csv` (**1,000 records, 20 columns**):

- **Numerical features (12):** `Applicant_ID` (dropped before modeling), `Applicant_Income`, `Coapplicant_Income`, `Age`, `Dependents`, `Credit_Score`, `Existing_Loans`, `DTI_Ratio`, `Savings`, `Collateral_Value`, `Loan_Amount`, `Loan_Term`
- **Categorical features (8):** `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Education_Level`, `Gender`, `Employer_Category`, and target `Loan_Approved`

---

## Machine Learning Pipeline

1. **Missing Value Imputation**
   - Numerical columns imputed with `SimpleImputer(strategy="mean")`
   - Categorical columns imputed with `SimpleImputer(strategy="most_frequent")`
2. **Exploratory Data Analysis (EDA)**
   - Class balance check on `Loan_Approved`
   - Distribution plots for `Education_Level`, `Applicant_Income`, `Coapplicant_Income`, and `Credit_Score`
   - Outlier inspection via box plots (`Applicant_Income`, `Credit_Score`, `DTI_Ratio`, `Savings`)
   - Correlation heatmap across numerical features
3. **Feature Encoding & Scaling**
   - `LabelEncoder` for `Education_Level` and target `Loan_Approved`
   - `OneHotEncoder(drop="first")` for `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, and `Employer_Category`
   - 80/20 `train_test_split` (`random_state=42`) and `StandardScaler`
4. **Feature Engineering**
   - Added polynomial features `DTI_Ratio_sq` (`DTI_Ratio ** 2`) and `Credit_Score_sq` (`Credit_Score ** 2`) and dropped the raw linear `DTI_Ratio` and `Credit_Score` columns.

---

## Model Evaluation Results

### Baseline Features

| Model | Precision | Recall | F1 Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7833 | **0.7705** | **0.7769** | **0.8650** |
| **KNN (`n_neighbors=5`)** | 0.6275 | 0.5246 | 0.5714 | 0.7600 |
| **Gaussian Naive Bayes** | **0.8036** | 0.7377 | 0.7692 | **0.8650** |

### After Feature Engineering (`DTI_Ratio_sq`, `Credit_Score_sq`)

| Model | Precision | Recall | F1 Score | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0.7846 | **0.8361** | **0.8095** | **0.8800** |
| **KNN (`n_neighbors=5`)** | 0.6731 | 0.5738 | 0.6195 | 0.7850 |
| **Gaussian Naive Bayes** | **0.8113** | 0.7049 | 0.7544 | 0.8600 |

- **Highest Precision:** Gaussian Naive Bayes (**0.8113** after feature engineering) — minimizes false-positive approvals of high-risk applicants.
- **Highest Accuracy & F1 Score:** Logistic Regression (**0.8800** accuracy, **0.8095** F1 score after feature engineering).

---

## Tech Stack

- **Python** (`pandas`, `numpy`)
- **Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`SimpleImputer`, `LabelEncoder`, `OneHotEncoder`, `StandardScaler`, `LogisticRegression`, `KNeighborsClassifier`, `GaussianNB`)

## Getting Started

1. Ensure `loan_approval_data.csv` is placed in the project root directory.
2. Install dependencies:
   ```bash
   pip install pandas numpy seaborn matplotlib scikit-learn jupyter
   ```
3. Open and run [`credit_wise.ipynb`](credit_wise.ipynb) in Jupyter Notebook or VS Code.
