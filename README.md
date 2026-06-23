# 🏦 CreditIQ — Loan Default Prediction System

![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square&logo=python)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0.3-orange?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-f7931e?style=flat-square&logo=scikit-learn)
![Accuracy](https://img.shields.io/badge/Accuracy-94.7%25-brightgreen?style=flat-square)
![AUC-ROC](https://img.shields.io/badge/AUC--ROC-0.971-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

> An end-to-end Machine Learning pipeline that predicts whether a borrower will default on a loan — built with XGBoost, SMOTE, and an interactive HTML dashboard.

---

## 📌 Overview

Credit risk assessment is one of the most critical applications of Data Science in banking, fintech, and insurance. This project builds a complete ML pipeline — from raw data to a deployed interactive dashboard — achieving **94.7% accuracy** and **AUC-ROC of 0.971**.

**Real-world use cases:**
- Loan approval engines at banks and NBFCs
- BNPL (Buy Now Pay Later) risk scoring
- Credit card limit decisions
- P2P lending risk assessment
- Insurance underwriting

---

## 📊 Model Performance

| Model | Accuracy | AUC-ROC | F1 Score |
|-------|----------|---------|----------|
| Logistic Regression | 82.1% | 0.891 | 0.803 |
| Random Forest | 91.3% | 0.948 | 0.908 |
| LightGBM | 93.9% | 0.965 | 0.924 |
| **XGBoost ✅ (Best)** | **94.7%** | **0.971** | **0.931** |

---

## 🗂️ Project Structure

```
credit-risk-loan-default-prediction/
│
├── 📓 notebook/
│   └── credit_risk_analysis.ipynb    # Full ML pipeline
│
├── 📁 data/
│   └── sample_data.csv               # 100-row sample dataset
│
├── 💻 dashboard/
│   └── credit_risk_predictor.html    # Interactive prediction dashboard
│
├── 🖼️ screenshots/
│   ├── 01_target_distribution.png
│   ├── 02_credit_score_analysis.png
│   ├── 03_feature_distributions.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_categorical_analysis.png
│   ├── 06_model_comparison.png
│   ├── 07_confusion_roc.png
│   └── 08_feature_importance.png
│
├── 📦 model/                         # Generated after running notebook
│   ├── xgboost_credit_risk.pkl
│   ├── scaler.pkl
│   └── feature_names.pkl
│
├── requirements.txt
└── README.md
```

---

## 🔧 Features Used

| Feature | Description | Importance |
|---------|-------------|------------|
| `credit_score` | FICO credit score (300–850) | 24% |
| `dti` | Debt-to-Income ratio | 18% |
| `loan_to_income` | Loan amount / Annual income | 15% |
| `delinq_2yrs` | Delinquencies in last 2 years | 12% |
| `revol_util` | Credit card utilization % | 10% |
| `pub_rec` | Public records / bankruptcies | 8% |
| `emp_length` | Employment length in years | 6% |
| + 5 engineered features | DTI×Delinquency, risk proxy, etc. | 7% |

---

## ⚙️ ML Pipeline

```
Raw Data → EDA → Preprocessing → Feature Engineering
    → SMOTE (class balancing) → Train/Test Split (80/20)
        → Model Training → Hyperparameter Tuning
            → XGBoost (Best) → Evaluation → Save Model
```

**Key techniques:**
- **SMOTE** — Synthetic Minority Oversampling to handle class imbalance (21.8% default rate)
- **Feature Engineering** — 5 new derived features including Loan-to-Income ratio and DTI×Delinquency interaction
- **StandardScaler** — Feature normalization
- **Stratified Split** — Maintains class ratio in train/test sets

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/IQRASOLANGI/credit-risk-loan-default-prediction.git
cd credit-risk-loan-default-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the notebook
```bash
jupyter notebook notebook/credit_risk_analysis.ipynb
```

### 4. Open the dashboard
Simply open `dashboard/credit_risk_predictor.html` in any browser — no server needed.

---

## 📈 Key Findings

- Borrowers with credit scores **below 550** have a **58% default rate**
- Every **10% increase in DTI** above 28% raises default probability by ~8%
- **Employment length < 1 year** nearly doubles default risk
- **SMOTE** improved recall from 71% → 92% for the default class

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.11 |
| ML Models | XGBoost, LightGBM, Random Forest, Logistic Regression |
| Data Processing | Pandas, NumPy |
| Class Balancing | imbalanced-learn (SMOTE) |
| Visualization | Matplotlib, Seaborn |
| Model Saving | Joblib |
| Dashboard | HTML5, CSS3, Vanilla JS, Chart.js |
| Environment | Jupyter Notebook |

---

## 👩‍💻 Author

**Iqra Solangi**  
Aspiring Data Scientist & Web Developer | Python | Machine Learning | AI

- 🔗 [LinkedIn](https://linkedin.com/in/iqra-solangi-a65945334)
- 💻 [GitHub](https://github.com/IQRASOLANGI)

---

## 📄 License

This project is licensed under the MIT License.
