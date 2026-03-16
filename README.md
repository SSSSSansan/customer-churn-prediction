# 📉 Customer Churn Prediction

> End-to-end ML pipeline to predict telecom customer churn —  
> featuring EDA, feature engineering, model comparison, hyperparameter tuning, and business insights.

---

## 📌 Problem Statement

Customer churn is one of the most expensive problems in subscription-based businesses.  
Identifying at-risk customers **before** they leave enables proactive retention strategies —  
and even a 5% improvement in retention can increase profits by 25–95%.

This project builds a binary classifier on the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) to predict whether a customer will churn, and surfaces the key business drivers behind that decision.

---

## 📁 Project Structure

```
customer-churn/
│
├── data/
│   └── churn.csv                    ← Telco dataset (rename .xls → .csv)
│
├── notebooks/
│   └── churn_analysis.ipynb         ← Full pipeline notebook
│
├── src/
│   └── preprocessing.py             ← Reusable cleaning & feature engineering functions
│
├── plots/                           ← Auto-generated visualizations (saved during run)
│   ├── 01_churn_distribution.png
│   ├── 02_numerical_distributions.png
│   ├── 03_categorical_churn_rates.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_model_comparison.png
│   ├── 06_confusion_matrix.png
│   ├── 07_roc_curves.png
│   ├── 08_feature_importance.png
│   └── 09_feature_importance_comparison.png
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🔄 Pipeline

```
1. Setup & Imports
2. Load Data                   →  7,043 rows × 21 columns
3. Exploratory Data Analysis
   ├── Target distribution     →  26.5% churn rate (moderate imbalance)
   ├── Numerical distributions by churn status
   ├── Categorical churn rates per category
   └── Correlation heatmap
4. Data Cleaning               →  Fix TotalCharges dtype, drop customerID, encode target
5. Feature Engineering         →  4 new features (see below)
6. Preprocessing               →  LabelEncoder + StandardScaler + stratified 80/20 split
7. Model Training & Comparison →  Logistic Regression, Random Forest, XGBoost
8. Hyperparameter Tuning       →  RandomizedSearchCV, 50 iterations, 5-fold stratified CV
9. Final Evaluation            →  Classification report, Confusion matrix, ROC curves
10. Feature Importance         →  XGBoost gain + Random Forest comparison
11. Conclusions                →  Findings, business recommendations, next steps
```

---

## ⚙️ Feature Engineering

Four new features were created from domain knowledge:

| Feature | Formula | Intuition |
|---|---|---|
| `AvgMonthlySpend` | `TotalCharges / tenure` | Normalized historical spend |
| `ChargeRatio` | `MonthlyCharges / TotalCharges` | Detects recent price increases |
| `TenureBand` | binned tenure | Customer lifecycle stage |
| `NumServices` | count of add-on services | Higher count = stronger lock-in |

---

## 📊 Results

| Model | Precision | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.661 | 0.537 | 0.847 |
| Random Forest | 0.603 | 0.476 | 0.821 |
| XGBoost (baseline) | 0.562 | 0.476 | 0.812 |
| **XGBoost (tuned)** | **0.680** | **0.520** | **0.848** |

**Best model:** Tuned XGBoost — ROC-AUC **0.848**  
Confusion matrix on test set (1,409 samples):

```
                 Predicted No    Predicted Yes
Actual No            945              90        (91% correctly retained)
Actual Yes           180             194        (52% churners caught)
```

> **Note:** Logistic Regression matched XGBoost on ROC-AUC at baseline —  
> a reminder that simpler models are strong baselines on structured tabular data.

---

## 🔑 Key Findings

1. **`tenure` is the strongest predictor** — customers in their first 12 months are at highest risk.
2. **`Contract` type is critical** — month-to-month customers churn at ~43% vs ~3% for 2-year contracts.
3. **Fiber optic users over-churn** — despite being a premium service, it's tied to high costs and low retention.
4. **`NumServices` reduces churn** — customers with 4+ add-ons switch significantly less (switching cost effect).
5. **`ChargeRatio`** (engineered) — a spike in monthly vs. historical charges signals elevated churn risk.

---

## 💼 Business Recommendations

| Finding | Action |
|---|---|
| Month-to-month churn at 43% | Offer discounted annual contracts at the 6-month mark |
| Highest churn in first 12 months | Trigger onboarding retention campaigns in months 1–6 |
| Fiber optic over-churn | Audit pricing and service quality for fiber users |
| Low add-on adoption = higher churn | Proactively bundle 2–3 services from day one |

---

## ⚠️ Limitations & Next Steps

**Current limitations:**
- Recall of 0.52 — the model misses ~half of actual churners (180 False Negatives)
- LabelEncoder used for simplicity; One-Hot Encoding would be more rigorous
- No temporal validation — ideally evaluated on future time periods

**Planned improvements:**
- [ ] SMOTE or `class_weight='balanced'` to improve Recall on minority class
- [ ] SHAP values for individual-level prediction explainability
- [ ] Decision threshold tuning (lower than 0.5 to prioritize Recall over Precision)
- [ ] Time-based train/test split for realistic deployment validation
- [ ] FastAPI endpoint for real-time churn scoring

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/customer-churn.git
cd customer-churn
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the dataset
Download from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn),  
rename the file to `churn.csv`, and place it in the `data/` folder.

> The file may download with an `.xls` extension — it's actually CSV format. Just rename it.

### 4. Run the notebook
```bash
jupyter notebook notebooks/churn_analysis.ipynb
```

Plots are saved automatically to `plots/` as each cell runs.

---

## 📦 Requirements

```
pandas>=2.0.0
numpy>=1.24.0
matplotlib>=3.7.0
seaborn>=0.12.0
scikit-learn>=1.3.0
xgboost>=1.7.0
jupyter>=1.0.0
notebook>=7.0.0
```
