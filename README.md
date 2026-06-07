# CreditIQ — Credit Default Risk Model

End-to-end credit risk modeling pipeline on the [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) dataset. Predicts probability of loan default across 307,511 applicants using a multi-table feature engineering pipeline, LightGBM, and credit-industry evaluation standards.

**AUC 0.77 · KS 0.40 · Gini 0.54 · PSI 0.0002**

---

## Problem Statement

A lender needs to decide whether to approve or decline a loan application. Approving a borrower who defaults costs money. Declining a borrower who would have repaid costs revenue. This model outputs a **probability of default (PD)** per applicant — giving the business a score to make that decision at a configurable risk threshold.

`TARGET = 1` → defaulted (90+ days past due)  
`TARGET = 0` → repaid  
Class imbalance: **91.9% good, 8.1% bad** (11.4:1 ratio)

---

## Data

Three relational tables from Home Credit (Kaggle):

| Table | Rows | Columns | Description |
|---|---|---|---|
| `application_train.csv` | 307,511 | 122 | One row per applicant. Core table with TARGET. |
| `bureau.csv` | 1,716,428 | 17 | External credit history across all lenders (bureau data). Many rows per applicant. |
| `previous_application.csv` | 1,670,214 | 37 | Prior loan applications at Home Credit. Many rows per applicant. |

All three tables join via `SK_ID_CURR` (applicant ID).

---

## Pipeline

```
load_data.py              Load and validate 3 source CSVs
      ↓
eda.py                    Filter 122 → 38 features, analyze distributions
      ↓
feature_engineering.py    Clean, engineer, aggregate, WOE encode → train/test split
      ↓
model.py                  Feature selection, 5-fold CV, LightGBM training
      ↓
evaluate.py               SHAP, KS plot, PSI, business threshold selection
```

Run in sequence:
```bash
python src/eda.py
python src/feature_engineering.py
python src/model.py
python src/evaluate.py
```

---

## Feature Engineering

Starting from 38 EDA-selected features across `application_train`, the pipeline builds 75 total features before final selection:

**Cleaning**
- `DAYS_EMPLOYED` sentinel value (365,243) detected in 55,374 rows (18%) — flagged as `DAYS_EMPLOYED_ANOMALY` and replaced with NaN before imputation
- All `DAYS_*` columns converted to `YEARS_*` (absolute values in years)
- `OCCUPATION_UNKNOWN` binary flag created before imputing 31% missingness in `OCCUPATION_TYPE`
- Numeric imputation: median. Categorical imputation: mode.

**Engineered ratio features**

| Feature | Formula | Why |
|---|---|---|
| `EXT_SOURCE_MEAN` | mean(EXT_1, EXT_2, EXT_3) | Combines 3 credit scores — ranked #1 feature |
| `EXT_SOURCE_MIN` | min(EXT_1, EXT_2, EXT_3) | Worst-case credit score view |
| `RATIO_ANNUITY_TO_INCOME` | annuity / income | Repayment burden |
| `RATIO_CREDIT_TO_GOODS` | credit / goods price | Leverage on purchase |
| `EMPLOYMENT_TO_AGE_RATIO` | years employed / age | Employment stability |
| `INCOME_PER_PERSON` | income / family size | Adjusted income |

**Bureau aggregation** (1,716,428 rows → 14 features per applicant)
- Loan counts by status (active, closed, bad debt)
- Max and mean days past due
- Total overdue amount, total debt, total credit
- Credit recency, prolongation count, debt-to-credit ratio

**Previous application aggregation** (1,670,214 rows → 13 features per applicant)
- Application counts by outcome (approved, refused, canceled)
- Approval rate, refusal rate
- Average loan amount, credit-to-application ratio
- Recency of last application

**Encoding**

| Type | Columns | Method |
|---|---|---|
| Binary | `CODE_GENDER`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `NAME_CONTRACT_TYPE` | Fixed mapping |
| Ordinal | `NAME_EDUCATION_TYPE` | 1–5 (risk gradient confirmed in EDA) |
| High-cardinality | `ORGANIZATION_TYPE`, `OCCUPATION_TYPE`, `NAME_INCOME_TYPE`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `NAME_TYPE_SUITE` | WOE encoding (fit on train only) |

**WOE encoding** replaces each category with its Weight of Evidence:
```
WOE = ln(% of good applicants in category / % of bad applicants in category)
```
Positive WOE = safer than average. Negative WOE = riskier. Fitted on train set only and applied to test via mapping — no leakage.

**Information Value (IV)** computed across all 75 features:

| Feature | IV | Strength |
|---|---|---|
| EXT_SOURCE_MEAN | 0.617 | Strong |
| EXT_SOURCE_MIN | 0.469 | Strong |
| EXT_SOURCE_3 | 0.314 | Strong |
| EXT_SOURCE_2 | 0.303 | Strong |
| EXT_SOURCE_1 | 0.137 | Medium |
| BUREAU_DAYS_CREDIT_MEAN | 0.112 | Medium |
| YEARS_EMPLOYED | 0.108 | Medium |

---

## Modeling

**Feature selection:** IV ≥ 0.02 threshold + binary flags force-kept → 48 features selected from 75.

**LightGBM parameters:**
```python
objective        = 'binary'
metric           = 'auc'
scale_pos_weight = 11.39      # 11.4:1 class imbalance ratio from EDA
learning_rate    = 0.05
num_leaves       = 31
feature_fraction = 0.8
bagging_fraction = 0.8
lambda_l1        = 0.1
lambda_l2        = 0.1
```

**Stratified 5-fold cross-validation:**

| Fold | AUC | Gini | Best Round |
|---|---|---|---|
| 1 | 0.7622 | 0.5244 | 193 |
| 2 | 0.7653 | 0.5306 | 251 |
| 3 | 0.7665 | 0.5330 | 214 |
| 4 | 0.7665 | 0.5330 | 342 |
| 5 | 0.7648 | 0.5297 | 230 |
| **Mean** | **0.7651 ± 0.0016** | **0.5301** | — |

Std of 0.0016 across folds indicates stable, reliable performance.

**Final model:** 345 trees, early stopping on test AUC.

---

## Evaluation

### Credit Risk Metrics

| Metric | Value | Benchmark |
|---|---|---|
| AUC-ROC | 0.7698 | > 0.75 = good |
| Gini Coefficient | 0.5397 | 0.40–0.60 = good |
| KS Statistic | 0.4026 | > 0.40 = good |
| PSI (train vs test) | 0.0002 | < 0.10 = stable |

**KS Statistic** is the primary model validation metric used by banks — measures maximum separation between good and bad score distributions.

**Gini = 2 × AUC − 1** — industry standard summary statistic reported alongside AUC in credit risk.

**PSI** (Population Stability Index) measures whether score distributions have drifted between train and test. PSI 0.0002 confirms the model is stable.

### Feature Importance (by SHAP)

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | EXT_SOURCE_MEAN | 0.476 |
| 2 | PREV_CREDIT_TO_APPLICATION_RATIO | 0.128 |
| 3 | RATIO_CREDIT_TO_GOODS | 0.118 |
| 4 | CODE_GENDER | 0.108 |
| 5 | NAME_EDUCATION_TYPE | 0.099 |

The top 3 features are all engineered — not present in the raw data. `EXT_SOURCE_MEAN` (combining three external credit scores) is the dominant signal by a large margin.

### Business Threshold Selection

The model outputs PD scores. Threshold selection is a business decision based on risk appetite — not a mathematical optimisation:

| Target Bad Rate | Threshold | Approve% | Bad Rate | Caught Defaults |
|---|---|---|---|---|
| 2% | 0.262 | 35.1% | 2.00% | 91.3% |
| 3% | 0.401 | 56.5% | 3.00% | 79.0% |
| **4% (recommended)** | **0.525** | **71.9%** | **4.00%** | **64.4%** |
| 5% | 0.609 | 80.8% | 4.71% | 52.9% |

At the recommended 4% operating point: approve 71.9% of applicants, achieve a 4.00% bad rate in the approved book (half the overall 8.07% baseline), and reject 64.4% of all defaults.

### SHAP Adverse Action Framework

For each declined applicant, the top positive SHAP contributors map directly to ECOA-required adverse action reasons:

```
Applicant declined (PD: 0.83)
  Risk factors:
    EXT_SOURCE_MEAN    SHAP +0.707  (low external credit score)
    EXT_SOURCE_MIN     SHAP +0.298  (worst score near zero)
    CODE_GENDER        SHAP +0.224
  Mitigating factors:
    YEARS_BIRTH        SHAP -0.068
    BUREAU_DEBT_TO_CREDIT  SHAP -0.037
```

---

## Project Structure

```
credit-risk-model/
│
├── src/
│   ├── load_data.py            # Load and validate source CSVs
│   ├── eda.py                  # Column filtering, EDA, IV ranking
│   ├── feature_engineering.py  # Clean, engineer, aggregate, encode, split
│   ├── model.py                # CV, LightGBM training, evaluation
│   └── evaluate.py             # SHAP, KS plot, PSI, business threshold
│
├── outputs/                    # Generated — not committed
│   ├── eda/                    # EDA plots
│   ├── model/                  # Saved model, predictions, metrics
│   └── evaluate/               # ROC, KS, SHAP, PSI plots
│
├── data/                       # Not committed — download from Kaggle
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# Clone and install
git clone https://github.com/yourusername/credit-risk-model
cd credit-risk-model
pip install -r requirements.txt

# Download data from Kaggle
# https://www.kaggle.com/competitions/home-credit-default-risk/data
# Place in data/:
#   application_train.csv
#   bureau.csv
#   previous_application.csv

# Run pipeline
python src/eda.py
python src/feature_engineering.py
python src/model.py
python src/evaluate.py
```

---

## Key Design Decisions

**WOE over one-hot encoding** — Weight of Evidence keeps high-cardinality columns (e.g. `ORGANIZATION_TYPE` with 58 categories) as single numeric features encoding risk signal directly. One-hot would produce 97 sparse dummy columns. WOE is also the industry standard in credit risk due to its compatibility with logistic regression scorecards.

**Train/test split before encoding** — WOE mapping is fitted on training data only and applied to test via lookup. This prevents target leakage — test applicant outcomes never influence the encoding.

**Business threshold over F1** — F1 maximisation has no meaning in credit risk. The threshold table lets the business pick an operating point based on their risk appetite and revenue targets.

**IV for feature selection** — Information Value measures predictive power specifically for binary classification. More appropriate than correlation for this problem as it captures non-linear distributional separation.

---

## Requirements

```
pandas==2.3.3
numpy==2.4.1
matplotlib==3.10.3
seaborn==0.13.2
scikit-learn==1.8.0
lightgbm==4.6.0
shap==0.51.0
scipy==1.15.3
```

---

## Dataset

[Home Credit Default Risk — Kaggle Competition](https://www.kaggle.com/competitions/home-credit-default-risk/data)

Requires a free Kaggle account and competition rule acceptance to download.
