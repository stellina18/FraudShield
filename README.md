# FraudShield
### Explainable Financial Fraud Detection & Risk Scoring Engine

FraudShield is an end-to-end classical machine-learning system for detecting fraudulent financial transactions and converting fraud probabilities into actionable decisions:

**Approve → Manual Review → Block**

The project focuses on severe class imbalance, temporal leakage, probability calibration, financial cost, explainability, model errors, and performance stability over time.

## Key Results

| Metric | Result |
|---|---:|
| Best validation PR-AUC | **0.6280** |
| Best validation ROC-AUC | **0.9267** |
| Fraud recall at financially optimal threshold | **54.98%** |
| Financially optimal threshold | **0.20** |
| F1-optimal threshold | **0.30** |
| F1-optimal expected cost | **$314,662.78** |
| Financially optimal expected cost | **$285,593.30** |
| Expected cost reduction | **~$29,069 (9.2%)** |

The tuned XGBoost model achieved the strongest validation PR-AUC. The financially optimized threshold increases recall by accepting more alerts because missed fraud carries substantially higher modeled cost than false-positive investigation.

## 1. Problem Statement

Financial fraud detection is a highly imbalanced classification problem: fraudulent transactions are rare, but the cost of missing them can be substantial.

FraudShield addresses this by:

- handling severe class imbalance;
- comparing multiple supervised and unsupervised approaches;
- using chronological validation to reduce future-information leakage;
- engineering behavioral, temporal, amount, deviation, and missingness features;
- tuning XGBoost directly for PR-AUC;
- evaluating probability calibration;
- optimizing the decision threshold using an explicit financial cost model;
- producing a risk score and operational decision;
- explaining individual predictions with SHAP;
- analyzing model errors by device and other transaction characteristics;
- checking performance stability across time.

## 2. Dataset

**Primary dataset:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)

The project uses:

- `train_transaction.csv`
- `train_identity.csv`
- a left join on `TransactionID`
- **590,540 transactions × 434 columns** after the initial merge
- target: `isFraud`
- fraud rate: approximately **3.5%**

The raw Kaggle data is **not included in this repository**.

### Dataset setup

Download the dataset from Kaggle and place the required CSV files in a local `data/` directory before running the notebook.

## 3. System Architecture

```text
Raw Transactions
       ↓
Data Cleaning
       ↓
Exploratory Data Analysis
       ↓
Chronological Train / Validation / Test Split
       ↓
Feature Engineering
       ↓
Class Imbalance Experiments
       ↓
Supervised + Unsupervised Models
       ↓
XGBoost Hyperparameter Optimization
       ↓
Probability Calibration
       ↓
Financial Threshold Optimization
       ↓
Risk Score
       ↓
Approve / Review / Block
       ↓
SHAP Explanation
       ↓
Error Analysis + Concept Drift
```

## 4. Exploratory Data Analysis

Important findings:

- Fraud represents only about **3.5%** of transactions.
- Accuracy is therefore misleading as a primary metric.
- `TransactionAmt` is strongly right-skewed and is log-transformed.
- Missingness is informative, particularly for identity and device-related fields.
- Fraud rates vary substantially across email domains.
- Mobile transactions show a higher fraud rate than desktop transactions and are harder for the model to classify correctly.
- `TransactionDT` is relative rather than a real-world timestamp, but its ordering is useful for temporal validation.

## 5. Validation Strategy

A random split was **not used as the primary evaluation strategy**.

Because transactions occur sequentially, random shuffling can allow future information to influence training and produce an unrealistic evaluation.

Instead, transactions are sorted by `TransactionDT`:

```text
70% oldest transactions → Train
15% next transactions   → Validation
15% newest transactions → Test
```

This simulates training on historical transactions and predicting future transactions.

> This repository does not claim a separate random-split-vs-temporal-split benchmark. Random splitting was intentionally avoided for the main evaluation.

## 6. Feature Engineering

### Time features

- `hour`
- `day`
- `day_of_week`
- `elapsed_days`

### Amount features

- `log_amount`
- `amount_decimal`

### Behavioral / frequency features

- `card1_transaction_count`
- `card1_avg_amount`
- `card1_addr1_frequency`
- `card1_email_frequency`
- `device_transaction_count`
- `email_transaction_count`

### Deviation features

- `amount_deviation`
- `amount_deviation_ratio`

### Missingness features

- `number_of_missing_features`
- `identity_missing`
- `device_info_missing`

Transactions with identity information present showed a materially different fraud rate from transactions where identity information was missing, demonstrating that missingness itself can carry predictive signal.

## 7. Model Comparison

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8181 | 0.3477 | 0.6334 | 0.2005 | 0.3046 |
| Random Forest | 0.8668 | 0.4646 | 0.8493 | 0.2298 | 0.3617 |
| **XGBoost** | **0.9051** | **0.5585** | 0.8457 | **0.3422** | **0.4872** |
| LightGBM | 0.9038 | 0.5551 | 0.8397 | 0.3376 | 0.4816 |

XGBoost was selected as the primary supervised model.

## 8. Hyperparameter Optimization

XGBoost was tuned with **Optuna** using a TPE sampler over 20 trials. The objective was PR-AUC.

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| XGBoost (Default) | 0.9114 | 0.5665 | 0.8398 | 0.3498 | 0.4939 |
| **XGBoost (Tuned)** | **0.9267** | **0.6280** | **0.8780** | **0.3619** | **0.5126** |

## 9. Class Imbalance Experiments

| Strategy | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Original | 0.9114 | **0.5665** | **0.8398** | 0.3498 | **0.4939** |
| Class Weighting | 0.9143 | 0.5441 | 0.2496 | 0.7189 | 0.3706 |
| Random Undersampling | 0.9111 | 0.5217 | 0.1913 | 0.7607 | 0.3057 |
| SMOTE | 0.8835 | 0.4952 | 0.6637 | 0.3872 | 0.4891 |

The experiments show the trade-off between recall and precision. The final operating point is selected through financial threshold optimization rather than recall alone.

## 10. Anomaly Detection

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Isolation Forest | 0.7673 | 0.1128 | 0.1525 | 0.1358 | 0.1436 |
| Local Outlier Factor | 0.6399 | 0.0606 | 0.0859 | 0.1755 | 0.1154 |
| One-Class SVM | 0.6849 | 0.0781 | 0.1077 | 0.1778 | 0.1341 |
| Supervised XGBoost | 0.9114 | 0.5665 | 0.8398 | 0.3498 | 0.4939 |
| **Hybrid XGBoost + Isolation Forest** | 0.9111 | **0.5725** | **0.8521** | 0.3409 | 0.4870 |

Unsupervised anomaly detection alone performs substantially worse than supervised learning, while the hybrid experiment provides a small PR-AUC improvement.

## 11. Probability Calibration

| Method | Brier Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Raw | 0.02284 | 0.90494 | 0.53643 |
| Platt Scaling | 0.02376 | 0.90494 | 0.53643 |
| **Isotonic** | **0.02233** | 0.90465 | 0.52466 |

Isotonic regression achieved the lowest Brier Score and was selected as the final calibrator.

The calibrated model is used by the downstream risk engine and prediction/explanation interface.

## 12. Financial Threshold Optimization

The approximate business cost model is:

- **Missed fraud:** transaction amount
- **False positive:** $25
- **Flagged transaction:** $5 investigation cost

Thresholds from 0.05 to 0.90 were evaluated.

| Threshold | t | Precision | Recall | Expected Cost |
|---|---:|---:|---:|---:|
| F1-optimal | 0.30 | 0.6311 | 0.4512 | $314,662.78 |
| **Financially optimal** | **0.20** | 0.4819 | **0.5498** | **$285,593.30** |

The financially optimal threshold reduces modeled expected cost by approximately **$29,069 (9.2%)** compared with the F1-optimal threshold.

This is a **cost reduction**, not a claim of a 9.2% false-positive-rate reduction.

## 13. Risk Scoring Engine

| Fraud Probability | Risk Level | Decision |
|---|---|---|
| `< 0.20` | Low | **APPROVE** |
| `0.20 – < 0.70` | Medium | **REVIEW** |
| `≥ 0.70` | High | **BLOCK** |

Example:

```json
{
  "fraud_probability": 0.9115,
  "risk_score": 91,
  "risk_level": "High",
  "decision": "BLOCK"
}
```

## 14. Explainability with SHAP

SHAP `TreeExplainer` is used for:

- global feature importance;
- SHAP beeswarm analysis;
- individual waterfall analysis;
- transaction-level risk factors.

For the example correctly identified fraud transaction, important risk factors included:

- `V311`
- `D2`
- `V83`
- `V62`
- `hour`
- `card1_transaction_count`

The engineered `card1_transaction_count` feature appearing among important SHAP drivers demonstrates that behavioral feature engineering contributes directly to model decisions.

## 15. Error Analysis

The test-set predictions are categorized into true positives, false positives, true negatives, and false negatives.

At the default threshold:

```text
True Negatives  = 85,276
False Negatives = 2,112
True Positives  = 971
False Positives = 222
```

The notebook also analyzes error patterns by device and other transaction characteristics.

Mobile transactions show higher false-negative and false-positive rates than desktop transactions, indicating that mobile fraud is more difficult for the model to classify correctly.

## 16. Concept Drift

The chronological test set was divided into four periods.

| Period | PR-AUC | ROC-AUC |
|---|---:|---:|
| Period 1 | ~0.58 | ~0.91 |
| Period 2 | ~0.47 | ~0.89 |
| Period 3 | ~0.53 | ~0.90 |
| Period 4 | ~0.56 | ~0.92 |

There is no clear monotonic decline in performance, so the experiment does not indicate strong concept drift over this test window. Period 2 shows a temporary PR-AUC decline that would be worth monitoring in production.

The notebook recommends weekly PR-AUC monitoring and monthly retraining as a starting operational cadence.

## 17. Prediction & Explanation Interface

The notebook contains production-style callable functions rather than a deployed web API.

### `predict_endpoint(row_index)`

Returns:

```text
fraud_probability
risk_score
risk_level
decision
```

The endpoint uses the **selected calibrated model**, keeping the prediction interface consistent with the calibration and threshold-optimization pipeline.

### `explain_endpoint(row_index)`

Returns the same risk information plus the top SHAP-ranked risk factors.

The functions can later be moved into a FastAPI service such as:

```text
POST /predict
POST /explain
```

No production API is claimed to be deployed in this repository.

## 18. Repository Structure

This repository currently uses a **single end-to-end notebook**.

```text
fraudshield-ml/
│
├── README.md
├── fraud-detection.ipynb
├── requirements.txt
├── .gitignore
│
├── data/
│   └── README.md
│
├── models/
│   └── README.md
│
└── reports/
    └── figures/
```

Raw Kaggle data is intentionally excluded from GitHub.

## 19. Installation & Usage

### Clone

```bash
git clone <repo-url>
cd fraudshield-ml
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Dataset

Download the IEEE-CIS Fraud Detection dataset from Kaggle and place the required CSV files in the local `data/` directory.

### Run

Open `fraud-detection.ipynb` and execute the notebook from top to bottom.

The notebook contains:

```text
EDA
→ Feature Engineering
→ Temporal Validation
→ Baseline
→ Model Comparison
→ Optuna Tuning
→ Imbalance Experiments
→ Anomaly Detection
→ Calibration
→ Cost Optimization
→ Risk Scoring
→ SHAP
→ Error Analysis
→ Concept Drift
→ Prediction / Explanation Interface
```

## 20. Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Imbalanced-learn
- Optuna
- SHAP
- Matplotlib
- Seaborn
- Joblib
- KaggleHub

**Approach:** classical machine learning; no deep-learning framework is required.

## 21. Reproducibility Notes

- Raw Kaggle data is excluded from version control.
- The notebook is designed to run sequentially from top to bottom.
- Temporal splitting is used for the primary evaluation.
- Calibration is fitted using the validation set and evaluated on the held-out test set.
- The final risk engine uses the selected calibrated probability.
- The financially optimized threshold is derived from the documented cost assumptions.

## 22. Limitations

This is an offline modeling study rather than a production fraud platform.

Current limitations:

- no deployed FastAPI service;
- no live transaction stream;
- no real-time feature store;
- no live monitoring dashboard;
- the financial cost model uses approximate fixed costs;
- the Kaggle dataset is historical;
- concept-drift analysis covers the available held-out test window rather than live traffic.

## 23. Future Improvements

1. FastAPI deployment for `/predict` and `/explain`.
2. Real-time feature generation and a feature store.
3. Monitoring dashboards for PR-AUC, recall, false-positive rate, calibration, and drift.
4. Automated model retraining.
5. Cost parameters learned from actual business outcomes.
6. Segment-specific threshold optimization.
7. Docker-based deployment.
8. CI checks for data, model, and API changes.
