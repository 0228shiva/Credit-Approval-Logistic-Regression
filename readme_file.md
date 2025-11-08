# Credit Approval Prediction with Logistic Regression

## Project Overview
A binary classification system to predict credit application approval using logistic regression. This project implements comprehensive data preprocessing, model training, coefficient interpretation (odds ratios), threshold analysis, and evaluation metrics for a fintech credit triage system.

---

## Dataset Information

### Synthetic Data Generation
This project uses **synthetically generated data** using scikit-learn's `make_classification` function with the following parameters:

- **Samples**: 5,000 credit applications
- **Features**: 13 (10 numeric, 3 categorical)
- **Classes**: 2 (Approved=1, Rejected=0)
- **Class Distribution**: Imbalanced (65% rejected, 35% approved)
- **Noise**: 5% label flip for realism
- **Missing Data**: ~2% missing values in Income, Credit_Score, and Education
- **Random State**: 42 (for reproducibility)

### Feature Descriptions

**Numeric Features:**
- `Age`: 18-75 years
- `Income`: $20,000-$200,000
- `Credit_Score`: 300-850 (FICO scale)
- `Loan_Amount`: $5,000-$100,000
- `Monthly_CC_Usage`: $0-$5,000
- `Experience`: 0-40 years work experience
- `Num_Credit_Card`: 1-8 credit cards
- `Dependents`: 0-5 dependents
- `Personal_Loan`: $0-$50,000 existing personal loans
- `Securities_Account`: 0 or 1 (binary)

**Categorical Features:**
- `Education`: High School, Bachelor, Master, PhD
- `Married`: Single, Married, Divorced
- `Self_Employed`: Salaried, Self_Employed, Business

**Target Variable:**
- `Loan_Status`: 0 (Rejected), 1 (Approved)

---

### Expected Output
- Console output with detailed analysis at each step
- 10 high-resolution visualizations saved in `figures/` directory
- Complete model evaluation metrics

### Output Files
All visualizations are saved in the `figures/` directory:
1. `01_target_distribution.png` - Class balance visualization
2. `02_numeric_distributions.png` - Distribution of numeric features
3. `03_boxplots_outliers.png` - Outlier detection boxplots
4. `04_correlation_heatmap.png` - Feature correlation matrix
5. `05_feature_vs_target.png` - Feature relationships with target
6. `06_feature_coefficients.png` - Top 15 feature coefficients
7. `07_confusion_matrix.png` - Confusion matrices (counts & normalized)
8. `08_roc_curve.png` - ROC curve with AUC score
9. `09_precision_recall_curve.png` - Precision-Recall curve
10. `10_threshold_analysis.png` - Threshold impact analysis

---

## Key Decisions & Methodology

### 1. Data Preprocessing
- **Train/Test Split**: 80/20 with stratification (maintains class balance)
- **Missing Value Imputation**:
  - Numeric features: Median imputation (robust to outliers)
  - Categorical features: Most frequent value imputation
- **Encoding**: One-Hot Encoding for categorical variables with `handle_unknown='ignore'`
- **Scaling**: StandardScaler for numeric features (mean=0, std=1)
- **Pipeline**: ColumnTransformer + Pipeline for reproducible preprocessing

### 2. Model Selection & Hyperparameters
- **Algorithm**: Logistic Regression
- **Regularization**: L2 (Ridge) with C=1.0
- **Solver**: lbfgs (efficient for small-to-medium datasets)
- **Class Weighting**: `balanced` to handle class imbalance
- **Max Iterations**: 1000 (ensures convergence)

**Rationale**: Logistic regression chosen for interpretability (coefficients → odds ratios), computational efficiency, and strong baseline performance for binary classification.

### 3. Threshold Selection
- **Analysis Range**: 0.10 to 0.95 (tested 18 thresholds)
- **Optimal Threshold**: 0.60 (maximizes F1 score)
- **Business Context**:
  - Conservative threshold (0.60) balances precision and recall
  - Reduces false positives (bad loans approved)
  - Suitable for risk-averse fintech applications

### 4. Evaluation Metrics
- **Primary Metrics**:
  - Accuracy: 79.40%
  - Precision: 73.39%
  - Recall: 66.85%
  - F1 Score: 69.97%
  - ROC-AUC: 81.69%
- **Why These Metrics?**
  - Accuracy: Overall correctness
  - Precision: Minimize false positives (bad loans)
  - Recall: Capture true positives (good applicants)
  - F1: Balance precision/recall
  - ROC-AUC: Threshold-independent performance

---

## Results Summary

### Model Performance (Test Set)
| Metric | Score |
|--------|-------|
| Accuracy | 79.40% |
| Precision | 73.39% |
| Recall | 66.85% |
| F1 Score | 69.97% |
| ROC-AUC | 81.69% |

### Top 5 Feature Coefficients (Odds Ratios)

1. **Personal_Loan** (OR: 0.33) - Higher existing loans **decrease** approval odds by 67%
2. **Monthly_CC_Usage** (OR: 0.34) - Higher credit card usage **decreases** approval odds by 66%
3. **Dependents** (OR: 2.35) - More dependents **increase** approval odds by 135%
4. **Income** (OR: 0.54) - Counterintuitively **decreases** odds by 46% (possible synthetic data artifact)
5. **Loan_Amount** (OR: 1.55) - Higher loan amounts **increase** approval odds by 55%

### Confusion Matrix (Threshold = 0.60)
|              | Predicted Rejected | Predicted Approved |
|--------------|--------------------|--------------------|
| **Actual Rejected** | 553 (86%) | 88 (14%) |
| **Actual Approved** | 119 (33%) | 240 (67%) |

---

