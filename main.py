"""
Credit Approval Prediction using Logistic Regression
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve,
    precision_recall_curve, classification_report
)
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

def generate_synthetic_credit_data(n_samples=5000):
    """
    Generate synthetic credit approval dataset with realistic features

    Parameters:
    -----------
    n_samples : int
        Number of samples to generate

    Returns:
    --------
    pd.DataFrame : Generated dataset with features and target
    """
    print(f"Generating synthetic credit dataset with {n_samples} samples...")

    # Generate base features using make_classification
    X, y = make_classification(
        n_samples=n_samples,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_classes=2,
        weights=[0.65, 0.35],  # Imbalanced classes
        flip_y=0.05,  # Add some noise
        random_state=RANDOM_STATE
    )

    # Create realistic feature names and transform to meaningful ranges
    data = pd.DataFrame()

    # Age: 18-75 years
    data['Age'] = (X[:, 0] * 15 + 45).clip(18, 75).astype(int)

    # Income: 20k-200k
    data['Income'] = (np.exp(X[:, 1] * 0.5 + 10.5)).clip(20000, 200000).astype(int)

    # Credit_Score: 300-850
    data['Credit_Score'] = (X[:, 2] * 150 + 600).clip(300, 850).astype(int)

    # Loan_Amount: 5k-100k
    data['Loan_Amount'] = (np.exp(X[:, 3] * 0.4 + 9)).clip(5000, 100000).astype(int)

    # Monthly_CC_Usage: 0-5000
    data['Monthly_CC_Usage'] = (X[:, 4] * 1000 + 1500).clip(0, 5000).astype(int)

    # Experience: 0-40 years
    data['Experience'] = (X[:, 5] * 10 + 10).clip(0, 40).astype(int)

    # Num_Credit_Card: 1-8
    data['Num_Credit_Card'] = (X[:, 6] * 2 + 3).clip(1, 8).astype(int)

    # Dependents: 0-5
    data['Dependents'] = (X[:, 7] * 1.5 + 1.5).clip(0, 5).astype(int)

    # Personal_Loan: 0-50k
    data['Personal_Loan'] = (X[:, 8] * 15000 + 10000).clip(0, 50000).astype(int)

    # Securities_Account: binary
    data['Securities_Account'] = (X[:, 9] > 0).astype(int)

    # Categorical features
    education_categories = ['High School', 'Bachelor', 'Master', 'PhD']
    data['Education'] = np.random.choice(education_categories, n_samples,
                                        p=[0.2, 0.5, 0.25, 0.05])

    married_categories = ['Single', 'Married', 'Divorced']
    data['Married'] = np.random.choice(married_categories, n_samples,
                                      p=[0.35, 0.55, 0.1])

    employment_categories = ['Salaried', 'Self_Employed', 'Business']
    data['Self_Employed'] = np.random.choice(employment_categories, n_samples,
                                            p=[0.7, 0.2, 0.1])

    # Add some missing values (realistic scenario)
    missing_indices = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
    data.loc[missing_indices[:len(missing_indices)//3], 'Income'] = np.nan
    data.loc[missing_indices[len(missing_indices)//3:2*len(missing_indices)//3], 'Credit_Score'] = np.nan
    data.loc[missing_indices[2*len(missing_indices)//3:], 'Education'] = np.nan

    # Target variable: Loan_Status (1 = Approved, 0 = Rejected)
    data['Loan_Status'] = y

    print(f"Dataset generated successfully!")
    print(f"Shape: {data.shape}")
    print(f"Approval rate: {y.mean():.2%}")

    return data

def perform_eda(data):
    """
    Perform Exploratory Data Analysis and save visualizations

    Parameters:
    -----------
    data : pd.DataFrame
        Input dataset
    """
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)

    # Basic information
    print("\nDataset Info:")
    print(data.info())

    print("\nBasic Statistics:")
    print(data.describe())

    print("\nMissing Values:")
    missing = data.isnull().sum()
    print(missing[missing > 0])

    print("\nClass Balance:")
    print(data['Loan_Status'].value_counts())
    print(f"Approval Rate: {data['Loan_Status'].mean():.2%}")

    # Create figure directory
    import os
    os.makedirs('figures', exist_ok=True)

    # 1. Target Distribution
    fig, ax = plt.subplots(figsize=(8, 6))
    data['Loan_Status'].value_counts().plot(kind='bar', ax=ax, color=['#e74c3c', '#2ecc71'])
    ax.set_title('Credit Approval Distribution', fontsize=14, fontweight='bold')
    ax.set_xlabel('Loan Status (0=Rejected, 1=Approved)', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_xticklabels(['Rejected', 'Approved'], rotation=0)
    plt.tight_layout()
    plt.savefig('figures/01_target_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: figures/01_target_distribution.png")

    # 2. Numerical Features Distribution
    numeric_cols = ['Age', 'Income', 'Credit_Score', 'Loan_Amount', 'Experience']
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for idx, col in enumerate(numeric_cols):
        axes[idx].hist(data[col].dropna(), bins=30, color='#3498db', alpha=0.7, edgecolor='black')
        axes[idx].set_title(f'{col} Distribution', fontsize=11, fontweight='bold')
        axes[idx].set_xlabel(col, fontsize=10)
        axes[idx].set_ylabel('Frequency', fontsize=10)
        axes[idx].grid(alpha=0.3)

    # Remove extra subplot
    fig.delaxes(axes[5])
    plt.tight_layout()
    plt.savefig('figures/02_numeric_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: figures/02_numeric_distributions.png")

    # 3. Boxplots for outlier detection
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()

    for idx, col in enumerate(numeric_cols):
        axes[idx].boxplot(data[col].dropna(), vert=True)
        axes[idx].set_title(f'{col} Boxplot', fontsize=11, fontweight='bold')
        axes[idx].set_ylabel(col, fontsize=10)
        axes[idx].grid(alpha=0.3)

    fig.delaxes(axes[5])
    plt.tight_layout()
    plt.savefig('figures/03_boxplots_outliers.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: figures/03_boxplots_outliers.png")

    # 4. Correlation Heatmap
    numeric_data = data.select_dtypes(include=[np.number])
    correlation_matrix = numeric_data.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('figures/04_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: figures/04_correlation_heatmap.png")

    # 5. Feature vs Target
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Income vs Target
    for status in [0, 1]:
        axes[0, 0].hist(data[data['Loan_Status']==status]['Income'].dropna(),
                       bins=30, alpha=0.6, label=f'Status={status}')
    axes[0, 0].set_title('Income by Loan Status', fontsize=11, fontweight='bold')
    axes[0, 0].set_xlabel('Income', fontsize=10)
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Credit Score vs Target
    for status in [0, 1]:
        axes[0, 1].hist(data[data['Loan_Status']==status]['Credit_Score'].dropna(),
                       bins=30, alpha=0.6, label=f'Status={status}')
    axes[0, 1].set_title('Credit Score by Loan Status', fontsize=11, fontweight='bold')
    axes[0, 1].set_xlabel('Credit Score', fontsize=10)
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Education vs Target
    pd.crosstab(data['Education'], data['Loan_Status'], normalize='index').plot(
        kind='bar', ax=axes[1, 0], color=['#e74c3c', '#2ecc71'])
    axes[1, 0].set_title('Approval Rate by Education', fontsize=11, fontweight='bold')
    axes[1, 0].set_xlabel('Education', fontsize=10)
    axes[1, 0].set_ylabel('Proportion', fontsize=10)
    axes[1, 0].legend(['Rejected', 'Approved'])
    axes[1, 0].tick_params(axis='x', rotation=45)

    # Marriage Status vs Target
    pd.crosstab(data['Married'], data['Loan_Status'], normalize='index').plot(
        kind='bar', ax=axes[1, 1], color=['#e74c3c', '#2ecc71'])
    axes[1, 1].set_title('Approval Rate by Marital Status', fontsize=11, fontweight='bold')
    axes[1, 1].set_xlabel('Marital Status', fontsize=10)
    axes[1, 1].set_ylabel('Proportion', fontsize=10)
    axes[1, 1].legend(['Rejected', 'Approved'])
    axes[1, 1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig('figures/05_feature_vs_target.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: figures/05_feature_vs_target.png")

def create_preprocessing_pipeline(numeric_features, categorical_features):
    """
    Create preprocessing pipeline with ColumnTransformer

    Parameters:
    -----------
    numeric_features : list
        List of numeric feature names
    categorical_features : list
        List of categorical feature names

    Returns:
    --------
    Pipeline : sklearn Pipeline object
    """
    print("\n" + "="*60)
    print("CREATING PREPROCESSING PIPELINE")
    print("="*60)

    # Numeric preprocessing: impute with median, then scale
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical preprocessing: impute with most frequent, then one-hot encode
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    # Combine preprocessing steps
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    print("\nNumeric Features:", numeric_features)
    print("Categorical Features:", categorical_features)
    print("\nNumeric Pipeline: Median Imputation → Standard Scaling")
    print("Categorical Pipeline: Mode Imputation → One-Hot Encoding")

    return preprocessor

def train_logistic_regression(X_train, y_train, preprocessor):
    """
    Train logistic regression model with preprocessing pipeline

    Parameters:
    -----------
    X_train : pd.DataFrame
        Training features
    y_train : pd.Series
        Training target
    preprocessor : ColumnTransformer
        Preprocessing pipeline

    Returns:
    --------
    Pipeline : Trained model pipeline
    """
    print("\n" + "="*60)
    print("TRAINING LOGISTIC REGRESSION MODEL")
    print("="*60)

    # Create full pipeline with preprocessing + model
    model_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000,
            C=1.0,  # Regularization strength (inverse)
            penalty='l2',  # L2 regularization
            solver='lbfgs',  # Optimizer
            class_weight='balanced'  # Handle class imbalance
        ))
    ])

    print("\nHyperparameters:")
    print("  - C (Inverse Regularization): 1.0")
    print("  - Penalty: L2 (Ridge)")
    print("  - Solver: lbfgs")
    print("  - Class Weight: balanced (to handle imbalance)")
    print("  - Max Iterations: 1000")

    # Train the model
    print("\nTraining model...")
    model_pipeline.fit(X_train, y_train)
    print("✓ Model trained successfully!")

    return model_pipeline

def interpret_coefficients(model_pipeline, numeric_features, categorical_features, X_train):
    """
    Extract and interpret model coefficients as odds ratios

    Parameters:
    -----------
    model_pipeline : Pipeline
        Trained model pipeline
    numeric_features : list
        Numeric feature names
    categorical_features : list
        Categorical feature names
    X_train : pd.DataFrame
        Training data (for getting encoded feature names)
    """
    print("\n" + "="*60)
    print("MODEL INTERPRETATION - COEFFICIENTS & ODDS RATIOS")
    print("="*60)

    # Get the trained classifier
    classifier = model_pipeline.named_steps['classifier']
    coefficients = classifier.coef_[0]

    # Get feature names after preprocessing
    preprocessor = model_pipeline.named_steps['preprocessor']

    # Numeric features (scaled)
    num_features = numeric_features.copy()

    # Categorical features (one-hot encoded)
    cat_encoder = preprocessor.named_transformers_['cat'].named_steps['onehot']
    cat_features = cat_encoder.get_feature_names_out(categorical_features)

    # Combine all feature names
    all_features = num_features + list(cat_features)

    # Create DataFrame with coefficients and odds ratios
    coef_df = pd.DataFrame({
        'Feature': all_features,
        'Coefficient': coefficients,
        'Odds_Ratio': np.exp(coefficients)
    })

    # Sort by absolute coefficient value
    coef_df['Abs_Coefficient'] = np.abs(coef_df['Coefficient'])
    coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False)

    print("\nTop 15 Most Important Features:")
    print(coef_df.head(15).to_string(index=False))



    # Example interpretations
    print("\n" + "-"*60)
    print("EXAMPLE INTERPRETATIONS:")
    print("-"*60)

    for idx in range(min(5, len(coef_df))):
        row = coef_df.iloc[idx]
        feature = row['Feature']
        coef = row['Coefficient']
        odds_ratio = row['Odds_Ratio']

        if odds_ratio > 1:
            pct_change = (odds_ratio - 1) * 100
            direction = "INCREASES"
            print(f"\n{idx+1}. {feature}:")
            print(f"   Coefficient: {coef:.4f}")
            print(f"   Odds Ratio: {odds_ratio:.4f}")
            print(f"   → A unit increase in {feature} {direction} the odds")
            print(f"     of loan approval by {pct_change:.2f}%, holding other")
            print(f"     features constant.")
        else:
            pct_change = (1 - odds_ratio) * 100
            direction = "DECREASES"
            print(f"\n{idx+1}. {feature}:")
            print(f"   Coefficient: {coef:.4f}")
            print(f"   Odds Ratio: {odds_ratio:.4f}")
            print(f"   → A unit increase in {feature} {direction} the odds")
            print(f"     of loan approval by {pct_change:.2f}%, holding other")
            print(f"     features constant.")

    # Visualize top coefficients
    fig, ax = plt.subplots(figsize=(10, 8))
    top_features = coef_df.head(15)
    colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in top_features['Coefficient']]
    ax.barh(range(len(top_features)), top_features['Coefficient'], color=colors)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['Feature'])
    ax.set_xlabel('Coefficient Value', fontsize=12)
    ax.set_title('Top 15 Feature Coefficients (Logistic Regression)',
                 fontsize=14, fontweight='bold')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
    ax.grid(alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig('figures/06_feature_coefficients.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: figures/06_feature_coefficients.png")

    return coef_df

def evaluate_model(model_pipeline, X_train, X_test, y_train, y_test, optimal_threshold=0.5):
    """
    Comprehensive model evaluation with metrics and visualizations

    Parameters:
    -----------
    model_pipeline : Pipeline
        Trained model
    X_train, X_test : pd.DataFrame
        Training and test features
    y_train, y_test : pd.Series
        Training and test targets
    optimal_threshold : float
        Decision threshold for classification
    """
    print("\n" + "="*60)
    print("MODEL EVALUATION")
    print("="*60)

    # Get predictions
    y_train_pred = model_pipeline.predict(X_train)
    y_test_pred = model_pipeline.predict(X_test)

    # Get prediction probabilities
    y_train_proba = model_pipeline.predict_proba(X_train)[:, 1]
    y_test_proba = model_pipeline.predict_proba(X_test)[:, 1]

    # Apply optimal threshold if different from 0.5
    if optimal_threshold != 0.5:
        y_test_pred = (y_test_proba >= optimal_threshold).astype(int)

    print("\n" + "-"*60)
    print("TRAINING SET PERFORMANCE")
    print("-"*60)
    print(f"Accuracy:  {accuracy_score(y_train, y_train_pred):.4f}")
    print(f"Precision: {precision_score(y_train, y_train_pred):.4f}")
    print(f"Recall:    {recall_score(y_train, y_train_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_train, y_train_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_train, y_train_proba):.4f}")

    print("\n" + "-"*60)
    print("TEST SET PERFORMANCE")
    print("-"*60)
    print(f"Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_test_pred):.4f}")
    print(f"Recall:    {recall_score(y_test, y_test_pred):.4f}")
    print(f"F1 Score:  {f1_score(y_test, y_test_pred):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_test_proba):.4f}")

    print("\n" + "-"*60)
    print("DETAILED CLASSIFICATION REPORT (Test Set)")
    print("-"*60)
    print(classification_report(y_test, y_test_pred,
                               target_names=['Rejected', 'Approved']))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_test_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Confusion Matrix (counts)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Rejected', 'Approved'],
                yticklabels=['Rejected', 'Approved'])
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=13, fontweight='bold')
    axes[0].set_ylabel('Actual', fontsize=11)
    axes[0].set_xlabel('Predicted', fontsize=11)

    # Confusion Matrix (normalized)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', ax=axes[1],
                xticklabels=['Rejected', 'Approved'],
                yticklabels=['Rejected', 'Approved'])
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=13, fontweight='bold')
    axes[1].set_ylabel('Actual', fontsize=11)
    axes[1].set_xlabel('Predicted', fontsize=11)

    plt.tight_layout()
    plt.savefig('figures/07_confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: figures/07_confusion_matrix.png")

    # ROC Curve
    fpr, tpr, thresholds_roc = roc_curve(y_test, y_test_proba)
    roc_auc = roc_auc_score(y_test, y_test_proba)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(fpr, tpr, color='#3498db', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='#e74c3c', lw=2, linestyle='--', label='Random Classifier')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/08_roc_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: figures/08_roc_curve.png")

    # Precision-Recall Curve
    precision, recall, thresholds_pr = precision_recall_curve(y_test, y_test_proba)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(recall, precision, color='#9b59b6', lw=2, label='Precision-Recall curve')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend(loc="lower left", fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/09_precision_recall_curve.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: figures/09_precision_recall_curve.png")

    return {
        'accuracy': accuracy_score(y_test, y_test_pred),
        'precision': precision_score(y_test, y_test_pred),
        'recall': recall_score(y_test, y_test_pred),
        'f1': f1_score(y_test, y_test_pred),
        'roc_auc': roc_auc,
        'confusion_matrix': cm
    }

def threshold_analysis(model_pipeline, X_test, y_test):
    """
    Analyze impact of different classification thresholds

    Parameters:
    -----------
    model_pipeline : Pipeline
        Trained model
    X_test : pd.DataFrame
        Test features
    y_test : pd.Series
        Test targets

    Returns:
    --------
    float : Recommended optimal threshold
    """
    print("\n" + "="*60)
    print("THRESHOLD ANALYSIS")
    print("="*60)

    # Get prediction probabilities
    y_proba = model_pipeline.predict_proba(X_test)[:, 1]

    # Test different thresholds
    thresholds = np.arange(0.1, 1.0, 0.05)
    metrics = {
        'threshold': [],
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': [],
        'fpr': [],
        'fnr': []
    }

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        metrics['threshold'].append(threshold)
        metrics['accuracy'].append(accuracy_score(y_test, y_pred))
        metrics['precision'].append(precision_score(y_test, y_pred, zero_division=0))
        metrics['recall'].append(recall_score(y_test, y_pred, zero_division=0))
        metrics['f1'].append(f1_score(y_test, y_pred, zero_division=0))
        metrics['fpr'].append(fp / (fp + tn) if (fp + tn) > 0 else 0)
        metrics['fnr'].append(fn / (fn + tp) if (fn + tp) > 0 else 0)

    metrics_df = pd.DataFrame(metrics)

    # Find optimal threshold (maximize F1 score)
    optimal_idx = metrics_df['f1'].idxmax()
    optimal_threshold = metrics_df.loc[optimal_idx, 'threshold']

    print(f"\nOptimal Threshold (Max F1): {optimal_threshold:.2f}")
    print("\nMetrics at different thresholds:")
    print(metrics_df.to_string(index=False))

    # Visualize threshold impact
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # Plot 1: Precision, Recall, F1 vs Threshold
    axes[0, 0].plot(metrics_df['threshold'], metrics_df['precision'],
                    'b-', label='Precision', linewidth=2)
    axes[0, 0].plot(metrics_df['threshold'], metrics_df['recall'],
                    'g-', label='Recall', linewidth=2)
    axes[0, 0].plot(metrics_df['threshold'], metrics_df['f1'],
                    'r-', label='F1 Score', linewidth=2)
    axes[0, 0].axvline(x=optimal_threshold, color='black', linestyle='--',
                       label=f'Optimal ({optimal_threshold:.2f})')
    axes[0, 0].set_xlabel('Threshold', fontsize=11)
    axes[0, 0].set_ylabel('Score', fontsize=11)
    axes[0, 0].set_title('Precision, Recall, F1 vs Threshold',
                         fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Plot 2: FPR and FNR vs Threshold
    axes[0, 1].plot(metrics_df['threshold'], metrics_df['fpr'],
                    'orange', label='False Positive Rate', linewidth=2)
    axes[0, 1].plot(metrics_df['threshold'], metrics_df['fnr'],
                    'purple', label='False Negative Rate', linewidth=2)
    axes[0, 1].axvline(x=optimal_threshold, color='black', linestyle='--',
                       label=f'Optimal ({optimal_threshold:.2f})')
    axes[0, 1].set_xlabel('Threshold', fontsize=11)
    axes[0, 1].set_ylabel('Error Rate', fontsize=11)
    axes[0, 1].set_title('Error Rates vs Threshold', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # Plot 3: Accuracy vs Threshold
    axes[1, 0].plot(metrics_df['threshold'], metrics_df['accuracy'],
                    'teal', linewidth=2)
    axes[1, 0].axvline(x=optimal_threshold, color='black', linestyle='--',
                       label=f'Optimal ({optimal_threshold:.2f})')
    axes[1, 0].set_xlabel('Threshold', fontsize=11)
    axes[1, 0].set_ylabel('Accuracy', fontsize=11)
    axes[1, 0].set_title('Accuracy vs Threshold', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    # Plot 4: Trade-off visualization
    axes[1, 1].scatter(metrics_df['fpr'], metrics_df['recall'],
                      c=metrics_df['threshold'], cmap='viridis', s=50)
    optimal_row = metrics_df[metrics_df['threshold'] == optimal_threshold].iloc[0]
    axes[1, 1].scatter(optimal_row['fpr'], optimal_row['recall'],
                      color='red', s=200, marker='*',
                      label=f'Optimal ({optimal_threshold:.2f})', zorder=5)
    axes[1, 1].set_xlabel('False Positive Rate', fontsize=11)
    axes[1, 1].set_ylabel('Recall (True Positive Rate)', fontsize=11)
    axes[1, 1].set_title('FPR vs Recall Trade-off', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    cbar = plt.colorbar(axes[1, 1].collections[0], ax=axes[1, 1])
    cbar.set_label('Threshold', fontsize=10)

    plt.tight_layout()
    plt.savefig('figures/10_threshold_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("\n✓ Saved: figures/10_threshold_analysis.png")

    print("\n" + "-"*60)
    print("THRESHOLD RECOMMENDATION FOR FINTECH CONTEXT")
    print("-"*60)
    print(f"Recommended Threshold: {optimal_threshold:.2f}")

    return optimal_threshold

def main():
    """
    Main execution function
    """
    print("="*60)
    print("CREDIT APPROVAL PREDICTION WITH LOGISTIC REGRESSION")
    print("="*60)

    # Step 1: Generate synthetic dataset
    data = generate_synthetic_credit_data(n_samples=5000)

    # Step 2: Perform EDA
    perform_eda(data)

    # Step 3: Prepare features and target
    print("\n" + "="*60)
    print("PREPARING DATA FOR MODELING")
    print("="*60)

    # Separate features and target
    X = data.drop('Loan_Status', axis=1)
    y = data['Loan_Status']

    # Define feature types
    numeric_features = ['Age', 'Income', 'Credit_Score', 'Loan_Amount',
                       'Monthly_CC_Usage', 'Experience', 'Num_Credit_Card',
                       'Dependents', 'Personal_Loan', 'Securities_Account']

    categorical_features = ['Education', 'Married', 'Self_Employed']

    print(f"\nFeatures: {X.shape[1]}")
    print(f"Numeric: {len(numeric_features)}")
    print(f"Categorical: {len(categorical_features)}")

    # Step 4: Train-test split with stratification
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Train approval rate: {y_train.mean():.2%}")
    print(f"Test approval rate: {y_test.mean():.2%}")

    # Step 5: Create preprocessing pipeline
    preprocessor = create_preprocessing_pipeline(numeric_features, categorical_features)

    # Step 6: Train model
    model_pipeline = train_logistic_regression(X_train, y_train, preprocessor)

    # Step 7: Interpret coefficients
    coef_df = interpret_coefficients(model_pipeline, numeric_features,
                                    categorical_features, X_train)

    # Step 8: Threshold analysis
    optimal_threshold = threshold_analysis(model_pipeline, X_test, y_test)

    # Step 9: Evaluate model with optimal threshold
    metrics = evaluate_model(model_pipeline, X_train, X_test, y_train, y_test,
                           optimal_threshold=optimal_threshold)

    # Step 10: Summary
    print("\n" + "="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"\nDataset: Synthetic credit application data (5000 samples)")
    print(f"Model: Logistic Regression with L2 regularization")
    print(f"Features: {len(numeric_features)} numeric, {len(categorical_features)} categorical")
    print(f"\nTest Set Performance:")
    print(f"  - Accuracy:  {metrics['accuracy']:.4f}")
    print(f"  - Precision: {metrics['precision']:.4f}")
    print(f"  - Recall:    {metrics['recall']:.4f}")
    print(f"  - F1 Score:  {metrics['f1']:.4f}")
    print(f"  - ROC-AUC:   {metrics['roc_auc']:.4f}")
    print(f"\nOptimal Threshold: {optimal_threshold:.2f}")
    print(f"\nAll visualizations saved in 'figures/' directory")


if __name__ == "__main__":
    main()

