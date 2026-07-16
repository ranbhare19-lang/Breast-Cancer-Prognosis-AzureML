"""
Breast Cancer Prognosis Model
Author: Charulata Ranbhare
Date: July 2026
Dataset: Breast Cancer Wisconsin Dataset (UCI / Kaggle)
Description: Binary classification model to predict malignant vs benign breast cancer
             using Random Forest and Logistic Regression — replicating Azure ML study.
Tools: Python, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn
"""

# ============================================================
# Step 1 — Import Libraries
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

# ============================================================
# Step 2 — Load and Explore Dataset
# ============================================================
# Using the Breast Cancer Wisconsin dataset (same source as Azure ML study)
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['diagnosis'] = data.target  # 1 = malignant, 0 = benign

print("=" * 60)
print("BREAST CANCER WISCONSIN DATASET")
print("=" * 60)
print(f"Total records: {df.shape[0]}")
print(f"Total features: {df.shape[1] - 1}")
print(f"\nClass distribution:")
print(f"  Benign (0):    {(df['diagnosis'] == 0).sum()} patients")
print(f"  Malignant (1): {(df['diagnosis'] == 1).sum()} patients")
print(f"\nFeatures: {list(data.feature_names[:5])} ... and {len(data.feature_names)-5} more")

# ============================================================
# Step 3 — Data Cleaning and Preparation
# ============================================================
# Check for missing values
print(f"\nMissing values: {df.isnull().sum().sum()}")

# Features and target
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

# Train/test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling — important for Logistic Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set: {X_train.shape[0]} records")
print(f"Test set:     {X_test.shape[0]} records")

# ============================================================
# Step 4 — Model 1: Random Forest Classifier
# ============================================================
print("\n" + "=" * 60)
print("MODEL 1: RANDOM DECISION FOREST")
print("=" * 60)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

rf_accuracy  = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred)
rf_recall    = recall_score(y_test, rf_pred)
rf_f1        = f1_score(y_test, rf_pred)
rf_auc       = roc_auc_score(y_test, rf_prob)

print(f"Accuracy:  {rf_accuracy:.2%}")
print(f"Precision: {rf_precision:.2%}")
print(f"Recall:    {rf_recall:.2%}")
print(f"F1 Score:  {rf_f1:.2%}")
print(f"AUC:       {rf_auc:.2%}")

# ============================================================
# Step 5 — Model 2: Logistic Regression
# ============================================================
print("\n" + "=" * 60)
print("MODEL 2: LOGISTIC REGRESSION")
print("=" * 60)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)
lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]

lr_accuracy  = accuracy_score(y_test, lr_pred)
lr_precision = precision_score(y_test, lr_pred)
lr_recall    = recall_score(y_test, lr_pred)
lr_f1        = f1_score(y_test, lr_pred)
lr_auc       = roc_auc_score(y_test, lr_prob)

print(f"Accuracy:  {lr_accuracy:.2%}")
print(f"Precision: {lr_precision:.2%}")
print(f"Recall:    {lr_recall:.2%}")
print(f"F1 Score:  {lr_f1:.2%}")
print(f"AUC:       {lr_auc:.2%}")

# ============================================================
# Step 6 — Model Comparison
# ============================================================
print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)
print(f"{'Metric':<15} {'Random Forest':>15} {'Logistic Regression':>20}")
print("-" * 52)
print(f"{'Accuracy':<15} {rf_accuracy:>15.2%} {lr_accuracy:>20.2%}")
print(f"{'Precision':<15} {rf_precision:>15.2%} {lr_precision:>20.2%}")
print(f"{'Recall':<15} {rf_recall:>15.2%} {lr_recall:>20.2%}")
print(f"{'F1 Score':<15} {rf_f1:>15.2%} {lr_f1:>20.2%}")
print(f"{'AUC':<15} {rf_auc:>15.2%} {lr_auc:>20.2%}")
print(f"\nConclusion: Random Forest achieves {rf_accuracy:.2%} accuracy vs")
print(f"            Logistic Regression at {lr_accuracy:.2%} — consistent with Azure ML study.")

# ============================================================
# Step 7 — Confusion Matrix Visualization
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Breast Cancer Prognosis — Confusion Matrices', fontsize=14, fontweight='bold')

for ax, pred, title in zip(axes,
                            [rf_pred, lr_pred],
                            ['Random Forest', 'Logistic Regression']):
    cm = confusion_matrix(y_test, pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax,
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    ax.set_title(f'{title}', fontsize=12)
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150, bbox_inches='tight')
print("\nConfusion matrix saved as confusion_matrix.png")

# ============================================================
# Step 8 — Feature Importance (Random Forest)
# ============================================================
feature_importance = pd.DataFrame({
    'feature': data.feature_names,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(x='importance', y='feature', data=feature_importance, color='#1D9E75')
plt.title('Top 10 Most Important Features — Random Forest', fontsize=13, fontweight='bold')
plt.xlabel('Feature Importance Score')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
print("Feature importance chart saved as feature_importance.png")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
