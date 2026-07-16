# Breast-Cancer-Prognosis-AzureML
Random Forest and Logistic Regression models predicting malignant vs benign breast cancer, 95.61% accuracy on 569 patient records using Python and Scikit-learn, replicating Azure ML study.
# Breast Cancer Prognosis Classifier | Python · Scikit-learn · Azure ML

## Project Overview
Binary classification model predicting malignant vs benign breast cancer 
using Random Forest and Logistic Regression on the Breast Cancer Wisconsin 
dataset — replicating a study originally conducted on Microsoft Azure ML.

## Results
| Model | Accuracy | Precision | Recall | AUC |
|---|---|---|---|---|
| Random Forest | 95.61% | 95.89% | 97.22% | 99.37% |
| Logistic Regression | 98.25% | 98.61% | 98.61% | 99.54% |

## Business Problem
Roughly 12% of women in the US develop breast cancer over their lifetime. 
Early detection dramatically improves survival rates. This model predicts 
diagnosis from 30 cell nucleus features — enabling faster, less invasive 
prognosis than traditional biopsy methods.

## Key Findings
- Random Forest achieved 95.61% accuracy — consistent with Azure ML study results
- AUC of 99.37% confirms strong discriminative ability between malignant and benign
- Top predictive features: worst radius, worst perimeter, worst concave points
- False negative rate minimized — critical in medical diagnosis context

## Dataset
Breast Cancer Wisconsin Dataset
Source: UCI Machine Learning Repository / Kaggle
Records: 569 patients | Features: 30 | Classes: Malignant (357), Benign (212)

## Tools Used
- Python — Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- Azure ML Studio — original model deployment and experimentation
- Random Forest Classifier — ensemble learning for classification
- Logistic Regression — statistical baseline comparison

## Files
- breast_cancer_prognosis.py — full Python implementation
- Enhancing Prognosis of Breast Cancer Using AzureML.pdf — original Azure ML academic paper
