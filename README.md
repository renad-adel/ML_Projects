# Car Price Prediction & Classification — ML Assignment

A full machine learning pipeline that predicts car prices (regression) and classifies them into price tiers (classification) using KNN, SVM, Random Forest, and ensemble methods.

---

## Overview

This project builds a unified car scouting system that:
- **Predicts** the exact price of a car using regression models
- **Classifies** cars into price tiers (Cheap / Moderate / Expensive) using classification models
- **Compares** baseline models against advanced ensemble methods

---

## Tasks

### Task 1 — EDA & Preprocessing
- Exploratory Data Analysis on a real-world car price dataset
- Feature engineering: converted `year` → `car_age`
- Missing value imputation (median for numerical, mode for categorical)
- Outlier handling via log transformation on target variable
- One-Hot Encoding for categorical features
- StandardScaler for numerical features

### Task 2 — Model Training & Hyperparameter Tuning
Three models trained and tuned via GridSearchCV for both regression and classification:

| Model | Best Regression R² | Best Classification Accuracy |
|---|---|---|
| KNN | 0.9246 | 88.62% |
| SVM (RBF) | 0.9696 | 93.16% |
| Random Forest | 0.9689 | 81.51% |

### Task 3 — Ensemble Methods & Stability Assessment
Three ensemble strategies built on top of the tuned base models:

| Ensemble | CV R² (Regression) | CV Accuracy (Classification) |
|---|---|---|
| Voting | 0.9691 | 90.72% |
| Stacking | **0.9742** | 93.25% |
| Gradient Boosting | 0.9706 | **93.82%** |

**Best models:** Stacking Regressor (R² = 0.9742) and Gradient Boosting Classifier (Accuracy = 93.82%)

All ensemble models assessed for stability using 5-fold cross-validation (std < 0.01 = STABLE).

---

## Unified Inference Pipeline

A `scout_car()` function combines both the best regression and classification ensembles into a single prediction call:
- Input: raw car features
- Output: predicted price + predicted price tier

---

## Tools & Technologies

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
- **Environment:** Jupyter Notebook / Google Colab

---

## Project Structure

```
Car-Price-Prediction/
├── car_price.csv               # Dataset
├── ML_Assignment.ipynb         # Full pipeline notebook
├── results.json                # Best hyperparameters & CV stability scores
└── README.md
```

---

## Team

Developed as part of the Machine Learning curriculum at the Faculty of Computers and Data Science, Alexandria University (2025–2026).
