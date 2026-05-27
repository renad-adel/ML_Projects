# FIFA Player Scouting System — ML Assignments 2 & 3

A unified machine learning system that predicts FIFA player market value (regression) and classifies players into performance tiers (classification) using a full pipeline from EDA to advanced ensemble methods.

---

## Overview

**Assignment 2** covers EDA, preprocessing, polynomial regression, logistic regression, and Naïve Bayes.
**Assignment 3** extends the work with KNN, SVM, Random Forest, hyperparameter tuning via GridSearchCV, ensemble methods, stability assessment, and a unified inference pipeline.

- **Dataset:** FIFA.csv — 19,667 players, 9 columns
- **Regression target:** Player market value (Value Per M$)
- **Classification target:** Performance tier — Low / Mid / High / Elite

---

## Assignment 2

### Task 1 — EDA
- Analyzed player distributions across positions, ratings, and market values
- Found most player values below $2M; elite players reach up to $190.5M
- Identified Overall_Rating as the strongest predictor of market value

### Task 2 — Preprocessing
- Train/test split (80/20) before preprocessing to prevent data leakage
- Median imputation for numerical features, mode for categorical
- One-Hot Encoding for Country and Position
- StandardScaler for numerical features

### Task 3 — Classification Target
- 4 tiers defined using quartile boundaries for balanced class distribution

### Task 4 — Polynomial Regression
- Tested degrees 1–5 with cross-validation
- Best model: Polynomial degree 4 + Ridge Regression — R² = 0.80

### Task 5 — Logistic Regression
- Accuracy = 80% (F1-macro = 0.80)
- Near-zero confusion between extreme classes (Elite vs Low)
- Optimal C = 1.4384

### Task 6 — Naïve Bayes
- Compared GaussianNB, BernoulliNB, ComplementNB
- GaussianNB selected as most appropriate for continuous features

### Task 7 — Cross-Validation Evaluation
- All models evaluated with K-Fold cross-validation for robust performance estimates

---

## Assignment 3

### Task 1 — Advanced Model Selection
Three models selected based on dataset characteristics (non-linearity, mixed features):

| Model | CV R² (Regression) | CV Accuracy (Classification) |
|---|---|---|
| KNN | 0.9246 | 88.62% |
| SVM (RBF) | 0.9696 | 93.16% |
| Random Forest | 0.9689 | 81.51% |

### Task 2 — Hyperparameter Tuning (GridSearchCV)
All models tuned via GridSearchCV with 5-fold cross-validation.

### Task 3 — Ensemble Methods & Stability Assessment

| Ensemble | CV R² (Regression) | CV Accuracy (Classification) |
|---|---|---|
| Voting | 0.9691 | 90.72% |
| Stacking | **0.9742** | 93.25% |
| Gradient Boosting | 0.9706 | **93.82%** |

All models assessed for stability: std < 0.01 → STABLE ✓

### Unified Inference Pipeline
A `scout_player()` function combines the best regression and classification ensembles:
- Input: raw player features
- Output: predicted market value + predicted performance tier

---

## Tools & Technologies

- **Language:** Python
- **Libraries:** Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, SciPy
- **Environment:** Jupyter Notebook / Google Colab

---

## Project Structure

```
FIFA-Scouting-System/
├── Fifa.csv                  # Dataset (19,667 players)
├── ML_Assignment.ipynb       # Full pipeline (Assignments 2 & 3)
├── results.json              # Best hyperparameters & CV stability scores
└── README.md
```

---

## Team

Developed as part of the Machine Learning curriculum at the Faculty of Computers and Data Science, Alexandria University (2025–2026).
