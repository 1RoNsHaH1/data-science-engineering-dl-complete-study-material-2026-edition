# 📖 Machine Learning
# COMPLETE CHEAT SHEET HANDBOOK (2026 Edition)

---

# 🔤 PART 1 — CORE NOTATION

| Symbol | Meaning |
|--------|---------|
| X | Feature matrix (n samples × p features) |
| y | Target vector |
| ŷ | Predicted value |
| θ, w | Model parameters/weights |
| b | Bias/intercept |
| n | Number of samples |
| p | Number of features |
| J(θ) | Cost/loss function |
| α | Learning rate |
| λ | Regularization strength |
| ε | Error term |

---

# 📈 PART 2 — REGRESSION FORMULAS

## 2.1 Linear Regression
$$\hat{y} = \beta_0 + \beta_1x_1 + ... + \beta_px_p = X\beta$$

**Normal equation:** $\beta = (X^TX)^{-1}X^Ty$

**Cost (MSE):** $J(\beta) = \frac{1}{n}\sum_{i=1}^n(y_i - \hat{y}_i)^2$

## 2.2 Regularization
| Type | Penalty Added to Cost | Effect |
|------|------------------------|--------|
| Ridge (L2) | $\lambda\sum\beta_j^2$ | Shrinks coefficients toward 0, never exactly 0 |
| Lasso (L1) | $\lambda\sum\|\beta_j\|$ | Can zero out coefficients (feature selection) |
| Elastic Net | Mix of L1+L2 | Balances both |

## 2.3 Logistic Regression
$$P(y=1|x) = \sigma(X\beta) = \frac{1}{1+e^{-X\beta}}$$
**Cost (Log Loss):** $J = -\frac{1}{n}\sum[y_i\log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)]$

---

# 🎯 PART 3 — EVALUATION METRICS REFERENCE

## 3.1 Regression Metrics
| Metric | Formula | Notes |
|--------|---------|-------|
| MAE | $\frac{1}{n}\sum\|y_i-\hat{y}_i\|$ | Robust to outliers |
| MSE | $\frac{1}{n}\sum(y_i-\hat{y}_i)^2$ | Penalizes large errors more |
| RMSE | $\sqrt{MSE}$ | Same units as target |
| R² | $1-\frac{SS_{res}}{SS_{tot}}$ | % variance explained |

## 3.2 Classification Metrics
| Metric | Formula |
|--------|---------|
| Accuracy | $(TP+TN)/(TP+TN+FP+FN)$ |
| Precision | $TP/(TP+FP)$ |
| Recall (Sensitivity) | $TP/(TP+FN)$ |
| F1 Score | $2 \times \frac{Precision \times Recall}{Precision+Recall}$ |
| Specificity | $TN/(TN+FP)$ |

## 3.3 Confusion Matrix
```
                Predicted +   Predicted -
Actual +           TP            FN
Actual -           FP            TN
```

## 3.4 Metric Selection Guide
| Scenario | Prioritize |
|----------|-------------|
| Balanced classes, general purpose | Accuracy |
| False positives costly (spam→inbox) | Precision |
| False negatives costly (cancer missed) | Recall |
| Need balance of both | F1 |
| Imbalanced classes, ranking quality | ROC-AUC / PR-AUC |

---

# 🌳 PART 4 — ALGORITHM QUICK REFERENCE

| Algorithm | Type | Key Hyperparameters | Splitting/Distance Metric |
|-----------|------|------------------------|------------------------------|
| Linear Regression | Regression | — | — |
| Logistic Regression | Classification | C (inverse reg. strength) | — |
| KNN | Both | k, distance metric | Euclidean/Manhattan |
| Decision Tree | Both | max_depth, min_samples_split | Gini / Entropy |
| Random Forest | Both | n_estimators, max_depth | Gini/Entropy + bagging |
| XGBoost/LightGBM | Both | learning_rate, n_estimators, max_depth | Gradient boosting |
| SVM | Both | C, kernel, gamma | Margin maximization |
| K-Means | Clustering | k (n_clusters) | Euclidean, centroid-based |
| DBSCAN | Clustering | eps, min_samples | Density-based |

## 4.1 Decision Tree Splitting Criteria
**Gini Impurity:** $Gini = 1 - \sum_{i=1}^c p_i^2$
**Entropy:** $H = -\sum_{i=1}^c p_i\log_2(p_i)$
**Information Gain:** $IG = H(parent) - \sum\frac{n_{child}}{n_{parent}}H(child)$

## 4.2 Distance Metrics
| Metric | Formula |
|--------|---------|
| Euclidean | $\sqrt{\sum(x_i-y_i)^2}$ |
| Manhattan | $\sum\|x_i-y_i\|$ |
| Cosine Similarity | $\frac{A \cdot B}{\|A\|\|B\|}$ |

---

# ⚖️ PART 5 — BIAS-VARIANCE & MODEL SELECTION

| Symptom | Diagnosis | Fix |
|---------|-----------|-----|
| High train error, high test error | Underfitting (high bias) | More features, less regularization, more complex model |
| Low train error, high test error | Overfitting (high variance) | More data, regularization, simpler model, ensemble |
| Low train error, low test error | Good fit | Ship it |

**Total Error = Bias² + Variance + Irreducible Error**

---

# 🔀 PART 6 — TRAIN/TEST/CV WORKFLOW

```
1. Train/Test Split (typically 80/20 or 70/30)
2. K-Fold Cross-Validation on TRAINING data only (typically k=5 or 10)
3. Hyperparameter tuning via GridSearchCV / RandomizedSearchCV
4. Final evaluation on HELD-OUT test set (touched ONCE)
```

---

# 🌲 PART 7 — ENSEMBLE METHODS

| Method | Mechanism | Reduces |
|--------|-----------|---------|
| Bagging (Random Forest) | Train on bootstrap samples, average/vote | Variance |
| Boosting (XGBoost, AdaBoost) | Sequential, each model fixes previous errors | Bias |
| Stacking | Meta-model learns from base model predictions | Both |

---

# 📊 PART 8 — QUICK DECISION GUIDE

```
Need interpretability?        → Linear/Logistic Regression, single Decision Tree
Need best raw performance?      → XGBoost/LightGBM (tabular data)
Small dataset?                    → Simpler models (avoid deep learning/complex ensembles)
Imbalanced classes?                 → Class weights, SMOTE, F1/PR-AUC not accuracy
Need probability outputs?             → Logistic Regression, calibrated classifiers
Categorical-heavy features?             → Tree-based models (handle natively)
```

---

*Reference this alongside ML Course Parts 0-11 for full explanations.*
