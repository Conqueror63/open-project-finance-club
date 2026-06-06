yuvraj 24124046
# Yield Curve Prediction Using the CIR Model

## Overview

This project reconstructs the U.S. Treasury yield curve using only the observed **3-Month zero-coupon yield** as input. The primary model is the **Cox-Ingersoll-Ross (CIR)** short-rate framework, calibrated on historical market data and evaluated against machine learning benchmarks.

---

## Project Structure

```
├── yield_curve_prediction_restyled.ipynb   # Main notebook
├── train_data.csv                          # Training data (May 2016 – Apr 2024)
├── test_data.csv                           # Full test set (all maturities)
└── test_data_3M.csv                        # Test set (3M yield only, model input)
```

## Problem Statement

Given only the **3-Month Treasury yield** on any trading day, reconstruct the full yield curve across maturities: **3M, 6M, 9M, 1Y, and 2Y**.

## Methodology

### 1. CIR Short-Rate Model

The CIR stochastic differential equation is:

```
dr_t = κ(θ − r_t)dt + σ√r_t dW_t
```

| Parameter | Meaning |
|-----------|---------|
| κ (Kappa) | Mean-reversion speed |
| θ (Theta) | Long-run equilibrium rate |
| σ (Sigma) | Volatility coefficient |

Parameters were calibrated by minimizing MSE between observed and model-generated yield curves on the **training set only**. Calibrated values:

- κ = 0.00119
- θ = 4.851
- σ = 0.626

Bond prices and yields across maturities are derived analytically using the CIR affine term structure (A(τ) and B(τ) functions).

### 2. PCA Factor Analysis

PCA was applied to identify latent yield curve drivers:

- **PC1 (Level Factor):** Explains the dominant share of variance; uniform loadings across maturities.
- **PC2 (Slope Factor):** Explains residual cross-maturity variation; opposite signs at short vs. long end.

A two-factor PCA reconstruction achieves **R² = 0.9994** on training data, confirming the yield curve is a compact Level–Slope system.

A polynomial regression extension was tested to infer both PCA factors from the 3M yield alone, achieving an out-of-sample R² of **0.7855**.

### 3. Machine Learning Benchmarks

Six models were evaluated using only the 3M yield as input:

| Model | Best R² |
|-------|---------|
| Ridge Regression | **0.9462** |
| ElasticNet | 0.8914 |
| Lasso | 0.8895 |
| Gradient Boosting | 0.8020 |
| XGBoost | 0.8010 |
| KNN | 0.3779 |

---

## Results Summary

| Approach | Out-of-Sample R² |
|----------|-----------------|
| CIR Model | **0.8945** |
| PCA Extension | 0.7855 |
| Ridge Regression (best ML) | **0.9462** |

The CIR model achieved strong out-of-sample performance, comfortably exceeding the target threshold. Ridge Regression produced the highest overall R², demonstrating that the short-to-long yield relationship is largely linear over the evaluation period.

---

## Key Findings

- A single dominant **Level Factor** drives most yield curve movements; a **Slope Factor** accounts for the remaining cross-maturity variation.
- The standard single-factor CIR model captures level dynamics well but struggles at longer maturities where slope effects dominate.
- Simple regularized linear models (Ridge, ElasticNet, Lasso) outperformed complex nonlinear methods, suggesting a predominantly linear short-to-long rate relationship.
- Recovering slope information from the 3M yield alone remains the core limitation of all single-input approaches.

---

## Dependencies

```
pandas
numpy
scipy
scikit-learn
xgboost
matplotlib
```

Install with:

```bash
pip install pandas numpy scipy scikit-learn xgboost matplotlib
```

> **Note:** The notebook was developed on **Google Colab** and reads data from Google Drive. Update file paths if running locally.

---

## Potential Extensions

- Multi-factor CIR or Hull-White models
- Kalman Filter-based latent state estimation
- Regime-switching interest rate dynamics
- Nelson-Siegel parametric curve fitting
- Two-factor extensions to explicitly model slope movements

---

## Usage

1. Mount Google Drive and update the CSV paths in the first cell.
2. Run all cells in order. Parameter calibration cells are commented out (they take ~10 minutes); pre-computed optimal values are used directly.
3. Evaluation metrics and plots are generated automatically for both training and test sets.
```