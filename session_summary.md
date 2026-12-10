# Caracol Diet History Analysis — Session Summary

**Date:** December 2026  
**Project:** `/home/fourthelement/Archy 459/caracol-diet-history-analysis`

---

## Overview

This project uses stable isotope data (δ¹³C, δ¹⁵N) from human burials at Caracol, Belize to classify burial context (Residential vs. Monumental) via regularized logistic regression.

---

## Data

- **Source:** `data/cambio_humans_v.-1.3.xlsx` (rows 918–1002)
- **Sample:** 84 individuals (60 Residential, 24 Monumental)
- **Predictors:** δ¹³C (‰), δ¹⁵N (‰)
- **Outcome:** Burial Context (Residential / Monumental)

---

## Figures Generated

| File | Description |
|------|-------------|
| `output/isotope_distributions.png` | Boxplots + jitter of δ¹³C and δ¹⁵N by context (exploratory) |
| `output/tuning_curve.png` | Hyperparameter tuning: ROC AUC across penalty × mixture grid |
| `output/roc_curve.png` | ROC curve on held-out test set |
| `output/decision_boundary.png` | Predicted probability surface P(Monumental \| δ¹³C, δ¹⁵N) with data overlay |

---

## Model & Results

### Workflow (from `caracol_logistic_regression.R`)
1. Train/validation/test split: 60% / 15% / 25% (stratified)
2. Model: `logistic_reg(penalty = tune(), mixture = tune())` via `glmnet`
3. Recipe: normalize predictors, remove zero-variance
4. Tuning: 10×10 grid (penalty 10⁻⁴–10⁰, mixture 0–1) on validation set (n=11)
5. Best params: penalty = 0.359, mixture = 0.556
6. Final fit on train+val (n=61), evaluate on test (n=23)

### Test Set Performance

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Accuracy** | 0.696 | Below baseline |
| **ROC AUC** | **0.500** | **Random guessing — no signal** |
| **Kappa** | 0.000 | No agreement beyond chance |
| **Log Loss** | 0.988 | Poor calibration |

**Confusion Matrix:**
```
             Truth
Prediction    Residential  Monumental
  Residential          16           7
  Monumental            0           0
```
→ All 23 test cases predicted as "Residential" (majority class)

### Baseline
- Majority-class accuracy: **0.714** (60/84 Residential)
- Model accuracy: **0.696** → **worse than guessing**

---

## Diagnosis

**The model failed due to:**

1. **Validation set too small (n=11)** — Unreliable hyperparameter selection
2. **Over-regularization** — Selected penalty (0.359) shrunk coefficients to ~zero
3. **Model predicts prior probability (~0.28) for all cases** → rounds to majority class
4. **Possible lack of signal** — Isotopes may not distinguish these contexts at Caracol

---

## Decision Boundary Figure

The `decision_boundary.png` shows a probability surface, but **it is essentially flat** — the model outputs ~0.28 P(Monumental) everywhere. The apparent "boundary" is an artifact of the contour plotting; there is no meaningful separation.

---

## Recommendations

1. **Drop regularization** — Fit standard logistic regression to check for any signal
2. **Use cross-validation** — Replace single validation set with 5- or 10-fold CV
3. **Inspect raw separation** — Plot δ¹³C vs δ¹⁵N colored by context; assess overlap
4. **Consider additional predictors** — Other isotopes, contextual variables, or spatial data
5. **Re-evaluate research question** — If isotopes don't distinguish contexts, the dietary hypothesis may not hold for this site/sample

---

## Files in Output

```
output/
├── caracol_logistic_model.rds      # Fitted model (over-regularized)
├── decision_boundary.png           # Probability surface (flat)
├── isotope_distributions.png       # Exploratory boxplots
├── roc_curve.png                   # ROC curve (AUC = 0.50)
├── test_predictions.csv            # Predictions on test set
└── tuning_curve.png                # Hyperparameter tuning results
```

---

## Next Steps

Run an unregularized logistic regression to establish baseline discriminative ability:

```r
# Quick check
lr_mod_simple <- logistic_reg() %>% 
  set_engine("glmnet") %>% 
  set_mode("classification")

lr_recipe <- recipe(Context ~ `δ13C` + `δ15N`, data = caracol_data) %>%
  step_normalize(all_predictors())

workflow() %>%
  add_model(lr_mod_simple) %>%
  add_recipe(lr_recipe) %>%
  fit_resamples(vfold_cv(caracol_data, v = 5, strata = Context)) %>%
  collect_metrics()
```

If AUC remains ~0.5, the isotope variables lack predictive power for this classification task.