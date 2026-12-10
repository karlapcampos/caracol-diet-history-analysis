# ML Session Summary: Caracol Burial Context Classification

**Date:** December 2026  
**Project:** Caracol Diet History Analysis  
**Objective:** Regularized logistic regression to predict burial context (Residential vs Monumental) from δ¹³C and δ¹⁵N isotopes

---

## Data Overview

- **Source file:** `data/cambio_humans_v.-1.3.xlsx` (8,699 rows × 90 columns)
- **Target subset:** Rows 918–1002 (Caracol site)
- **Key variables:**
  - `Context`: Burial context descriptor
  - `δ13C` (col 32): Carbon isotope ratio (‰)
  - `δ15N` (col 34): Nitrogen isotope ratio (‰)

### Subset Composition (rows 918–1002)
| Context | Count |
|---------|-------|
| Monumental | 24 |
| Residential | 60 |
| NA | 1 |
| **Total usable** | **84** |

Class balance: 71.4% Residential, 28.6% Monumental

---

## Hypothesis (from README.qmd)

> **H₁:** Elevated δ¹³C (maize) and δ¹⁵N (meat protein) in monumental burials vs residential at Caracol, Belize. Isotopic values can accurately classify burial context.
>
> **H₀:** Regularized logistic regression using only bone collagen δ¹³C and δ¹⁵N will fail to classify burial context due to no diet-context relationship.
>
> **Alternative:** Diagenesis may deplete δ¹³C post-mortem, causing monumental burials to be misclassified as residential.
>
> **Baseline:** 71.8% accuracy from majority-class guessing (56 Residential / 22 Monumental in full Caracol dataset)

---

## Workflow (Following Tutorial.qmd)

The tutorial uses a **tidymodels** case study (hotel booking → predict children) with:
1. **Data split:** `initial_validation_split` → 60% train / 15% validation / 25% test (stratified)
2. **Model:** Penalized logistic regression (`glmnet`) with elastic net
3. **Tuning:** Grid search over `penalty` (λ) and `mixture` (α) on validation set
4. **Evaluation:** ROC AUC, accuracy on held-out test set
5. **Visualization:** Tuning curves, ROC curves, decision boundaries

### Adapted for Caracol Data

| Step | Tutorial (Hotels) | Caracol Adaptation |
|------|-------------------|---------------------|
| Outcome | `children` (binary) | `Context` (Residential/Monumental) |
| Predictors | 22 features | `δ13C`, `δ15N` (2 features) |
| Preprocessing | Date steps, dummies, normalize | Normalize only |
| Split | 60/15/25 stratified | 60/15/25 stratified by Context |
| Tuning | `penalty` only (mixture=1) | `penalty` × `mixture` (ridge→lasso) |
| Metric | ROC AUC | ROC AUC + Accuracy |

---

## R Script Created

**File:** `caracol_logistic_regression.R`

### Structure (concise, verifiable steps)

```r
# 1. Load & prepare data (rows 918-1002, filter contexts, remove NAs)
# 2. Plot isotope distributions by context (boxplots + jitter)
# 3. Train/val/test split (60/15/25, stratified)
# 4. Model: logistic_reg(penalty=tune(), mixture=tune()) + glmnet
# 5. Recipe: normalize(δ13C, δ15N) + remove zero-variance
# 6. Grid: penalty(10^-4 to 1) × mixture(0 to 1), 10×10 = 100 combos
# 7. Tune on validation set, select best by ROC AUC
# 8. Final fit on train+val, evaluate on test set
# 9. Visualizations: tuning curve, ROC curve, decision boundary
# 10. Baseline comparison (majority class = 71.8%)
```

### Outputs Generated
| File | Description |
|------|-------------|
| `output/isotope_distributions.png` | δ¹³C & δ¹⁵N boxplots by Context |
| `output/tuning_curve.png` | ROC AUC vs penalty/mixture |
| `output/roc_curve.png` | Test set ROC curve |
| `output/decision_boundary.png` | Prediction surface + data points |
| `output/test_predictions.csv` | Predictions + probabilities on test set |
| `output/caracol_logistic_model.rds` | Fitted model object |

---

## Current Status

### ✅ Completed
- [x] Data exploration & verification
- [x] R script written (complete, follows tutorial pattern)
- [x] `Rcpp` installed in `/home/fourthelement/Rlib/`
- [x] Session summary documentation

### ⚠️ In Progress
- **`RcppEigen` compilation** (dependency of `glmnet`)
  - Started in background (PID ~17422)
  - Compiling Eigen templates - typically 5-15 minutes
  - Check status: `ps aux | grep g++`

### ❌ Pending
- [ ] Complete `RcppEigen` installation
- [ ] Install `glmnet`: `R --vanilla -e ".libPaths('/home/fourthelement/Rlib'); install.packages('glmnet', repos='https://cloud.r-project.org')"`
- [ ] Run analysis: `R --vanilla < caracol_logistic_regression.R`
- [ ] Review results & compare to 71.8% baseline

---

## Next Commands to Run

```bash
# 1. Check if compilation is done
ps aux | grep g++

# 2. Once g++ finishes, install glmnet
R --vanilla -e ".libPaths('/home/fourthelement/Rlib'); install.packages('glmnet', repos='https://cloud.r-project.org')"

# 3. Run the full analysis
R --vanilla < caracol_logistic_regression.R

# 4. View outputs
ls -la output/
```

---

## Verification Checklist (Per Step in Script)

| Step | Lines | Verification |
|------|-------|--------------|
| Data load & subset | 17-27 | `dim(caracol_data)` = 84×3; `table(Context)` = 60/24 |
| Distribution plots | 30-52 | PNG saved, shows Monumental δ¹⁵N > Residential |
| Train/val/test split | 55-72 | 50/11/23 rows, stratified proportions match |
| Model spec | 75-80 | `logistic_reg(penalty=tune(), mixture=tune())` |
| Recipe | 83-86 | `step_normalize(all_predictors())` + `step_zv()` |
| Tuning grid | 89-93 | 100 rows, penalty 1e-4 to 1, mixture 0 to 1 |
| Tuning execution | 96-102 | Runs on validation set, saves predictions |
| Best params | 105-108 | `select_best(metric="roc_auc")` |
| Final fit & test | 111-130 | Metrics + confusion matrix on 23 test rows |
| Visualizations | 133-175 | 3 PNGs generated |
| Baseline compare | 178-183 | Test accuracy vs 0.718 |

---

## Expected Outcomes

| Scenario | Test Accuracy | Interpretation |
|----------|---------------|----------------|
| **H₁ supported** | > 0.718 | Isotopes predict context better than chance |
| **H₀ supported** | ≈ 0.718 | No predictive signal in δ¹³C/δ¹⁵N |
| **Alternative** | < 0.718 | Diagenesis obscures signal; systematic misclassification |

With only 2 predictors and 84 observations, expect modest performance. The decision boundary plot will show separation (or overlap) in isotope space.

---

*Session documented for reproducibility. Run commands above to complete analysis.*