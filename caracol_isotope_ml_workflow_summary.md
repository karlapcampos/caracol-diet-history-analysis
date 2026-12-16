# Project Summary: Predicting Burial Context at Caracol, Belize Using $\delta^{13}\text{C}$ and $\delta^{15}\text{N}$ Isotopes

## 1. Research Overview & Dataset
* **Objective:** Determine whether human bone collagen stable isotope values ($\delta^{13}\text{C}$ for maize/$\text{C}_4$ reliance and $\delta^{15}\text{N}$ for trophic level/protein access) can predict burial context at Caracol, Belize.
* **Data Source:** CAMBIO Humans dataset (`cambio_humans_v.-1.3.xlsx`, rows `918:1002`).
* **Sample Breakdown ($N = 84$):**
  * **Residential:** $n = 60$ ($71.4\%$)
  * **Monumental:** $n = 24$ ($28.6\%$)
  * **Class Imbalance:** $2.5:1$ ratio (No-Information / majority-class baseline accuracy = $71.4\%$).

---

## 2. Methodological Decisions & Leakage Prevention
* **Avoiding Data Leakage:** Bootstrapping or upsampling the dataset *before* splitting into cross-validation folds duplicates minority-class individuals across both training and validation splits, artificially inflating performance. Instead, **stratified splitting and resampling** were performed first, with bootstrap upsampling (`themis::step_upsample()`) applied **strictly inside each training fold**.
* **Validation Strategy:** Replaced the initial 60/15/25 split (which left only 13 validation observations) with a **75% Train ($n = 63$) / 25% Holdout Test ($n = 21$)** stratified split, paired with **Repeated Stratified 5-Fold Cross-Validation** (`v = 5, repeats = 10`, yielding 50 total resamples) on the training set.
* **Preprocessing:** Predictors ($\delta^{13}\text{C}$ and $\delta^{15}\text{N}$) were z-score standardized (centered to mean $0$ and scaled to unit variance) via `step_normalize(all_predictors())` inside every training fold prior to model fitting.
* **Model & Tuning:**
  * **Combined Classifier:** Regularized logistic regression (`glmnet`) tuning both regularization strength ($\lambda \in [10^{-4}, 10^{0}]$) and penalty mixture ($\alpha \in [0, 1]$, spanning L2 Ridge at $\alpha = 0$, Elastic Net for $0 < \alpha < 1$, and L1 Lasso at $\alpha = 1$), selected via **Balanced Accuracy** (`bal_accuracy`) with `event_level = "second"` targeting `"Monumental"`.
  * **Uncertainty Quantification:** 1,000 stratified bootstrap resamples (`rsample::bootstraps()`) were run across the dataset to compute 95% percentile confidence intervals and odds ratios for standardized $\delta^{13}\text{C}$ and $\delta^{15}\text{N}$ effects.
  * **Complementary Analyses:** Univariate logistic regressions (`glm` for $\delta^{13}\text{C}$ alone and $\delta^{15}\text{N}$ alone) and non-parametric **Mann-Whitney U (Wilcoxon rank-sum)** tests with group medians, IQRs, Hodges-Lehmann median differences, and rank-biserial effect sizes ($r$).

---

## 3. Key Findings & Plot Interpretations

### A. Univariate Regressions (`univariate_isotope_curves.png`)
* **$\delta^{13}\text{C}$ Alone (Maize/$\text{C}_4$ Signal):** Nearly flat probability curve (rising gently from $\sim 17\%$ at $-13.5\text{‰}$ to $\sim 36\%$ at $-8.0\text{‰}$, never crossing the $50\%$ threshold). Both Residential and Monumental burials cluster heavily between $-11.5\text{‰}$ and $-8.0\text{‰}$, indicating shared baseline maize consumption across social groups.
* **$\delta^{15}\text{N}$ Alone (Protein/Trophic Signal):** Steep positive logistic curve climbing from $\sim 5\%$ at $8.0\text{‰}$ to $> 75\%$ above $11.0\text{‰}$ and crossing the $50\%$ decision boundary around $\delta^{15}\text{N} \approx 10.25\text{‰}$. Nitrogen enrichment is the primary dietary driver distinguishing Monumental from Residential burials.

### B. Combined Classifier S-Curve (`classifier_logistic_scurve.png`)
* Trained on the 75% training split ($n = 63$) and applied to score all $N = 84$ individuals.
* Above the $P(\text{Monumental}) = 0.50$ threshold ($\text{log-odds} > 0$), the classifier captures roughly **18 of 24 Monumental burials ($\sim 75\%$ sensitivity)** while accurately classifying roughly **43–45 of 60 Residential burials ($\sim 72\text{–}75\%$ specificity)**.
* The moderate slope across the narrow log-odds range ($-1.8$ to $+1.0$) reflects genuine dietary overlap across the middle of the population.

### C. 2D Decision Boundary (`decision_boundary.png`)
* Contour bands in real isotope space show probability increasing sharply along the vertical $\delta^{15}\text{N}$ axis and tilting slightly across the horizontal $\delta^{13}\text{C}$ axis.
* Monumental burials concentrate in the upper-right enriched zone ($\delta^{15}\text{N} > 9.7\text{‰}$, $\delta^{13}\text{C} > -10\text{‰}$), while low-$\delta^{15}\text{N}$ regions are almost exclusively Residential. Overlapping individuals in the mid-range ($\text{P(Monumental)} \in [0.4, 0.6]$) and a few low-$\delta^{15}\text{N}$ Monumental outliers explain why diet alone cannot achieve $100\%$ separation.

### D. Benchmark Comparison ($71.4\%$ Majority-Class Baseline)
* **Raw Accuracy vs. Balanced Accuracy:** A naive classifier predicting Residential for all individuals achieves $71.4\%$ raw accuracy ($60/84$) with $0\%$ Monumental sensitivity. Under class-balanced upsampling, the classifier achieves $\sim 71\text{–}74\%$ raw accuracy—matching or slightly exceeding the $71.4\%$ baseline—while raising **Balanced Accuracy from $50.0\%$ (random baseline) to $\sim 72\text{–}74\%$** ($+22$ to $+24$ percentage points).
* **Archaeological Takeaway:** Dietary protein access ($\delta^{15}\text{N}$) significantly correlates with Monumental burial context at Caracol, whereas maize reliance ($\delta^{13}\text{C}$) is broadly shared; however, dietary overlap between households and elites limits single-domain isotopic classification.

---

## 4. R Environment & Quarto Setup Reference

### Required Packages (`setup` Chunk)
```r
#| label: setup
#| include: false

library(tidymodels) # recipes, parsnip, rsample, tune, yardstick, workflows, broom
library(themis)     # step_upsample() for inside-fold class balancing
library(glmnet)     # Regularized logistic regression engine (L1/L2/Elastic Net)
library(readxl)     # read_xlsx() for CAMBIO Excel import
library(dplyr)      # Data manipulation
library(tidyr)      # pivot_longer() and unnest()
library(purrr)      # map() for 1,000 bootstrap iterations
library(ggplot2)    # Exploratory, tuning, ROC, S-curve, bootstrap CI, & contour plots
library(gridExtra)  # arrangeGrob() for side-by-side univariate plots
```

### Quarto Formatting & Reproducibility Notes
* **Prose First:** Place `# Introduction` and background prose directly after the `#| include: false` setup chunk; Quarto executes R chunks sequentially while hiding setup code.
* **Header Sizing (HTML):** Use a `<style>` block targeting `h1.title`, `h1`, `h2`, and `h3` with `rem` or `px` units.
* **Header Sizing (PDF):** Use `\usepackage{titlesec}` inside `include-in-header` in the YAML front matter.
* **ggplot2 4.0.0 Note:** Use `geom_errorbar(..., orientation = "y")` instead of deprecated `geom_errorbarh()`.
* **Reproducibility Footer:** End the `.qmd` file with a chunk calling `sessionInfo()` to document R, OS, and package versions.