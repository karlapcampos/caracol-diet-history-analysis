# Benchmark Comparison Table for Caracol Burial Context Classification
# Run this after executing caracol_logistic_regression.R

library(tidymodels)
library(dplyr)
library(knitr)
# kableExtra is optional - install if you want pretty HTML tables
# install.packages("kableExtra")

# ---- 1. Load data & compute baseline ----
caracol_raw <- suppressWarnings(
  readxl::read_xlsx("data/cambio_humans_v.-1.3.xlsx", .name_repair = "unique")
)

caracol_data <- caracol_raw %>%
  slice(918:1002) %>%
  select(Context, `δ13C`, `δ15N`) %>%
  filter(!is.na(Context), !is.na(`δ13C`), !is.na(`δ15N`)) %>%
  filter(Context %in% c("Residential", "Monumental")) %>%
  mutate(Context = factor(Context, levels = c("Residential", "Monumental")))

# Majority-class baseline (on full data)
class_counts <- table(caracol_data$Context)
baseline_acc <- max(prop.table(class_counts))
majority_class <- names(class_counts)[which.max(class_counts)]

# ---- 2. Load test predictions ----
test_pred <- read.csv("output/test_predictions.csv") %>%
  mutate(
    Context = factor(Context, levels = c("Residential", "Monumental")),
    .pred_class = factor(.pred_class, levels = c("Residential", "Monumental"))
  )

# Compute test metrics (classification only - explicitly specify metrics)
cls_metrics <- metric_set(accuracy, roc_auc, kap, mn_log_loss)
test_metrics <- test_pred %>%
  cls_metrics(truth = Context, estimate = .pred_class, .pred_Monumental)

test_acc <- test_metrics %>% filter(.metric == "accuracy") %>% pull(.estimate)
test_auc <- test_metrics %>% filter(.metric == "roc_auc") %>% pull(.estimate)
test_kappa <- test_metrics %>% filter(.metric == "kap") %>% pull(.estimate)
test_logloss <- test_metrics %>% filter(.metric == "mn_log_loss") %>% pull(.estimate)

# Test set class balance
test_counts <- table(test_pred$Context)
test_baseline <- max(prop.table(test_counts))

# ---- 3. Build comparison table ----
comparison_tbl <- tibble(
  Metric = c(
    "Accuracy",
    "ROC AUC",
    "Cohen's Kappa",
    "Log Loss",
    "Majority Class",
    "Majority Class % (full data)",
    "Majority Class % (test set)"
  ),
  `Majority-Class Baseline` = c(
    baseline_acc,
    0.5,           # AUC of random guessing
    0,             # Kappa of constant predictor
    -log(baseline_acc),  # Log loss of predicting majority class prob
    majority_class,
    scales::percent(baseline_acc, accuracy = 0.1),
    scales::percent(test_baseline, accuracy = 0.1)
  ),
  `Regularized Logistic Regression` = c(
    test_acc,
    test_auc,
    test_kappa,
    test_logloss,
    "Residential (all predictions)",
    scales::percent(test_acc, accuracy = 0.1),
    scales::percent(test_acc, accuracy = 0.1)
  ),
  Difference = c(
    test_acc - baseline_acc,
    test_auc - 0.5,
    test_kappa - 0,
    test_logloss - (-log(baseline_acc)),
    "—",
    scales::percent(test_acc - baseline_acc, accuracy = 0.1),
    scales::percent(test_acc - test_baseline, accuracy = 0.1)
  )
)

# ---- 4. Print formatted tables ----

# Console-friendly
cat("\n=== Benchmark Comparison ===\n\n")
print(comparison_tbl %>% 
  mutate(across(where(is.numeric), ~ scales::number(.x, accuracy = 0.001))) %>%
  as.data.frame())

# Pretty kable for reports
cat("\n=== Markdown Table (for reports) ===\n\n")
kable(comparison_tbl, 
      format = "pipe",
      digits = 3,
      caption = "Model Performance vs. Majority-Class Baseline",
      col.names = c("Metric", "Majority-Class Baseline", "Regularized Logistic Regression", "Difference")) %>%
  cat()

# ---- 5. Confusion matrix comparison ----
conf_mat <- test_pred %>%
  yardstick::conf_mat(truth = Context, estimate = .pred_class)

cat("\n\n=== Confusion Matrix ===\n")
print(conf_mat)

cat("\n=== Baseline Confusion Matrix (always predict Residential) ===\n")
baseline_cm <- matrix(c(test_counts["Residential"], test_counts["Monumental"], 0, 0),
                      nrow = 2, byrow = TRUE,
                      dimnames = list(Prediction = c("Residential", "Monumental"),
                                      Truth = c("Residential", "Monumental")))
print(as.table(baseline_cm))

# ---- 6. Quick summary stats ----
cat("\n=== Summary ===\n")
cat(sprintf("Full data: %d Residential, %d Monumental (%.1f%% majority)\n",
            class_counts["Residential"], class_counts["Monumental"],
            100 * baseline_acc))
cat(sprintf("Test data: %d Residential, %d Monumental (%.1f%% majority)\n",
            test_counts["Residential"], test_counts["Monumental"],
            100 * test_baseline))
cat(sprintf("Model accuracy: %.3f vs baseline %.3f (Δ = %+.3f)\n",
            test_acc, baseline_acc, test_acc - baseline_acc))
cat(sprintf("Model AUC: %.3f vs baseline 0.500 (Δ = %+.3f)\n",
            test_auc, test_auc - 0.5))

# Save table to CSV
write.csv(comparison_tbl, "output/benchmark_comparison.csv", row.names = FALSE)
cat("\nTable saved to output/benchmark_comparison.csv\n")