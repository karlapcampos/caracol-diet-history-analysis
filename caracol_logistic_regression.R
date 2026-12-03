# Caracol Burial Context Classification using Regularized Logistic Regression
# Uses δ¹³C and δ¹⁵N to predict Residential vs Monumental burial context
# Following tidymodels tutorial workflow

library(tidymodels)
library(readxl)
library(ggplot2)
library(dplyr)

# 1. Load and prepare data (rows 918-1002)
caracol_raw <- suppressWarnings(
  read_xlsx("data/cambio_humans_v.-1.3.xlsx", .name_repair = "unique")
)

# Subset to rows 918-1002, keep only Residential and Monumental contexts
caracol_data <- caracol_raw %>%
  slice(918:1002) %>%
  select(Context, `δ13C`, `δ15N`) %>%
  filter(!is.na(Context), !is.na(`δ13C`), !is.na(`δ15N`)) %>%
  filter(Context %in% c("Residential", "Monumental")) %>%
  mutate(Context = factor(Context, levels = c("Residential", "Monumental")))

cat("Data dimensions:", dim(caracol_data), "\n")
cat("Context counts:\n")
print(table(caracol_data$Context))

# 2. Plot isotope distributions by context (exploratory)
p_dist <- caracol_data %>%
  tidyr::pivot_longer(cols = c(`δ13C`, `δ15N`), names_to = "isotope", values_to = "value") %>%
  ggplot(aes(x = Context, y = value, fill = Context)) +
  geom_boxplot(alpha = 0.7, outlier.shape = 16, outlier.size = 2) +
  geom_jitter(width = 0.15, alpha = 0.4, color = "black") +
  facet_wrap(~isotope, scales = "free_y", labeller = labeller(
    isotope = c(`δ13C` = expression(delta^{13}*C~"(‰)"), `δ15N` = expression(delta^{15}*N~"(‰)"))
  )) +
  scale_fill_brewer(palette = "Set2") +
  labs(
    title = "Isotope Distributions by Burial Context at Caracol",
    x = "Burial Context", y = "Isotope Value (‰)"
  ) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "none", plot.title = element_text(face = "bold", hjust = 0.5))

ggsave("output/isotope_distributions.png", p_dist, width = 8, height = 5, dpi = 300)
print(p_dist)

# 3. Train/validation/test split (following tutorial: 60%/15%/25%)
set.seed(123)
splits <- initial_validation_split(
  caracol_data,
  strata = Context,
  prop = c(0.60, 0.15)
)

train_data <- training(splits)
val_data   <- validation(splits)
test_data  <- testing(splits)

# Combine train + validation for tuning (as in tutorial)
train_val_data <- bind_rows(train_data, val_data)

cat("\nTraining set:", nrow(train_data), "\n")
cat("Validation set:", nrow(val_data), "\n")
cat("Test set:", nrow(test_data), "\n")
cat("Train+Val combined:", nrow(train_val_data), "\n")

# Check class balance
cat("\nTraining proportions:\n")
print(train_data %>% count(Context) %>% mutate(prop = n/sum(n)))
cat("\nTest proportions:\n")
print(test_data %>% count(Context) %>% mutate(prop = n/sum(n)))

# 4. Create validation set object for tuning
val_set <- validation_set(splits)

# 5. Define model: regularized logistic regression (ridge: mixture = 0, lasso: mixture = 1)
# Tutorial uses mixture = 1 (lasso); we'll tune both penalty and mixture
lr_mod <- logistic_reg(penalty = tune(), mixture = tune()) %>%
  set_engine("glmnet") %>%
  set_mode("classification")

# 6. Recipe: normalize predictors, dummy code outcome
lr_recipe <- recipe(Context ~ `δ13C` + `δ15N`, data = train_val_data) %>%
  step_normalize(all_predictors()) %>%
  step_zv(all_predictors())

# 7. Workflow
lr_workflow <- workflow() %>%
  add_model(lr_mod) %>%
  add_recipe(lr_recipe)

# 8. Tuning grid (penalty on log scale, mixture from ridge to lasso)
lr_grid <- grid_regular(
  penalty(range = c(-4, 0)),  # 10^-4 to 10^0
  mixture(range = c(0, 1)),   # 0 = ridge, 1 = lasso
  levels = 10
)

cat("\nTuning grid:\n")
print(lr_grid)

# 9. Tune using validation set
lr_res <- lr_workflow %>%
  tune_grid(
    val_set,
    grid = lr_grid,
    control = control_grid(save_pred = TRUE),
    metrics = metric_set(roc_auc, accuracy)
  )

# 10. Plot tuning results
p_tune <- lr_res %>%
  collect_metrics() %>%
  filter(.metric == "roc_auc") %>%
  ggplot(aes(x = penalty, y = mean, color = factor(mixture))) +
  geom_point() +
  geom_line() +
  scale_x_log10() +
  labs(
    title = "Tuning Results: ROC AUC by Penalty and Mixture",
    x = "Penalty (log scale)", y = "ROC AUC", color = "Mixture\n(0=Ridge, 1=Lasso)"
  ) +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

ggsave("output/tuning_curve.png", p_tune, width = 8, height = 5, dpi = 300)
print(p_tune)

# 11. Select best model by ROC AUC
best_params <- lr_res %>%
  select_best(metric = "roc_auc")

cat("\nBest parameters:\n")
print(best_params)

# 12. Finalize workflow and fit on training + validation data
final_workflow <- lr_workflow %>%
  finalize_workflow(best_params)

final_fit <- final_workflow %>%
  fit(data = train_val_data)

# 13. Evaluate on test set
test_pred <- final_fit %>%
  predict(new_data = test_data, type = "prob") %>%
  bind_cols(final_fit %>% predict(new_data = test_data, type = "class")) %>%
  bind_cols(test_data %>% select(Context))

# Confusion matrix and metrics
test_metrics <- test_pred %>%
  metrics(truth = Context, estimate = .pred_class, .pred_Monumental)

cat("\nTest set metrics:\n")
print(test_metrics)

# Confusion matrix
conf_mat <- test_pred %>%
  conf_mat(truth = Context, estimate = .pred_class)

cat("\nConfusion matrix:\n")
print(conf_mat)

# 14. ROC curve on test set
roc_data <- test_pred %>%
  roc_curve(truth = Context, .pred_Monumental) %>%
  mutate(model = "Regularized Logistic Regression")

p_roc <- autoplot(roc_data) +
  labs(title = "ROC Curve on Test Set") +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

ggsave("output/roc_curve.png", p_roc, width = 6, height = 6, dpi = 300)
print(p_roc)

# 15. Decision boundary visualization
# Create grid for prediction surface
x_range <- range(caracol_data$`δ13C`)
y_range <- range(caracol_data$`δ15N`)
grid_df <- expand.grid(
  `δ13C` = seq(x_range[1], x_range[2], length.out = 100),
  `δ15N` = seq(y_range[1], y_range[2], length.out = 100)
)

grid_pred <- final_fit %>%
  predict(new_data = grid_df, type = "prob") %>%
  bind_cols(grid_df)

p_boundary <- ggplot() +
  geom_contour_filled(
    data = grid_pred,
    aes(x = `δ13C`, y = `δ15N`, z = .pred_Monumental),
    breaks = seq(0, 1, by = 0.1),
    alpha = 0.3
  ) +
  geom_point(
    data = caracol_data,
    aes(x = `δ13C`, y = `δ15N`, color = Context, shape = Context),
    size = 3, alpha = 0.8
  ) +
  scale_color_brewer(palette = "Set2") +
  labs(
    title = "Decision Boundary: Burial Context Prediction",
    x = expression(delta^{13}*C~"(‰)"),
    y = expression(delta^{15}*N~"(‰)"),
    color = "Context", shape = "Context", fill = "P(Monumental)"
  ) +
  theme_minimal(base_size = 12) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5))

ggsave("output/decision_boundary.png", p_boundary, width = 8, height = 6, dpi = 300)
print(p_boundary)

# 16. Baseline comparison (random guessing accuracy)
baseline_acc <- max(prop.table(table(caracol_data$Context)))
cat("\nBaseline accuracy (majority class):", round(baseline_acc, 3), "\n")

test_accuracy <- test_metrics %>% filter(.metric == "accuracy") %>% pull(.estimate)
cat("Test accuracy:", round(test_accuracy, 3), "\n")
cat("Improvement over baseline:", round(test_accuracy - baseline_acc, 3), "\n")

# 17. Save model and results
saveRDS(final_fit, "output/caracol_logistic_model.rds")
write.csv(test_pred, "output/test_predictions.csv", row.names = FALSE)

cat("\n--- Analysis complete ---\n")
cat("Outputs saved to output/\n")