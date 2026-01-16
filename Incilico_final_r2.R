################################################################################
# Data preparation
################################################################################
# setwd("C:\\Users\\cxc1920\\Box\\DataSet\\Insilico\\")
setwd("C:\\Users\\CHENG-BANG\\Box\\DataSet\\Insilico\\")
library(readxl)
library(missForest)
# Basic usage
mydat <- read_excel("FULL DATASET IN SILICO_UPDATED_FINAL_2025_11_26.xlsx")
table(mydat$Outcome)

mydat$`Wks post-inj (time lapse)`[is.na(mydat$`Wks post-inj (time lapse)`)] <- 0
mydat$Outcome <- factor(mydat$Outcome)
mydat$Gender <- factor(mydat$Gender)
summary(mydat)

### missing values
# Ensure it's a proper data.frame
mydat <- as.data.frame(mydat, stringsAsFactors = FALSE)

# Reapply conversions
mydat[, 3:ncol(mydat)] <- lapply(mydat[, 3:ncol(mydat)], as.numeric)
mydat[, 1:2] <- lapply(mydat[, 1:2], as.factor)

set.seed(1122)
imputation_result <- missForest(mydat, verbose = TRUE)
mydat_imputed <- imputation_result$ximp
# write.csv(mydat_imputed, file = "mydat_imputed.csv")

# Normalize each numerical data to mean = 0, std = 1.(Normalize columns 3:ncol(mydat))
mydat_imputed[, 3:ncol(mydat)] <- scale(mydat_imputed[, 3:ncol(mydat)])

################################################################################
# Task 1: CS vs CR – Full vs Initial Model Comparison
#
# Goal:
#   Compare a full feature set vs an initial (reduced) feature set for predicting
#   CISPLATIN RESISTANT (CR) vs CISPLATIN SENSITIVE (CS), using multiple
#   classification models and repeated train/test splits.
#
# Data preprocessing:
#   - Read full in silico dataset from Excel.
#   - Set Outcome and Gender as factors; ensure proper data.frame structure.
#   - Use missForest to impute missing values.
#   - Z-score normalize all numeric predictors (columns 3:ncol).
#   - Subset to subjects with Outcome ∈ {CISPLATIN RESISTANT, CISPLATIN SENSITIVE}.
#   - Relevel Outcome: CISPLATIN SENSITIVE (negative) / CISPLATIN RESISTANT (positive).
#   - Create two design matrices:
#       * mydat_full : full feature set.
#       * mydat_init : reduced feature set (drops selected early columns).
#
# Models compared:
#   - Logistic Regression (glm, binomial)
#   - Random Forest (ntree = 500)
#   - Gradient Boosting (gbm, Bernoulli, n.trees = 100)
#   - XGBoost (binary:logistic, nrounds = 50)
#
# Resampling scheme:
#   - n_iterations = 30.
#   - For each iteration:
#       * Create a stratified 80/20 train/test split on Outcome.
#       * Use the SAME split indices for Full and Init feature sets.
#       * For each Model_Type ∈ {Full, Init} and each Method ∈
#         {LogReg, RF, GBM, XGBoost}:
#             - Fit the model on the training data.
#             - Obtain predicted probabilities of "CISPLATIN RESISTANT"
#               on the TEST set only.
#             - Store Iteration, Method, Model_Type, Prob, True_Label in
#               results_storage (one row per test subject).
#
# Threshold optimization (aggregate across all iterations):
#   - For each Method × Model_Type combination:
#       * Pool all test-set predictions over the 30 iterations.
#       * Search thresholds from 0.05 to 0.95 (step = 0.01).
#       * For each threshold, compute F1 score using confusionMatrix.
#       * Select the threshold that maximizes F1 and record:
#             - Best_Threshold
#             - Max_F1 (corresponding F1 value).
#
# Performance evaluation (per iteration, using optimized thresholds):
#   - For each Iteration and each Method × Model_Type:
#       * Use the optimized threshold to convert probabilities to class labels.
#       * Compute:
#           - ROC AUC
#           - PRC AUC (area under the precision–recall curve)
#           - Accuracy
#           - Sensitivity (Recall for CR)
#           - Specificity
#           - Precision
#           - F1
#       * Store these in final_metrics (one row per Iteration × Method × Model_Type).
#
# Summary over 30 iterations:
#   - For each Method × Model_Type, compute mean and standard deviation:
#       * AUC_m, AUC_sd
#       * F1_m, F1_sd
#       * Acc_m, Acc_sd
#       * Sens_m, Sens_sd
#       * Spec_m, Spec_sd
#       * Prec_m, Prec_sd
#     (PRC is computed per iteration but not summarized in summary_stats.)
#
# Statistical comparison (Full vs Init, AUC only):
#   - For each Method:
#       * For each Iteration:
#           - Construct ROC curves for Full and Init using test-set probabilities.
#           - Perform paired DeLong’s test comparing Full vs Init AUCs.
#           - Record p-value.
#       * Summarize across 30 iterations:
#           - Median_DeLong_P_Value
#           - Pct_Significant_Iterations (p < 0.05)
#           - Significance_Consensus = "Likely Significant" if >50% iterations
#             show p < 0.05; otherwise "Not Robust".
#
# Outputs (CSV files in working directory):
#   - Task1_Raw_Testing_Results.csv
#       * All test-set probabilities and true labels for each iteration/method/model type.
#   - Task1_Performance_Metrics_Per_Iter.csv
#       * Per-iteration performance metrics using the optimized thresholds.
#   - Task1_Summary_Performance_Stats.csv
#       * Mean and SD of metrics across 30 iterations for each method/model type.
#   - Task1_Model_Comparison_DeLong.csv
#       * DeLong test summary comparing Full vs Init AUCs for each method.
################################################################################

mydat_task1 <- mydat_imputed[mydat_imputed$Outcome %in% c("CISPLATIN RESISTANT","CISPLATIN SENSITIVE"),]
mydat_task1$Outcome <- factor(mydat_task1$Outcome, levels = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"))
names(mydat_task1) <- make.names(names(mydat_task1))
mydat_full <- mydat_task1
mydat_init <- mydat_task1[,c(1,5:ncol(mydat_task1))]



# write.csv(mydat_task1, file = "mydat_task1.csv")
# write.csv(mydat_full, file = "mydat_full.csv")
# write.csv(mydat_init, file = "mydat_init.csv")

# ==============================================================================
# 1. LIBRARIES & SETUP
# ==============================================================================
# Install packages if you don't have them:
# install.packages(c("caret", "dplyr", "pROC", "randomForest", "xgboost", "gbm", "PRROC"))

library(caret)
library(dplyr)
library(pROC)
library(randomForest)
library(xgboost)
library(gbm)
library(PRROC)

set.seed(1122) # For reproducibility
# ==============================================================================
# 2. Helper function
# ==============================================================================
# Helper function to prepare data for XGBoost (requires numeric matrix)
make_xgb_matrix <- function(df, target_col="Outcome") {
  dummy <- dummyVars(formula = as.formula(paste("~ . -", target_col)), data = df)
  pred_mat <- predict(dummy, newdata = df)
  return(pred_mat)
}
# ==============================================================================
# 3. SIMULATION LOOP (30 Iterations)
# ==============================================================================
n_iterations <- 30
results_storage <- data.frame() # To store raw predictions

cat("Starting 30 iterations of training and testing...\n")

for(i in 1:n_iterations) {
  cat("Processing Iteration:", i, "\n")
  
  # A. Create Split Indices (Stratified)
  # IMPORTANT: We generate ONE index set to use for BOTH Full and Init models
  trainIndex <- createDataPartition(mydat_full$Outcome, p = 0.80, list = FALSE, times = 1)
  
  # --- Data Set: FULL ---
  train_full <- mydat_full[trainIndex, ]
  test_full  <- mydat_full[-trainIndex, ]
  
  # --- Data Set: INIT ---
  train_init <- mydat_init[trainIndex, ]
  test_init  <- mydat_init[-trainIndex, ]
  
  # Define models to run
  methods <- c("LogReg", "RF", "GBM", "XGBoost")
  model_types <- c("Full", "Init")
  
  for(m_type in model_types) {
    
    # Select correct data based on type
    if(m_type == "Full") {
      curr_train <- train_full
      curr_test <- test_full
    } else {
      curr_train <- train_init
      curr_test <- test_init
    }
    
    true_outcomes <- curr_test$Outcome
    # Convert True Outcome to 0/1 for metrics (SENSITIVE=0, RESISTANT=1)
    y_test_num <- ifelse(true_outcomes == "CISPLATIN RESISTANT", 1, 0)
    
    for(method in methods) {
      probs <- NULL
      
      # --- 1. Logistic Regression ---
      if(method == "LogReg") {
        fit <- glm(Outcome ~ ., data = curr_train, family = "binomial")
        probs <- predict(fit, newdata = curr_test, type = "response")
      }
      
      # --- 2. Random Forest ---
      if(method == "RF") {
        fit <- randomForest(Outcome ~ ., data = curr_train, ntree=500)
        # Predict probabilities (returns matrix, grab second column for "RESISTANT")
        probs <- predict(fit, newdata = curr_test, type = "prob")[, "CISPLATIN RESISTANT"]
      }
      
      # --- 3. Gradient Boosting (GBM) ---
      if(method == "GBM") {
        # GBM requires 0/1 outcome numeric
        curr_train_gbm <- curr_train
        curr_train_gbm$Outcome <- ifelse(curr_train_gbm$Outcome == "CISPLATIN RESISTANT", 1, 0)
        
        # Capture output to silence print messages
        capture.output({
          fit <- gbm(Outcome ~ ., data = curr_train_gbm, distribution = "bernoulli", 
                     n.trees = 100, interaction.depth = 3, shrinkage = 0.1, cv.folds = 0)
        })
        probs <- predict(fit, newdata = curr_test, n.trees = 100, type = "response")
      }
      
      # --- 4. XGBoost ---
      if(method == "XGBoost") {
        # Prepare matrices
        train_x <- make_xgb_matrix(curr_train)
        test_x <- make_xgb_matrix(curr_test)
        train_y <- ifelse(curr_train$Outcome == "CISPLATIN RESISTANT", 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest <- xgb.DMatrix(data = test_x)
        
        params <- list(objective = "binary:logistic", eval_metric = "logloss")
        
        # Train
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 50)
        })
        probs <- predict(fit, dtest)
      }
      
      # Save Raw Results
      tmp_res <- data.frame(
        Iteration = i,
        Method = method,
        Model_Type = m_type,
        Prob = probs,
        True_Label = true_outcomes # Factor
      )
      results_storage <- rbind(results_storage, tmp_res)
    }
  }
}
# ==============================================================================
# 4. THRESHOLD OPTIMIZATION (Maximize F1)
# ==============================================================================
cat("\nCalculating optimal thresholds based on aggregated data...\n")

# Define helper function for metrics
get_f1 <- function(probs, truth, threshold) {
  # Handle edge case where threshold is 0 or 1
  if(threshold <= 0) threshold <- 0.001
  if(threshold >= 1) threshold <- 0.999
  
  preds <- factor(ifelse(probs >= threshold, "CISPLATIN RESISTANT", "CISPLATIN SENSITIVE"),
                  levels = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"))
  cm <- confusionMatrix(preds, truth, positive = "CISPLATIN RESISTANT")
  return(cm$byClass["F1"])
}

# Unique combinations of Method + Model_Type
combos <- unique(results_storage[, c("Method", "Model_Type")])
combos$Best_Threshold <- NA
combos$Max_F1 <- NA

# Iterate over each method/model combo to find best threshold
for(r in 1:nrow(combos)) {
  sub_dat <- subset(results_storage, Method == combos$Method[r] & Model_Type == combos$Model_Type[r])
  
  # Search grid for best threshold
  thresholds <- seq(0.05, 0.95, by = 0.01)
  f1_scores <- sapply(thresholds, function(th) get_f1(sub_dat$Prob, sub_dat$True_Label, th))
  
  # Find max
  best_idx <- which.max(f1_scores)
  combos$Best_Threshold[r] <- thresholds[best_idx]
  combos$Max_F1[r] <- f1_scores[best_idx]
}

print(combos) # View optimized thresholds

# ==============================================================================
# 5. CALCULATE FINAL PERFORMANCE METRICS (Per Iteration)
# ==============================================================================
final_metrics <- data.frame()

cat("\nCalculating final metrics using optimized thresholds...\n")

for(i in 1:n_iterations) {
  for(r in 1:nrow(combos)) {
    curr_meth <- combos$Method[r]
    curr_type <- combos$Model_Type[r]
    curr_thresh <- combos$Best_Threshold[r]
    
    # Extract data for this specific iteration/method/type
    dat <- subset(results_storage, Iteration == i & Method == curr_meth & Model_Type == curr_type)
    
    # 1. AUC (ROC)
    roc_obj <- roc(dat$True_Label, dat$Prob, levels=c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"), direction="<", quiet=TRUE)
    auc_val <- as.numeric(auc(roc_obj))
    
    # 2. PRC (Area under Precision Recall Curve)
    # PRROC requires numeric 1 for positive class, 0 for negative
    fg <- dat$Prob[dat$True_Label == "CISPLATIN RESISTANT"]
    bg <- dat$Prob[dat$True_Label == "CISPLATIN SENSITIVE"]
    pr_obj <- pr.curve(scores.class0 = fg, scores.class1 = bg, curve = F)
    prc_val <- pr_obj$auc.integral
    
    # 3. Confusion Matrix Metrics (Acc, Sens, Spec, Prec, F1)
    preds <- factor(ifelse(dat$Prob >= curr_thresh, "CISPLATIN RESISTANT", "CISPLATIN SENSITIVE"),
                    levels = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"))
    
    cm <- confusionMatrix(preds, dat$True_Label, positive = "CISPLATIN RESISTANT")
    
    # Store
    metrics_row <- data.frame(
      Iteration = i,
      Method = curr_meth,
      Model_Type = curr_type,
      AUC = auc_val,
      PRC = prc_val,
      Accuracy = cm$overall["Accuracy"],
      Sensitivity = cm$byClass["Sensitivity"],
      Specificity = cm$byClass["Specificity"],
      Precision = cm$byClass["Precision"],
      F1 = cm$byClass["F1"]
    )
    
    final_metrics <- rbind(final_metrics, metrics_row)
  }
}

# Clean up row names
rownames(final_metrics) <- NULL

# ==============================================================================
# 6. SUMMARY STATISTICS & STATISTICAL COMPARISON
# ==============================================================================

# A. Mean and STD for 30 replications
summary_stats <- final_metrics %>%
  group_by(Method, Model_Type) %>%
  summarise(
    AUC_m = mean(AUC), AUC_sd = sd(AUC),
    F1_m = mean(F1, na.rm=TRUE), F1_sd = sd(F1, na.rm=TRUE),
    Acc_m = mean(Accuracy),Acc_sd=sd(Accuracy, na.rm=TRUE),
    # PRC_m = mean(PRC),PRC_sd=sd(PRC, na.rm=TRUE),
    Sens_m = mean(Sensitivity),Sens_sd = sd(Sensitivity),
    Spec_m = mean(Specificity),Spec_sd = sd(Specificity),
    Prec_m = mean(Precision, na.rm=TRUE),Prec_sd = sd(Precision, na.rm=TRUE)
  ) %>%
  arrange(Method, Model_Type)

print("Summary Statistics (Mean & SD):")
print(summary_stats)

# B. Statistical Comparison (DeLong's Test for AUC)
cat("\nStatistical Comparison (Full vs Init) - DeLong's Test per Iteration:\n")
set.seed(1122)
delong_summary <- data.frame()

# We must iterate through the RAW results to perform DeLong's test
# because DeLong requires the actual probability vectors, not just the AUC score.
unique_methods <- unique(results_storage$Method)

for(m in unique_methods) {
  p_values_vec <- c()
  
  for(i in 1:n_iterations) {
    # 1. Extract Full Model Predictions for this specific iteration
    dat_full <- subset(results_storage, Method == m & Model_Type == "Full" & Iteration == i)
    
    # 2. Extract Init Model Predictions for this specific iteration
    dat_init <- subset(results_storage, Method == m & Model_Type == "Init" & Iteration == i)
    
    # Safety Check: Ensure we are comparing the same patients
    if(nrow(dat_full) != nrow(dat_init)) next
    
    # 3. Create ROC objects
    # Note: direction="<" assumes Higher Prob = Higher Risk (Resistant)
    r_full <- roc(dat_full$True_Label, dat_full$Prob, 
                  levels=c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"), 
                  direction="<", quiet=TRUE)
    
    r_init <- roc(dat_init$True_Label, dat_init$Prob, 
                  levels=c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"), 
                  direction="<", quiet=TRUE)
    
    # 4. Perform Paired DeLong Test
    # This compares the two curves for this specific data split
    test_res <- roc.test(r_full, r_init, method = "delong", paired = TRUE)
    
    p_values_vec <- c(p_values_vec, test_res$p.value)
  }
  
  # 5. Summarize the 30 DeLong p-values
  # "Significant Count" = How many of the 30 splits showed a significant difference?
  sig_count <- sum(p_values_vec < 0.05)
  pct_sig   <- (sig_count / n_iterations) * 100
  
  delong_summary <- rbind(delong_summary, data.frame(
    Method = m,
    Median_DeLong_P_Value = median(p_values_vec, na.rm=TRUE),
    Pct_Significant_Iterations = pct_sig,
    Significance_Consensus = ifelse(pct_sig > 50, "Likely Significant", "Not Robust")
  ))
}

print(delong_summary)


# ==============================================================================
# 7. EXPORT RESULTS
# ==============================================================================
write.csv(results_storage, "Task1_Raw_Testing_Results.csv", row.names=FALSE)
write.csv(final_metrics, "Task1_Performance_Metrics_Per_Iter.csv", row.names=FALSE)
write.csv(summary_stats, "Task1_Summary_Performance_Stats.csv", row.names=FALSE)
# Exporting DeLong results (corrected from p_values to delong_summary)
write.csv(delong_summary, "Task1_Model_Comparison_DeLong.csv", row.names=FALSE)

cat("\nAnalysis Complete. Files saved to working directory.\n")

################################################################################
# Task 2: CS vs CR – Backward Elimination on Initial Feature Set
#
# Dependencies / Input:
#   - Assumes `mydat_task1` has already been created in Task 1:
#       * CS vs CR subset only
#       * Missingness imputed (missForest)
#       * Numeric predictors standardized (z-score)
#   - Constructs an "initial" feature set:
#       * mydat_init <- mydat_task1[, c(1, 5:ncol(mydat_task1))]
#         (Outcome + selected predictors; Outcome is a factor with levels:
#          CISPLATIN SENSITIVE, CISPLATIN RESISTANT)
#
# Models considered:
#   - Logistic Regression (glm, binomial)
#   - Random Forest (ntree = 500)
#   - Gradient Boosting (GBM; distribution = "bernoulli",
#                        n.trees = 100, interaction.depth = 3, shrinkage = 0.1)
#   - XGBoost (binary:logistic, nrounds = 50)
#
# Overall goals of this script:
#   1) Starting from the full initial predictor set, perform model-specific
#      backward elimination using variable importance + AUC as tracking metrics:
#        - For each method, repeatedly:
#            * Evaluate model performance (AUC) using 30 repeated 80/20 splits.
#            * Compute and aggregate variable importance across the 30 reps.
#            * Remove the least important variable.
#          Continue until only one predictor remains.
#
#   2) For the full initial model (Step 1) only:
#        - Collect test-set probabilities and true labels across 30 reps
#          for each method.
#        - Use the pooled predictions to find the F1-maximizing threshold
#          per method.
#        - Compute per-iteration performance metrics at that optimal threshold.
#
#   3) Summarize:
#        - Backward elimination history per method (how AUC changes as
#          variables are removed).
#        - Variable importance (raw and aggregated) for the full initial model.
#        - Final classification performance (AUC, Accuracy, Sensitivity,
#          Specificity, Precision, F1) over 30 reps for each method.
#
# ------------------------------------------------------------------------------
# BACKWARD ELIMINATION (PER METHOD)
# ------------------------------------------------------------------------------
#   Methods: LogReg, RF, GBM, XGBoost
#   Repetitions per step: n_reps = 30
#
#   For each method m:
#     - current_vars <- all predictors in mydat_init except Outcome.
#     - step_count <- 1
#     - While length(current_vars) >= 1:
#
#         1) For i = 1..30:
#              * Stratified 80/20 split on Outcome using mydat_init (same initial
#                data in every step, but reseeded split each repetition).
#              * Keep only Outcome + current_vars in train/test.
#              * Fit model m on curr_train, predict probabilities on curr_test
#                for "CISPLATIN RESISTANT".
#              * Compute ROC AUC for that repetition and store in step_aucs[i].
#              * Compute variable importance for that fitted model:
#                   - LogReg: varImp or |z-value| of coefficients.
#                   - RF: MeanDecreaseGini from randomForest::importance.
#                   - GBM: rel.inf from gbm::summary.
#                   - XGBoost: Gain from xgb.importance (if >1 variable).
#              * For each repetition, construct a complete importance vector
#                over current_vars:
#                   - Merge raw importance with full variable list.
#                   - Replace missing values with 0.
#                   - Rescale so that max importance = 100 for that repetition.
#              * Append this scaled importance to step_imps.
#
#              * Special case (Step 1 only):
#                   - Store test-set probabilities and True_Label in
#                     `results_storage` (Iteration, Method, Prob, True_Label).
#
#         2) After 30 reps (current step for this method):
#              * Mean AUC for this step:
#                   mean_auc <- mean(step_aucs, na.rm = TRUE)
#
#              * Aggregate variable importance over 30 reps:
#                   agg_imp <- step_imps %>%
#                              group_by(Variable) %>%
#                              summarise(Mean_Importance = mean(Importance)) %>%
#                              arrange(Mean_Importance)
#
#              * Identify the least important variable to remove:
#                   var_to_remove <- agg_imp$Variable[1]
#                   min_imp_val   <- agg_imp$Mean_Importance[1]
#
#              * Record detailed importance and elimination history:
#                   - step_details_df:
#                        Variable-level Mean_Importance for this step/method.
#                   - history_df:
#                        Method, Step, Num_Vars_In_Model,
#                        Mean_AUC, Removed_Variable, Removed_Var_Importance.
#
#              * For Step 1 only (full initial model):
#                   - Save all step_imps (with Method label) into vip_storage
#                     to capture full-model variable importance across reps.
#
#              * If more than one variable remains:
#                   - Remove var_to_remove from current_vars
#                   - step_count <- step_count + 1
#                Else:
#                   - Stop backward elimination loop for this method.
#
#   Notes:
#     - The elimination *criterion* is the smallest mean scaled importance, not
#       AUC directly. Mean AUC per step is tracked for reference and exported.
#
# ------------------------------------------------------------------------------
# THRESHOLD OPTIMIZATION (FULL INITIAL MODEL ONLY)
# ------------------------------------------------------------------------------
#   - Uses `results_storage`, which contains:
#       * One row per test observation from Step 1 (full initial model),
#         for each method and each of the 30 repetitions.
#
#   For each method m:
#     - Subset results_storage by Method == m.
#     - Search thresholds from 0.05 to 0.95 in increments of 0.01.
#     - For each threshold th:
#         * Convert probabilities to class labels ("CR" vs "CS") using th.
#         * Compute F1 score via confusionMatrix (positive class = CR).
#     - Select the threshold that maximizes F1:
#         * Record Best_Threshold and Max_F1 in `threshold_table`.
#
# ------------------------------------------------------------------------------
# FINAL PERFORMANCE METRICS (PER ITERATION, FULL INITIAL MODEL)
# ------------------------------------------------------------------------------
#   - For each method m and each iteration i = 1..30:
#       * Extract test probabilities and true labels from results_storage
#         for that (m, i).
#       * Compute ROC AUC.
#       * Apply the method-specific Best_Threshold to obtain class labels.
#       * Compute confusion-matrix metrics:
#           - Accuracy
#           - Sensitivity (Recall for CR)
#           - Specificity
#           - Precision
#           - F1
#       * Store in `final_metrics` with columns:
#           Iteration, Method, Model_Type = "Init", AUC, Accuracy,
#           Sensitivity, Specificity, Precision, F1.
#
# ------------------------------------------------------------------------------
# SUMMARY STATISTICS (OVER 30 REPS, FULL INITIAL MODEL)
# ------------------------------------------------------------------------------
#   - From `final_metrics`, for each method m:
#       * Compute Mean and SD of:
#           - AUC
#           - Accuracy
#           - Sensitivity
#           - Specificity
#           - Precision
#           - F1
#       * Saved in `summary_stats`.
#
#   - Note: In this Task 2 code, no PRC / AUPRC is computed.
#
# ------------------------------------------------------------------------------
# VARIABLE IMPORTANCE SUMMARIES (FULL INITIAL MODEL, STEP 1)
# ------------------------------------------------------------------------------
#   - vip_storage:
#       * Raw, scaled (0–100) importance values for each variable,
#         per repetition, per method at Step 1 only (full initial model).
#
#   - vip_aggregated:
#       * From vip_storage, group by Method and Variable:
#           - Mean_Importance
#           - SD_Importance
#       * Sorted by Method, then descending Mean_Importance.
#       * Printed to console per method and exported to:
#           - Task2_Variable_Importance_Aggregated_Master.csv
#           - Task2_VIP_Aggregated_<Method>.csv (one file per method)
#
# ------------------------------------------------------------------------------
# BACKWARD ELIMINATION HISTORY
# ------------------------------------------------------------------------------
#   - history_df:
#       * For each method and elimination step:
#           - Method
#           - Step
#           - Num_Vars_In_Model
#           - Mean_AUC (over 30 reps at that step)
#           - Removed_Variable
#           - Removed_Var_Importance (mean scaled importance)
#       * Exported as:
#           - Task2_Backward_Elimination_History.csv
#
#   - step_details_df (kept in R session, not exported here):
#       * Full Mean_Importance profile (all variables) for each step/method.
#
# ------------------------------------------------------------------------------
# EXPORTED CSV FILES
# ------------------------------------------------------------------------------
#   - Task2_Raw_Predictions.csv
#       * Test-set probabilities and true labels for the full initial model
#         (Step 1) across all 30 reps and all methods.
#
#   - Task2_Variable_Importance_Raw.csv
#       * All per-rep, per-variable scaled importance values (Step 1).
#
#   - Task2_Variable_Importance_Aggregated_Master.csv
#       * Master VIP table: Method × Variable with Mean_Importance & SD_Importance.
#
#   - Task2_Metrics_Per_Iteration.csv
#       * Final AUC + confusion-matrix metrics per Method × Iteration using
#         the optimized thresholds.
#
#   - Task2_Summary_Stats.csv
#       * Mean & SD of performance metrics over 30 reps per method.
#
#   - Task2_Backward_Elimination_History.csv
#       * Step-by-step elimination path (Mean AUC + removed variable) per method.
#
#   - Task2_VIP_Aggregated_<Method>.csv
#       * Separate, per-method variable importance tables for the full initial model.
################################################################################

# ==============================================================================
# 1. LIBRARIES & SETUP
# ==============================================================================
# Install packages if missing
# install.packages(c("caret", "dplyr", "pROC", "randomForest", "xgboost", "gbm", "PRROC", "vip"))

library(caret)
library(dplyr)
library(pROC)
library(randomForest)
library(xgboost)
library(gbm)
library(PRROC)
library(vip) # Added for safety

set.seed(1122) # Reproducibility

# ==============================================================================
# 2. Helper function
# ==============================================================================
# Ensure mydat_task1 exists from previous steps
if(!exists("mydat_task1")) stop("mydat_task1 is missing. Please run Data Preparation first.")

mydat_init <- mydat_task1[,c(1,5:ncol(mydat_task1))]

# Helper function to prepare data for XGBoost (requires numeric matrix)
make_xgb_matrix <- function(df, target_col="Outcome") {
  dummy <- dummyVars(formula = as.formula(paste("~ . -", target_col)), data = df)
  pred_mat <- predict(dummy, newdata = df)
  return(pred_mat)
}

# ==============================================================================
# 3. BACKWARD ELIMINATION LOOP
# ==============================================================================
methods <- c("LogReg", "RF", "GBM", "XGBoost")
n_reps <- 30

# --- FIX: Initialize Storage Objects Here ---
history_df <- data.frame()      # Stores Step-level summary (Mean AUC, Removed Var)
step_details_df <- data.frame() # Stores detailed Importance for every var at every step
vip_storage <- data.frame()     # Stores Full Model Importance (Step 1)
results_storage <- data.frame() # Stores Full Model Predictions (Step 1)

# Define the full list of predictor variables
all_predictors <- setdiff(names(mydat_init), "Outcome")

cat("Starting Backward Elimination Task...\n")

for(method in methods) {
  cat("\n================================================\n")
  cat("Processing Method:", method, "\n")
  cat("================================================\n")
  
  # Initialize variable set with ALL predictors
  current_vars <- all_predictors
  step_count <- 1
  
  # Keep looping until we finish the step with 1 variable
  while(length(current_vars) >= 1) {
    
    cat("  Step", step_count, "| Vars remaining:", length(current_vars), "...")
    
    # Storage for 30 replications in this specific step
    step_aucs <- numeric(n_reps)
    step_imps <- data.frame()
    
    for(i in 1:n_reps) {
      # 1. Create Split (80/20)
      trainIndex <- createDataPartition(mydat_init$Outcome, p = 0.80, list = FALSE, times = 1)
      
      # 2. Subset data to ONLY current variables + Outcome
      cols_to_keep <- c("Outcome", current_vars)
      curr_train <- mydat_init[trainIndex, cols_to_keep, drop = FALSE]
      curr_test  <- mydat_init[-trainIndex, cols_to_keep, drop = FALSE]
      
      true_outcomes <- curr_test$Outcome
      probs <- NULL
      imp_df <- NULL
      
      # --- A. Logistic Regression ---
      if(method == "LogReg") {
        fit <- glm(Outcome ~ ., data = curr_train, family = "binomial")
        probs <- predict(fit, newdata = curr_test, type = "response")
        
        tryCatch({
          raw_imp <- varImp(fit)
          if(nrow(raw_imp) > 0) {
            imp_df <- data.frame(Variable = rownames(raw_imp), Importance = raw_imp$Overall)
          } else {
            imp_df <- data.frame(Variable = current_vars, Importance = abs(summary(fit)$coefficients[-1, "z value"]))
          }
        }, error = function(e) {
          imp_df <- data.frame(Variable = current_vars, Importance = 1)
        })
      }
      
      # --- B. Random Forest ---
      if(method == "RF") {
        fit <- randomForest(Outcome ~ ., data = curr_train, ntree=500)
        probs <- predict(fit, newdata = curr_test, type = "prob")[, "CISPLATIN RESISTANT"]
        
        raw_imp <- importance(fit)
        imp_df <- data.frame(Variable = rownames(raw_imp), Importance = raw_imp[, "MeanDecreaseGini"])
      }
      
      # --- C. Gradient Boosting (GBM) ---
      if(method == "GBM") {
        curr_train_gbm <- curr_train
        curr_train_gbm$Outcome <- ifelse(curr_train_gbm$Outcome == "CISPLATIN RESISTANT", 1, 0)
        
        capture.output({
          fit <- gbm(Outcome ~ ., data = curr_train_gbm, distribution = "bernoulli", 
                     n.trees = 100, interaction.depth = 3, shrinkage = 0.1, cv.folds = 0)
        })
        probs <- predict(fit, newdata = curr_test, n.trees = 100, type = "response")
        
        raw_imp <- summary(fit, plotit = FALSE)
        imp_df <- data.frame(Variable = raw_imp$var, Importance = raw_imp$rel.inf)
      }
      
      # --- D. XGBoost ---
      if(method == "XGBoost") {
        train_x <- make_xgb_matrix(curr_train)
        test_x <- make_xgb_matrix(curr_test)
        train_y <- ifelse(curr_train$Outcome == "CISPLATIN RESISTANT", 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest <- xgb.DMatrix(data = test_x)
        params <- list(objective = "binary:logistic", eval_metric = "logloss")
        
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 50)
        })
        probs <- predict(fit, dtest)
        
        if(length(current_vars) == 1) {
          imp_df <- data.frame(Variable = current_vars, Importance = 100)
        } else {
          raw_imp <- xgb.importance(model = fit)
          imp_df <- data.frame(Variable = raw_imp$Feature, Importance = raw_imp$Gain)
        }
      }
      
      # --- Calculate AUC ---
      roc_obj <- roc(true_outcomes, probs, levels=c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"), direction="<", quiet=TRUE)
      step_aucs[i] <- as.numeric(auc(roc_obj))
      
      # --- FIX: Save Predictions for Step 1 (Full Model) ONLY ---
      if(step_count == 1) {
        tmp_res <- data.frame(
          Iteration = i,
          Method = method,
          Prob = probs,
          True_Label = true_outcomes
        )
        results_storage <- rbind(results_storage, tmp_res)
      }
      
      # --- Process Importance (Scale 0-100) ---
      full_imp_template <- data.frame(Variable = current_vars)
      
      if(!is.null(imp_df)) {
        merged_imp <- merge(full_imp_template, imp_df, by="Variable", all.x=TRUE)
        merged_imp$Importance[is.na(merged_imp$Importance)] <- 0 
      } else {
        merged_imp <- full_imp_template
        merged_imp$Importance <- 0
      }
      
      max_val <- max(merged_imp$Importance, na.rm=TRUE)
      if(max_val > 0) {
        merged_imp$Importance <- (merged_imp$Importance / max_val) * 100
      } else {
        merged_imp$Importance <- 0
      }
      
      step_imps <- rbind(step_imps, merged_imp)
      
    } # End 30 reps
    
    # --- FIX: Save Variable Importance for Step 1 (Full Model) ONLY ---
    if(step_count == 1) {
      step1_vip <- step_imps
      step1_vip$Method <- method
      vip_storage <- rbind(vip_storage, step1_vip)
    }
    
    # --- AGGREGATION ---
    mean_auc <- mean(step_aucs, na.rm=TRUE)
    
    agg_imp <- step_imps %>%
      group_by(Variable) %>%
      summarise(Mean_Importance = mean(Importance, na.rm=TRUE)) %>%
      arrange(Mean_Importance) 
    
    var_to_remove <- as.character(agg_imp$Variable[1])
    min_imp_val   <- agg_imp$Mean_Importance[1]
    
    # --- SAVE HISTORY ---
    tmp_details <- agg_imp
    tmp_details$Method <- method
    tmp_details$Step <- step_count
    tmp_details$Num_Vars_In_Model <- length(current_vars)
    step_details_df <- rbind(step_details_df, tmp_details)
    
    tmp_hist <- data.frame(
      Method = method,
      Step = step_count,
      Num_Vars_In_Model = length(current_vars),
      Mean_AUC = mean_auc,
      Removed_Variable = var_to_remove,
      Removed_Var_Importance = min_imp_val
    )
    history_df <- rbind(history_df, tmp_hist)
    
    cat(" Mean AUC:", round(mean_auc, 4), "| Removed:", var_to_remove, "\n")
    
    # --- UPDATE FOR NEXT STEP ---
    if(length(current_vars) > 1) {
      current_vars <- setdiff(current_vars, var_to_remove)
    } else {
      break
    }
    step_count <- step_count + 1
  } # End While Loop
  
} # End Method Loop

# ==============================================================================
# 4. THRESHOLD OPTIMIZATION (Pooled Data)
# ==============================================================================
cat("\nOptimizing thresholds on pooled data (Step 1)...\n")

get_f1 <- function(probs, truth, threshold) {
  if(threshold <= 0) threshold <- 0.001
  if(threshold >= 1) threshold <- 0.999
  preds <- factor(ifelse(probs >= threshold, "CISPLATIN RESISTANT", "CISPLATIN SENSITIVE"),
                  levels = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"))
  cm <- confusionMatrix(preds, truth, positive = "CISPLATIN RESISTANT")
  return(cm$byClass["F1"])
}

if(nrow(results_storage) == 0) stop("Error: results_storage is empty. Logic error in loop.")

unique_methods <- unique(results_storage$Method)
threshold_table <- data.frame(Method = unique_methods, Best_Threshold = NA, Max_F1 = NA)

for(r in 1:nrow(threshold_table)) {
  m <- threshold_table$Method[r]
  sub_dat <- subset(results_storage, Method == m)
  
  thresholds <- seq(0.05, 0.95, by = 0.01)
  f1_scores <- sapply(thresholds, function(th) get_f1(sub_dat$Prob, sub_dat$True_Label, th))
  
  best_idx <- which.max(f1_scores)
  threshold_table$Best_Threshold[r] <- thresholds[best_idx]
  threshold_table$Max_F1[r] <- f1_scores[best_idx]
}

print(threshold_table)

# ==============================================================================
# 5. CALCULATE PERFORMANCE METRICS (Per Iteration)
# ==============================================================================
final_metrics <- data.frame()

cat("\nCalculating metrics per iteration...\n")

# Using n_reps (30) defined at the top
for(i in 1:n_reps) {
  for(r in 1:nrow(threshold_table)) {
    curr_meth <- threshold_table$Method[r]
    curr_thresh <- threshold_table$Best_Threshold[r]
    
    dat <- subset(results_storage, Iteration == i & Method == curr_meth)
    
    # AUC
    roc_obj <- roc(dat$True_Label, dat$Prob, levels=c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"), direction="<", quiet=TRUE)
    auc_val <- as.numeric(auc(roc_obj))
    
    # Confusion Matrix Metrics
    preds <- factor(ifelse(dat$Prob >= curr_thresh, "CISPLATIN RESISTANT", "CISPLATIN SENSITIVE"),
                    levels = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"))
    cm <- confusionMatrix(preds, dat$True_Label, positive = "CISPLATIN RESISTANT")
    
    metrics_row <- data.frame(
      Iteration = i,
      Method = curr_meth,
      Model_Type = "Init",
      AUC = auc_val,
      Accuracy = cm$overall["Accuracy"],
      Sensitivity = cm$byClass["Sensitivity"],
      Specificity = cm$byClass["Specificity"],
      Precision = cm$byClass["Precision"],
      F1 = cm$byClass["F1"]
    )
    final_metrics <- rbind(final_metrics, metrics_row)
  }
}

# ==============================================================================
# 6. SUMMARY STATISTICS (Mean & SD)
# ==============================================================================
# --- A. Performance Metrics Summary ---
summary_stats <- final_metrics %>%
  group_by(Method) %>%
  summarise(
    AUC_Mean = mean(AUC, na.rm=TRUE), AUC_SD = sd(AUC, na.rm=TRUE),
    Acc_Mean = mean(Accuracy, na.rm=TRUE), Acc_SD = sd(Accuracy, na.rm=TRUE),
    Sens_Mean = mean(Sensitivity, na.rm=TRUE), Sens_SD = sd(Sensitivity, na.rm=TRUE),
    Spec_Mean = mean(Specificity, na.rm=TRUE), Spec_SD = sd(Specificity, na.rm=TRUE),
    Prec_Mean = mean(Precision, na.rm=TRUE), Prec_SD = sd(Precision, na.rm=TRUE),
    F1_Mean = mean(F1, na.rm=TRUE), F1_SD = sd(F1, na.rm=TRUE)
  )
print("Performance Summary:")
print(summary_stats)

# --- B. Variable Importance Aggregation (PER METHOD) ---
# Group by Method and Variable, then calculate Mean and SD of Importance
vip_aggregated <- vip_storage %>%
  group_by(Method, Variable) %>%
  summarise(
    Mean_Importance = mean(Importance, na.rm = TRUE),
    SD_Importance = sd(Importance, na.rm = TRUE),
    .groups = "drop" 
  ) %>%
  arrange(Method, desc(Mean_Importance)) # Sort by Method, then by Importance

# Loop to Print Tables for EACH Method (showing ALL variables)
unique_methods_vip <- unique(vip_aggregated$Method)

for(m in unique_methods_vip) {
  cat("\n=======================================================\n")
  cat("Variable Importance List: ", m, "(All Variables - Full Init Model)\n")
  cat("=======================================================\n")
  
  # Filter for current method
  curr_vip_table <- subset(vip_aggregated, Method == m)
  
  # Print the ENTIRE table by setting n=Inf
  print(curr_vip_table, row.names = FALSE, n = Inf) 
}

# ==============================================================================
# 7. EXPORT FILES
# ==============================================================================
write.csv(results_storage, "Task2_Raw_Predictions.csv", row.names=FALSE)
write.csv(vip_storage, "Task2_Variable_Importance_Raw.csv", row.names=FALSE) 
write.csv(vip_aggregated, "Task2_Variable_Importance_Aggregated_Master.csv", row.names=FALSE)
write.csv(final_metrics, "Task2_Metrics_Per_Iteration.csv", row.names=FALSE)
write.csv(summary_stats, "Task2_Summary_Stats.csv", row.names=FALSE)
write.csv(history_df, "Task2_Backward_Elimination_History.csv", row.names=FALSE)

# --- Export Separate VIP Files per Method ---
for(m in unique_methods_vip) {
  curr_vip_table <- subset(vip_aggregated, Method == m)
  fname <- paste0("Task2_VIP_Aggregated_", m, ".csv")
  write.csv(curr_vip_table, fname, row.names = FALSE)
}

cat("\nTask 2 Complete. Files saved (including separate VIP tables).\n")

################################################################################
# Task 3: CS vs CR – Backward Elimination with Step-Level Threshold Optimization
#
# Dependencies / Input:
#   - Assumes `mydat_init` has already been created from Task 1 / Task 2:
#       * CS vs CR subset only (CISPLATIN SENSITIVE vs CISPLATIN RESISTANT)
#       * Missingness imputed (missForest)
#       * Numeric predictors standardized (z-score)
#       * mydat_init contains Outcome + initial predictors, with:
#           Outcome ∈ {CISPLATIN SENSITIVE, CISPLATIN RESISTANT}
#
# Models considered:
#   - Logistic Regression (glm, binomial)
#   - Random Forest (ntree = 500)
#   - Gradient Boosting (GBM; distribution = "bernoulli",
#                        n.trees = 100, interaction.depth = 3, shrinkage = 0.1)
#   - XGBoost (binary:logistic, tuned parameters, nrounds = 100)
#
# Overall goals of this script:
#   1) Starting from the full initial predictor set, perform model-specific
#      backward elimination using variable importance + AUC as tracking metrics:
#        - For each method, repeatedly:
#            * Evaluate model performance (AUC) using 30 repeated 80/20 splits.
#            * Compute and aggregate variable importance across the 30 reps.
#            * Remove the least important variable.
#          Continue until only one predictor remains.
#
#   2) For every Method × Step (subset size):
#        - Pool all test-set probabilities and true labels across the 30
#          replications for that Method × Step.
#        - Use the pooled predictions to find a single F1-maximizing
#          decision threshold (Best_Threshold) for that Method × Step.
#
#   3) Using the step-level thresholds:
#        - For each Method × Step × Iteration:
#            * Apply the corresponding Best_Threshold to convert probabilities
#              into class labels (CR vs CS).
#            * Compute per-iteration performance metrics (AUC, Accuracy,
#              Sensitivity, Specificity, Precision, F1).
#        - Summarize metrics for each Method × Step across 30 reps.
#        - Identify, for each method, the “best subset” (Step) achieving the
#          highest mean AUC, and report the associated metrics.
#
# ------------------------------------------------------------------------------
# BACKWARD ELIMINATION (PER METHOD)
# ------------------------------------------------------------------------------
#   Methods: LogReg, RF, GBM, XGBoost
#   Repetitions per step: n_reps = 30
#
#   For each method m:
#     - current_vars <- all predictors in mydat_init except Outcome.
#     - step_count <- 1
#     - While length(current_vars) >= 1:
#
#         1) For i = 1..30 (repetitions):
#              * Stratified 80/20 split on Outcome using mydat_init.
#              * Keep only Outcome + current_vars in train/test.
#              * Fit model m on curr_train, predict probabilities on curr_test
#                for "CISPLATIN RESISTANT".
#              * Compute ROC AUC for that repetition and store in step_aucs[i].
#              * Compute variable importance for that fitted model:
#                   - LogReg: varImp or |z-value| of coefficients.
#                   - RF: MeanDecreaseGini from randomForest::importance.
#                   - GBM: rel.inf from gbm::summary.
#                   - XGBoost: Gain from xgb.importance (if >1 variable).
#              * For each repetition, construct a complete importance vector
#                over current_vars:
#                   - Merge raw importance with full variable list.
#                   - Replace missing values with 0.
#                   - Rescale so that max importance = 100 for that repetition.
#              * Append this scaled importance to step_imps.
#
#              * Save test-set predictions for this Method × Step × Iteration
#                in `predictions_df`:
#                   - Columns: Method, Step, Iteration, Num_Vars_In_Model,
#                     True_Label, Prob.
#
#         2) After 30 reps (current step for this method):
#              * Mean AUC for this step:
#                   mean_auc <- mean(step_aucs, na.rm = TRUE)
#
#              * Aggregate variable importance over 30 reps:
#                   agg_imp <- step_imps %>%
#                              group_by(Variable) %>%
#                              summarise(Mean_Importance = mean(Importance,
#                                                                na.rm = TRUE)) %>%
#                              arrange(Mean_Importance)
#
#              * Identify the least important variable to remove:
#                   var_to_remove <- agg_imp$Variable[1]
#                   min_imp_val   <- agg_imp$Mean_Importance[1]
#
#              * Record detailed importance and elimination history:
#                   - step_details_df:
#                        Variable-level Mean_Importance for this step/method
#                        (plus Step and Num_Vars_In_Model).
#                   - history_df:
#                        Method, Step, Num_Vars_In_Model,
#                        Mean_AUC = mean_auc,
#                        Removed_Variable = var_to_remove,
#                        Removed_Var_Importance = min_imp_val.
#
#              * If more than one variable remains:
#                   - Remove var_to_remove from current_vars
#                   - step_count <- step_count + 1
#                Else:
#                   - Stop backward elimination loop for this method.
#
#   Notes:
#     - The elimination *criterion* is the smallest mean scaled importance,
#       not AUC directly. Mean AUC per step is tracked for reference and
#       exported in history_df.
#
# ------------------------------------------------------------------------------
# STEP-LEVEL THRESHOLD OPTIMIZATION
# ------------------------------------------------------------------------------
#   - Uses `predictions_df`, which contains:
#       * One row per test observation from every Method × Step × Iteration
#         (30 replications per step).
#
#   For each Method m and Step s:
#     - Subset predictions_df by Method == m and Step == s.
#     - Pool all rows (all 30 iterations) for that Method × Step.
#     - Search thresholds from 0.05 to 0.95 in increments of 0.01.
#     - For each threshold th:
#         * Convert probabilities to class labels ("CR" vs "CS") using th.
#         * Compute F1 via confusionMatrix (positive class = CR).
#     - Select the threshold that maximizes F1:
#         * Record Best_Threshold and Max_F1 in `threshold_table` with columns:
#             Method, Step, Best_Threshold, Max_F1.
#
# ------------------------------------------------------------------------------
# PER-ITERATION METRICS USING STEP-LEVEL THRESHOLDS
# ------------------------------------------------------------------------------
#   - For each Method m, Step s, and Iteration i:
#       * Extract predictions from predictions_df for that (m, s, i).
#       * Compute ROC AUC (threshold-free).
#       * Look up Best_Threshold for (m, s) from threshold_table.
#       * Apply this Best_Threshold to obtain class labels ("CR" vs "CS").
#       * Compute confusion-matrix metrics:
#           - Accuracy
#           - Sensitivity (Recall for CR)
#           - Specificity
#           - Precision
#           - F1
#       * Store in `metrics_step_iter` with columns:
#           Method, Step, Iteration, Num_Vars_In_Model,
#           Best_Threshold, AUC, Accuracy, Sensitivity,
#           Specificity, Precision, F1.
#
# ------------------------------------------------------------------------------
# SUMMARY STATISTICS BY STEP & BEST SUBSET
# ------------------------------------------------------------------------------
#   - From `metrics_step_iter`, for each Method × Step:
#       * Compute Mean and SD of:
#           - AUC, Accuracy, Sensitivity, Specificity, Precision, F1.
#       * Compute the mean Best_Threshold across iterations (Thr).
#       * Save in `metrics_by_step` with columns:
#           Method, Step, Num_Vars_In_Model,
#           AUC_m, AUC_sd,
#           Acc_m, Acc_sd,
#           Sens_m, Sens_sd,
#           Spec_m, Spec_sd,
#           Prec_m, Prec_sd,
#           F1_m, F1_sd,
#           Thr.
#
#   - Best subset selection:
#       * For each method m, identify the Step with the highest mean AUC (AUC_m).
#       * Save the corresponding row from metrics_by_step into
#         `best_subset_metrics`, with:
#           Method, Best_Step, Num_Vars_In_Best_Subset,
#           AUC_m, AUC_sd, Acc_m, Acc_sd, Sens_m, Sens_sd,
#           Spec_m, Spec_sd, Prec_m, Prec_sd, F1_m, F1_sd, Thr.
#
# ------------------------------------------------------------------------------
# EXPORTED CSV FILES
# ------------------------------------------------------------------------------
#   - Task3_Elimination_History_Summary.csv
#       * history_df: Step-by-step elimination path (Mean AUC + removed variable)
#         per method.
#
#   - Task3_Variable_Ranks_Per_Step.csv
#       * step_details_df: Mean_Importance profiles for every Method × Step.
#
#   - Task3_All_Predictions_By_Step.csv
#       * predictions_df: all test-set probabilities and true labels
#         for every Method × Step × Iteration.
#
#   - Task3_Step_Level_Thresholds.csv
#       * threshold_table: Best_Threshold and Max_F1 for each Method × Step.
#
#   - Task3_Metrics_Per_Step_Per_Iter.csv
#       * metrics_step_iter: AUC + confusion-matrix metrics per Method × Step ×
#         Iteration, using the step-level thresholds.
#
#   - Task3_Metrics_By_Step_Summary.csv
#       * metrics_by_step: Mean ± SD of metrics across 30 reps for each
#         Method × Step, plus Thr.
#
#   - Task3_Best_Subset_Metrics.csv
#       * best_subset_metrics: one row per method summarizing metrics at the
#         best subset (highest AUC_m).
################################################################################

# ==============================================================================
# 1. LIBRARIES & SETUP
# ==============================================================================
library(caret)
library(dplyr)
library(pROC)
library(randomForest)
library(xgboost)
library(gbm)
library(PRROC)
library(vip)

set.seed(1122) # Reproducibility

# ==============================================================================
# 2. DATA LOADING & PREPROCESSING
# ==============================================================================

# Assume mydat_init already loaded & preprocessed (imputed, scaled, CS/CR subset)
# If needed, uncomment these lines and adjust path:
# mydat_init <- read.csv("mydat_init.csv", row.names = 1)
# names(mydat_init) <- make.names(names(mydat_init))

# Ensure Outcome is a factor with correct levels
levels_vec <- c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT")
mydat_init$Outcome <- factor(mydat_init$Outcome, levels = levels_vec)

# Full predictor set
all_predictors <- setdiff(names(mydat_init), "Outcome")

# Helper for XGBoost Matrix
make_xgb_matrix <- function(df, target_col="Outcome") {
  dummy <- dummyVars(formula = as.formula(paste("~ . -", target_col)), data = df)
  pred_mat <- predict(dummy, newdata = df)
  return(pred_mat)
}

# ==============================================================================
# 3. BACKWARD ELIMINATION LOOP
# ==============================================================================
methods <- c("LogReg", "RF", "GBM", "XGBoost")
n_reps <- 30

# Dataframes to store results
history_df       <- data.frame()  # Step-level summary (Mean AUC, Removed Var)
step_details_df  <- data.frame()  # Variable importance per step
predictions_df   <- data.frame()  # ALL predictions per Method × Step × Iteration

cat("Starting Backward Elimination Task...\n")

for(method in methods) {
  cat("\n================================================\n")
  cat("Processing Method:", method, "\n")
  cat("================================================\n")
  
  # Initialize variable set with ALL predictors
  current_vars <- all_predictors
  step_count   <- 1
  
  # Keep looping until we finish the step with 1 variable
  while(length(current_vars) >= 1) {
    
    cat("  Step", step_count, "| Vars remaining:", length(current_vars), "...\n")
    
    # Storage for 30 replications in this specific step
    step_aucs <- numeric(n_reps)
    step_imps <- data.frame()
    
    for(i in 1:n_reps) {
      # 1. Create Split (80/20)
      trainIndex <- createDataPartition(mydat_init$Outcome, p = 0.80,
                                        list = FALSE, times = 1)
      
      # 2. Subset data to ONLY current variables + Outcome
      cols_to_keep <- c("Outcome", current_vars)
      curr_train   <- mydat_init[trainIndex, cols_to_keep, drop = FALSE]
      curr_test    <- mydat_init[-trainIndex, cols_to_keep, drop = FALSE]
      
      true_outcomes <- curr_test$Outcome
      probs   <- NULL
      imp_df  <- NULL
      
      # --- A. Logistic Regression ---
      if(method == "LogReg") {
        fit   <- glm(Outcome ~ ., data = curr_train, family = "binomial")
        probs <- predict(fit, newdata = curr_test, type = "response")
        
        tryCatch({
          raw_imp <- varImp(fit)
          if(nrow(raw_imp) > 0) {
            imp_df <- data.frame(Variable = rownames(raw_imp),
                                 Importance = raw_imp$Overall)
          } else {
            imp_df <- data.frame(
              Variable   = current_vars,
              Importance = abs(summary(fit)$coefficients[-1, "z value"])
            )
          }
        }, error = function(e) {
          imp_df <- data.frame(Variable = current_vars, Importance = 1)
        })
      }
      
      # --- B. Random Forest ---
      if(method == "RF") {
        fit   <- randomForest(Outcome ~ ., data = curr_train, ntree = 500)
        probs <- predict(fit, newdata = curr_test,
                         type = "prob")[, "CISPLATIN RESISTANT"]
        
        raw_imp <- importance(fit)
        imp_df  <- data.frame(Variable = rownames(raw_imp),
                              Importance = raw_imp[, "MeanDecreaseGini"])
      }
      
      # --- C. Gradient Boosting (GBM) ---
      if(method == "GBM") {
        curr_train_gbm <- curr_train
        curr_train_gbm$Outcome <- ifelse(curr_train_gbm$Outcome ==
                                           "CISPLATIN RESISTANT", 1, 0)
        
        capture.output({
          fit <- gbm(Outcome ~ ., data = curr_train_gbm,
                     distribution = "bernoulli", 
                     n.trees = 100, interaction.depth = 3,
                     shrinkage = 0.1, cv.folds = 0)
        })
        probs <- predict(fit, newdata = curr_test,
                         n.trees = 100, type = "response")
        
        raw_imp <- summary(fit, plotit = FALSE)
        imp_df  <- data.frame(Variable = raw_imp$var,
                              Importance = raw_imp$rel.inf)
      }
      
      # --- D. XGBoost (TUNED PARAMETERS) ---
      if(method == "XGBoost") {
        train_x <- make_xgb_matrix(curr_train)
        test_x  <- make_xgb_matrix(curr_test)
        train_y <- ifelse(curr_train$Outcome == "CISPLATIN RESISTANT", 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest  <- xgb.DMatrix(data = test_x)
        
        params <- list(
          objective        = "binary:logistic", 
          eval_metric      = "logloss",
          max_depth        = 9,
          eta              = 0.1,
          gamma            = 0,
          colsample_bytree = 0.8,
          min_child_weight = 1,
          subsample        = 0.8
        )
        
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 100)
        })
        probs <- predict(fit, dtest)
        
        if(length(current_vars) == 1) {
          imp_df <- data.frame(Variable = current_vars, Importance = 100)
        } else {
          raw_imp <- xgb.importance(model = fit)
          imp_df  <- data.frame(Variable = raw_imp$Feature,
                                Importance = raw_imp$Gain)
        }
      }
      
      # --- Calculate AUC (threshold-free) ---
      roc_obj <- roc(true_outcomes, probs,
                     levels = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"),
                     direction = "<", quiet = TRUE)
      step_aucs[i] <- as.numeric(auc(roc_obj))
      
      # --- Save Predictions for this Step × Iteration ---
      tmp_pred <- data.frame(
        Method            = method,
        Step              = step_count,
        Iteration         = i,
        Num_Vars_In_Model = length(current_vars),
        True_Label        = true_outcomes,
        Prob              = probs
      )
      predictions_df <- rbind(predictions_df, tmp_pred)
      
      # --- Process Importance (Scale 0-100) ---
      full_imp_template <- data.frame(Variable = current_vars)
      
      if(!is.null(imp_df)) {
        merged_imp <- merge(full_imp_template, imp_df,
                            by = "Variable", all.x = TRUE)
        merged_imp$Importance[is.na(merged_imp$Importance)] <- 0
      } else {
        merged_imp <- full_imp_template
        merged_imp$Importance <- 0
      }
      
      max_val <- max(merged_imp$Importance, na.rm = TRUE)
      if(max_val > 0) {
        merged_imp$Importance <- (merged_imp$Importance / max_val) * 100
      } else {
        merged_imp$Importance <- 0
      }
      
      step_imps <- rbind(step_imps, merged_imp)
    } # End 30 reps
    
    # --- AGGREGATION FOR THIS STEP ---
    mean_auc <- mean(step_aucs, na.rm = TRUE)
    
    agg_imp <- step_imps %>%
      group_by(Variable) %>%
      summarise(Mean_Importance = mean(Importance, na.rm = TRUE),
                .groups = "drop") %>%
      arrange(Mean_Importance) # Sort Low to High
    
    var_to_remove <- as.character(agg_imp$Variable[1])
    min_imp_val   <- agg_imp$Mean_Importance[1]
    
    # --- SAVE VARIABLE IMPORTANCE DETAILS ---
    tmp_details <- agg_imp
    tmp_details$Method            <- method
    tmp_details$Step              <- step_count
    tmp_details$Num_Vars_In_Model <- length(current_vars)
    step_details_df <- rbind(step_details_df, tmp_details)
    
    # --- SAVE ELIMINATION HISTORY ---
    tmp_hist <- data.frame(
      Method                 = method,
      Step                   = step_count,
      Num_Vars_In_Model      = length(current_vars),
      Mean_AUC               = mean_auc,
      Removed_Variable       = var_to_remove,
      Removed_Var_Importance = min_imp_val
    )
    history_df <- rbind(history_df, tmp_hist)
    
    cat(" Mean AUC:", round(mean_auc, 4), "| Removed:", var_to_remove, "\n")
    
    if(length(current_vars) > 1) {
      current_vars <- setdiff(current_vars, var_to_remove)
    } else {
      break
    }
    
    step_count <- step_count + 1
  } # End While Loop
  
} # End Method Loop

# ==============================================================================
# 4. STEP-LEVEL THRESHOLD OPTIMIZATION (Pooled over 30 reps)
# ==============================================================================

# Helper: F1 for a given threshold
get_f1 <- function(probs, truth, threshold) {
  if(threshold <= 0) threshold <- 0.001
  if(threshold >= 1) threshold <- 0.999
  
  preds <- factor(
    ifelse(probs >= threshold,
           "CISPLATIN RESISTANT", "CISPLATIN SENSITIVE"),
    levels = levels_vec
  )
  
  cm <- confusionMatrix(preds, truth, positive = "CISPLATIN RESISTANT")
  as.numeric(cm$byClass["F1"])
}

threshold_table <- data.frame()  # one row per Method × Step

for(m in methods) {
  m_dat <- subset(predictions_df, Method == m)
  if (nrow(m_dat) == 0) next
  
  steps_m <- sort(unique(m_dat$Step))
  
  for(s in steps_m) {
    sub_dat <- subset(m_dat, Step == s)
    if (nrow(sub_dat) == 0) next
    
    thresholds <- seq(0.05, 0.95, by = 0.01)
    f1_scores <- sapply(thresholds,
                        function(th) get_f1(sub_dat$Prob, sub_dat$True_Label, th))
    
    # Handle NA F1
    f1_scores_safe <- ifelse(is.na(f1_scores), -Inf, f1_scores)
    best_idx <- which.max(f1_scores_safe)
    best_thr <- thresholds[best_idx]
    best_f1  <- f1_scores[best_idx]
    
    threshold_table <- rbind(
      threshold_table,
      data.frame(
        Method        = m,
        Step          = s,
        Best_Threshold= best_thr,
        Max_F1        = best_f1
      )
    )
  }
}

cat("\nStep-level thresholds (pooled over 30 reps):\n")
print(threshold_table)

# ==============================================================================
# 5. PER-ITERATION METRICS USING STEP-LEVEL THRESHOLDS
# ==============================================================================
metrics_step_iter <- data.frame()

for(m in methods) {
  m_dat <- subset(predictions_df, Method == m)
  if(nrow(m_dat) == 0) next
  
  steps_m <- sort(unique(m_dat$Step))
  
  for(s in steps_m) {
    thr_row <- subset(threshold_table, Method == m & Step == s)
    if (nrow(thr_row) == 0) next
    
    thr <- thr_row$Best_Threshold[1]
    
    for(i in 1:n_reps) {
      dat <- subset(m_dat, Step == s & Iteration == i)
      if(nrow(dat) == 0) next
      
      # AUC (threshold-free)
      roc_obj <- roc(dat$True_Label, dat$Prob,
                     levels = levels_vec,
                     direction = "<", quiet = TRUE)
      auc_val <- as.numeric(auc(roc_obj))
      
      # Apply pooled step-level threshold
      preds <- factor(
        ifelse(dat$Prob >= thr,
               "CISPLATIN RESISTANT", "CISPLATIN SENSITIVE"),
        levels = levels_vec
      )
      cm <- confusionMatrix(preds, dat$True_Label,
                            positive = "CISPLATIN RESISTANT")
      
      metrics_row <- data.frame(
        Method            = m,
        Step              = s,
        Iteration         = i,
        Num_Vars_In_Model = unique(dat$Num_Vars_In_Model)[1],
        Best_Threshold    = thr,
        AUC        = auc_val,
        Accuracy   = cm$overall["Accuracy"],
        Sensitivity= cm$byClass["Sensitivity"],
        Specificity= cm$byClass["Specificity"],
        Precision  = cm$byClass["Precision"],
        F1         = cm$byClass["F1"]
      )
      
      metrics_step_iter <- rbind(metrics_step_iter, metrics_row)
    }
  }
}

# ==============================================================================
# 6. SUMMARY STATISTICS BY STEP & BEST SUBSET
# ==============================================================================

metrics_by_step <- metrics_step_iter %>%
  group_by(Method, Step, Num_Vars_In_Model) %>%
  summarise(
    AUC_m   = mean(AUC, na.rm = TRUE),
    AUC_sd  = sd(AUC,  na.rm = TRUE),
    Acc_m   = mean(Accuracy,   na.rm = TRUE),
    Acc_sd  = sd(Accuracy,     na.rm = TRUE),
    Sens_m  = mean(Sensitivity,na.rm = TRUE),
    Sens_sd = sd(Sensitivity,  na.rm = TRUE),
    Spec_m  = mean(Specificity,na.rm = TRUE),
    Spec_sd = sd(Specificity,  na.rm = TRUE),
    Prec_m  = mean(Precision,  na.rm = TRUE),
    Prec_sd = sd(Precision,    na.rm = TRUE),
    F1_m    = mean(F1,         na.rm = TRUE),
    F1_sd   = sd(F1,           na.rm = TRUE),
    Thr     = mean(Best_Threshold, na.rm = TRUE),  # <--- renamed, no SD
    .groups = "drop"
  ) %>%
  arrange(Method, Step)

# Best subset per method (by mean AUC across iterations)
best_subset_metrics <- metrics_by_step %>%
  group_by(Method) %>%
  slice_max(order_by = AUC_m, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  rename(
    Best_Step               = Step,
    Num_Vars_In_Best_Subset = Num_Vars_In_Model
  )

# ==============================================================================
# 7. EXPORT FILES
# ==============================================================================
write.csv(history_df,          "Task3_Elimination_History_Summary.csv", row.names = FALSE)
write.csv(step_details_df,     "Task3_Variable_Ranks_Per_Step.csv",      row.names = FALSE)
write.csv(predictions_df,      "Task3_All_Predictions_By_Step.csv",      row.names = FALSE)
write.csv(threshold_table,     "Task3_Step_Level_Thresholds.csv",        row.names = FALSE)
write.csv(metrics_step_iter,   "Task3_Metrics_Per_Step_Per_Iter.csv",    row.names = FALSE)
write.csv(metrics_by_step,     "Task3_Metrics_By_Step_Summary.csv",      row.names = FALSE)
write.csv(best_subset_metrics, "Task3_Best_Subset_Metrics.csv",          row.names = FALSE)

cat("\nTask 3 Complete. Files saved.\n")




################################################################################
# Task 4: 1X PBS vs No Injection – Multivariate & Univariate Comparison
#
# Dependencies / Input:
#   - Assumes `mydat_imputed` has already been created in the earlier pipeline:
#       * Full in silico dataset with:
#           - Missing values imputed via missForest
#           - Numeric predictors standardized (z-score) in previous steps
#       * Outcome includes at least four levels:
#           - "1X PBS", "No Inj", and two cisplatin response groups (CS/CR)
#
# Purpose:
#   - To assess whether the two “vehicle” conditions, 1X PBS and No Injection,
#     differ meaningfully in their multivariate immunometabolic / immune profile.
#   - If no substantial difference is detected, these two groups can be safely
#     merged into a single “Control” group for downstream Control vs Cancer
#     analyses (Tasks 5–7).
#
# Overall workflow:
#   1) Subset the imputed dataset to only 1X PBS and No Inj.
#   2) Visualize group separation using PCA on the multivariate feature space.
#   3) Perform a global PERMANOVA test (robust MANOVA) to test for
#      multivariate differences between 1X PBS and No Inj.
#   4) Conduct univariate follow-up tests for each feature (one-way ANOVA),
#      reporting feature-wise F statistics, p-values (raw and adjusted),
#      and partial η² effect sizes in a supplementary table (Table S9).
#   5) If results support similarity, merge 1X PBS and No Inj into a single
#      “Control” group and re-label all remaining outcomes as “Cancer”.
#
# ------------------------------------------------------------------------------
# DATA PREPARATION
# ------------------------------------------------------------------------------
#   - Clean column names using make.names for safe formula usage.
#   - Ensure Outcome is a factor.
#   - Create `control_dat` by subsetting mydat_imputed to:
#         Outcome ∈ {"1X PBS", "No Inj"}
#     and dropping unused CS/CR levels.
#   - Remove non-biological demographic / nuisance variables:
#         Gender, Wks.post.inj..time.lapse., Age.at.inj..weeks., Asp
#   - Define:
#         control_matrix: all numeric features used as responses
#         control_groups: 1X PBS vs No Inj factor
#
# ------------------------------------------------------------------------------
# PCA VISUALIZATION (Section 4)
# ------------------------------------------------------------------------------
#   - Fit PCA on `control_matrix` (scaled = TRUE).
#   - Extract PC1 and PC2 scores and bind with group labels.
#   - Generate a scatter plot with 95% confidence ellipses:
#         * Each point colored by group (1X PBS vs No Inj).
#         * Overlapping ellipses suggest minimal multivariate separation.
#
# ------------------------------------------------------------------------------
# PERMANOVA (GLOBAL MULTIVARIATE TEST, Section 5)
# ------------------------------------------------------------------------------
#   - Compute a Euclidean distance matrix on scaled control_matrix:
#         dist_matrix <- vegdist(scale(control_matrix), method = "euclidean")
#   - Run PERMANOVA using adonis2:
#         permanova_res <- adonis2(dist_matrix ~ Group,
#                                  data = data.frame(Group = control_groups),
#                                  permutations = 999)
#   - Hypotheses:
#         H0: No multivariate difference between 1X PBS and No Inj.
#         H1: Multivariate centroids differ between the two groups.
#   - Extract the PERMANOVA p-value for Group:
#         p_val <- permanova_res$`Pr(>F)`[1]
#   - Report interpretation:
#         * If p_val > 0.05:
#             “No significant difference – merging is justified.”
#         * If p_val ≤ 0.05:
#             “Significant difference – merging should be done cautiously.”
#
# ------------------------------------------------------------------------------
# UNIVARIATE FOLLOW-UP (Table S9, Section 6)
# ------------------------------------------------------------------------------
#   - Define an ordered Group factor:
#         Group ∈ {"1X PBS", "No Inj"}
#   - For each numeric feature feat in `feature_cols` (the columns of
#     control_matrix):
#         * Fit one-way ANOVA:
#               fit <- aov(feat ~ Group)
#         * Extract from the ANOVA table:
#               - F_value (F(1, df2) for Group)
#               - P_raw (unadjusted p-value)
#               - df1 (Group df = 1)
#               - df2 (Residual df)
#               - SS_grp (Group sum of squares)
#               - SS_err (Residual sum of squares)
#         * Compute partial η²:
#               partial_eta2 = SS_grp / (SS_grp + SS_err)
#         * Compute group means:
#               "1X PBS (Mean)", "No Inj (Mean)"
#   - Apply multiple testing correction across all features:
#         * Bonferroni-adjusted p-values: P_Bonf
#         * BH-FDR-adjusted p-values:   P_FDR(BH)
#   - Round and format statistics to create Table S9 with columns:
#         Feature,
#         "1X PBS (Mean)", "No Inj (Mean)",
#         F_value, "P (raw)", P_Bonf, "P_FDR(BH)", "partial η²"
#   - Save as:
#         "Table_S9_1xPBS_vs_NoInj_Univariate.csv"
#
#   Interpretation:
#     - PERMANOVA gives a global multivariate test.
#     - Table S9 provides feature-wise descriptive tests with multiple-testing
#       control and effect sizes, allowing inspection of any specific variables
#       that show non-trivial differences between 1X PBS and No Inj.
#
# ------------------------------------------------------------------------------
# GROUP MERGING FOR DOWNSTREAM ANALYSES (Section 7)
# ------------------------------------------------------------------------------
#   - Create `mydat_merged` as a copy of mydat_imputed.
#   - Collapse Outcome levels:
#         * "1X PBS" and "No Inj" → "Control"
#         * All other levels → "Cancer"
#   - Relevel Outcome so that:
#         Outcome ∈ {"Control", "Cancer"} with "Control" as the reference.
#   - Print old vs new Outcome frequency tables to confirm recoding.
#
# ------------------------------------------------------------------------------
# OUTPUTS
# ------------------------------------------------------------------------------
#   - PCA plot object for 1X PBS vs No Inj (visual overlap of ellipses).
#   - PERMANOVA results for the global multivariate test.
#   - Table_S9_1xPBS_vs_NoInj_Univariate.csv:
#       * Supplementary table with per-feature ANOVA results and effect sizes.
#   - mydat_merged:
#       * Dataset with merged Outcome categories (Control vs Cancer) used
#         in Tasks 5–7.
################################################################################
# ==============================================================================
# 1. LIBRARIES
# ==============================================================================
# install.packages(c("vegan", "ggplot2", "dplyr"))
library(vegan)   # For PERMANOVA (Robust multivariate test)
library(ggplot2) # For PCA visualization
library(dplyr)

# ==============================================================================
# 2. LOAD DATA
# ==============================================================================
names(mydat_imputed) <- make.names(names(mydat_imputed))
mydat_imputed$Outcome <- as.factor(mydat_imputed$Outcome)

# ==============================================================================
# 3. PREPARE SUBSET FOR COMPARISON
# ==============================================================================
# Compare "1X PBS" and "No Inj"
control_dat <- subset(mydat_imputed, Outcome %in% c("1X PBS", "No Inj"))
control_dat$Outcome <- droplevels(control_dat$Outcome) # drop CS/CR
control_dat$Gender <- NULL
control_dat$Wks.post.inj..time.lapse. <- NULL
control_dat$Age.at.inj..weeks. <- NULL
control_dat$Asp <- NULL # machine error

# Separate Numeric Data (Predictors) and Group Labels
control_matrix <- control_dat[, setdiff(names(control_dat), c("Outcome", "Gender"))]
control_groups <- control_dat$Outcome

# ==============================================================================
# 4. VISUAL PROOF: PCA PLOT
# ==============================================================================
pca_res <- prcomp(control_matrix, scale. = TRUE)

pca_df <- data.frame(
  PC1 = pca_res$x[,1],
  PC2 = pca_res$x[,2],
  Group = control_groups
)

p <- ggplot(pca_df, aes(x=PC1, y=PC2, color=Group)) +
  geom_point(size=3, alpha=0.8) +
  stat_ellipse(level = 0.95) +
  theme_minimal() +
  labs(title = "PCA: 1X PBS vs No Inj", 
       subtitle = "Overlapping ellipses indicate no significant difference")

print(p)

# ==============================================================================
# 5. STATISTICAL PROOF: PERMANOVA (Robust MANOVA)
# ==============================================================================
set.seed(1122)
dist_matrix <- vegdist(scale(control_matrix), method = "euclidean")
permanova_res <- adonis2(dist_matrix ~ Group,
                         data = data.frame(Group = control_groups),
                         permutations = 999)

cat("\n==========================================================\n")
cat("STATISTICAL TEST RESULTS (1X PBS vs No Inj)\n")
cat("==========================================================\n")
print(permanova_res)

p_val <- permanova_res$`Pr(>F)`[1]

if(p_val > 0.05) {
  cat("\nCONCLUSION: P-value is", p_val, "(> 0.05).\n")
  cat("There is NO significant difference. You are justified in combining them.\n")
} else {
  cat("\nCONCLUSION: P-value is", p_val, "(< 0.05).\n")
  cat("There IS a significant difference. Be careful combining them.\n")
}

# ==============================================================================
# 6. UNIVARIATE FOLLOW-UP: 1X PBS vs No Inj per feature (Table S9)
# ==============================================================================
# Group factor with explicit order
control_dat$Group <- factor(control_dat$Outcome, levels = c("1X PBS", "No Inj"))

# Features to test: all numeric columns used in PERMANOVA
feature_cols <- colnames(control_matrix)

res_list <- lapply(feature_cols, function(feat) {
  y <- control_dat[[feat]]
  
  # One-way ANOVA: feature ~ Group
  fit <- aov(y ~ Group, data = control_dat)
  sm  <- summary(fit)[[1]]
  
  F_val   <- sm["Group", "F value"]
  p_raw   <- sm["Group", "Pr(>F)"]
  df1     <- sm["Group", "Df"]
  df2     <- sm["Residuals", "Df"]
  SS_grp  <- sm["Group", "Sum Sq"]
  SS_err  <- sm["Residuals", "Sum Sq"]
  
  # Partial eta squared
  eta2_p <- SS_grp / (SS_grp + SS_err)
  
  # Group means
  mean_1xPBS <- mean(y[control_dat$Group == "1X PBS"], na.rm = TRUE)
  mean_NoInj <- mean(y[control_dat$Group == "No Inj"],  na.rm = TRUE)
  
  data.frame(
    Feature      = feat,
    Mean_1xPBS   = mean_1xPBS,
    Mean_NoInj   = mean_NoInj,
    df1          = df1,
    df2          = df2,
    F_value      = F_val,
    P_raw        = p_raw,
    Partial_eta2 = eta2_p
  )
})

res_uni <- do.call(rbind, res_list)

# Multiple testing correction (Bonferroni & BH/FDR)
res_uni$P_Bonf   <- p.adjust(res_uni$P_raw, method = "bonferroni")
res_uni$P_FDR_BH <- p.adjust(res_uni$P_raw, method = "BH")

# Optional rounding to look like your Table S9
res_uni$Mean_1xPBS   <- round(res_uni$Mean_1xPBS,  2)
res_uni$Mean_NoInj   <- round(res_uni$Mean_NoInj,  2)
res_uni$F_value      <- round(res_uni$F_value,     2)
res_uni$P_raw        <- signif(res_uni$P_raw,      3)
res_uni$P_Bonf       <- signif(res_uni$P_Bonf,     3)
res_uni$P_FDR_BH     <- signif(res_uni$P_FDR_BH,   3)
res_uni$Partial_eta2 <- round(res_uni$Partial_eta2,3)

# Reorder / rename columns to match Table S9 style
table_S9 <- res_uni[, c("Feature",
                        "Mean_1xPBS","Mean_NoInj",
                        "F_value","P_raw","P_Bonf","P_FDR_BH","Partial_eta2")]

colnames(table_S9) <- c("Feature",
                        "1X PBS (Mean)","No Inj (Mean)",
                        "F_value","P (raw)","P_Bonf","P_FDR(BH)","partial η²")

# Save supplementary table
write.csv(table_S9, "Table_S9_1xPBS_vs_NoInj_Univariate.csv", row.names = FALSE)

cat("\nUnivariate follow-up (Table S9) saved as 'Table_S9_1xPBS_vs_NoInj_Univariate.csv'.\n")

# ==============================================================================
# 7. MERGE GROUPS (Binary Classification: Control vs Cancer)
# ==============================================================================
# Only proceed if you are satisfied with the results above.

mydat_merged <- mydat_imputed

# Combine "1X PBS" and "No Inj" into "Control"
levels(mydat_merged$Outcome)[levels(mydat_merged$Outcome) %in% c("1X PBS", "No Inj")] <- "Control"

# Everything else becomes "Cancer"
levels(mydat_merged$Outcome)[!levels(mydat_merged$Outcome) %in% "Control"] <- "Cancer"

mydat_merged$Outcome <- factor(mydat_merged$Outcome, levels = c("Control", "Cancer"))

cat("\n==========================================================\n")
cat("MERGING COMPLETE\n")
cat("==========================================================\n")
cat("Old Levels:\n")
print(table(mydat$Outcome)) 

cat("\nNew Levels:\n")
print(table(mydat_merged$Outcome))


################################################################################
# Task 5: Control vs Cancer – Full vs Initial Model Comparison
#
# Dependencies / Input:
#   - Assumes `mydat_imputed` has already been created in the earlier pipeline:
#       * Full in silico dataset with:
#           - Missing values imputed via missForest
#           - Numeric predictors standardized (z-score) in previous steps
#       * Outcome includes control-related levels ("1X PBS", "No Inj") and
#         tumor-bearing mice (e.g., CISPLATIN SENSITIVE / RESISTANT).
#
# Data preparation for Task 5:
#   - Construct a merged outcome for binary classification:
#       * Group A: "Control" = {"1X PBS", "No Inj"}
#       * Group B: "Cancer"  = all other Outcome levels
#   - Relevel Outcome so that:
#       Outcome ∈ {"Control", "Cancer"} with "Control" as the reference.
#   - Clean column names with make.names for safe model formulas.
#   - Define two design matrices:
#       * mydat_task5_full:
#            - Full feature set (all available predictors).
#       * mydat_task5_init:
#            - Initial / reduced feature set:
#                Outcome + columns 5:ncol(mydat_merged)
#              (same pattern as in Task 1/2: first 4 columns treated as
#              baseline / non-predictive and dropped).
#
# Models considered:
#   - Logistic Regression (glm, binomial)
#   - Random Forest (ntree = 500)
#   - Gradient Boosting (GBM; distribution = "bernoulli",
#                        n.trees = 100, interaction.depth = 3, shrinkage = 0.1)
#   - XGBoost (binary:logistic, nrounds = 50)
#
# Overall goals of this script:
#   1) Compare Full vs Initial feature sets for predicting Cancer vs Control,
#      using multiple classification models and repeated train/test splits.
#   2) For each Method × Model_Type (Full vs Init), find a single F1-maximizing
#      decision threshold for Cancer detection, based on pooled test-set
#      predictions across 30 replications.
#   3) Evaluate per-iteration performance at the optimized threshold, and
#      summarize mean ± SD metrics across replications.
#   4) Quantify whether the Full model significantly outperforms the Initial
#      model in AUC for each method using paired DeLong’s tests.
#
# ------------------------------------------------------------------------------
# SIMULATION SETUP (Section 3)
# ------------------------------------------------------------------------------
#   - n_iterations = 30.
#   - For each iteration i = 1..30:
#       * Create a stratified 80/20 train/test split on Outcome from
#         mydat_task5_full (Control vs Cancer).
#       * Derive corresponding train/test splits for mydat_task5_init using
#         the same row indices (ensuring paired comparisons between Full and Init).
#       * For each Model_Type ∈ {Full, Init}:
#           - curr_train, curr_test <- appropriate design matrix.
#           - Fit each method:
#               · LogReg: glm(Outcome ~ ., family = binomial).
#               · RF: randomForest(Outcome ~ ., ntree = 500).
#               · GBM: gbm(Outcome ~ ., distribution = "bernoulli",
#                         n.trees = 100, interaction.depth = 3, shrinkage = 0.1).
#               · XGBoost: xgb.train(objective = "binary:logistic",
#                                    eval_metric = "logloss", nrounds = 50).
#           - Always predict P(Y = "Cancer") on the TEST set.
#           - Append to `results_storage`:
#               Iteration, Method, Model_Type, Prob, True_Label.
#
# ------------------------------------------------------------------------------
# THRESHOLD OPTIMIZATION (Section 4)
# ------------------------------------------------------------------------------
#   - Goal: For each Method × Model_Type, find a single decision threshold that
#     maximizes F1 for detecting Cancer.
#
#   - Using `results_storage`:
#       * Unique combinations of Method and Model_Type are stored in `combos`.
#       * For each row in `combos`:
#           - Subset results_storage → sub_dat for that Method × Model_Type.
#           - Search thresholds th ∈ {0.05, 0.06, …, 0.95}.
#           - For each threshold:
#               · Convert Prob to class labels:
#                     Prob ≥ th  → "Cancer"
#                     Prob < th  → "Control"
#               · Compute F1 (positive class = "Cancer") via confusionMatrix.
#           - Record in `combos`:
#               Best_Threshold = argmax F1(th),
#               Max_F1         = max F1(th).
#
#   - Result: A table of F1-optimized thresholds for each Method × Model_Type
#     combination used in downstream metric calculations.
#
# ------------------------------------------------------------------------------
# FINAL PERFORMANCE METRICS (Per Iteration, Section 5)
# ------------------------------------------------------------------------------
#   - For each iteration i and each Method × Model_Type:
#       * Subset results_storage to that Iteration, Method, Model_Type.
#       * Using the corresponding Best_Threshold from `combos`:
#           - Compute ROC AUC:
#                 AUC (Control vs Cancer, higher Prob ⇒ Cancer).
#           - Compute Precision–Recall AUC (PRC) with Cancer as positive:
#                 fg = Prob | True_Label == "Cancer"
#                 bg = Prob | True_Label == "Control"
#                 pr.curve(scores.class0 = fg, scores.class1 = bg).
#           - Apply threshold:
#                 Prob ≥ Best_Threshold → "Cancer"
#                 Prob < Best_Threshold → "Control"
#           - Compute confusion-matrix metrics:
#                 · Accuracy
#                 · Sensitivity (Recall for Cancer)
#                 · Specificity
#                 · Precision
#                 · F1
#       * Append one row per Iteration × Method × Model_Type to `final_metrics`.
#
# ------------------------------------------------------------------------------
# SUMMARY STATISTICS (Mean ± SD over 30 reps, Section 6)
# ------------------------------------------------------------------------------
#   - From `final_metrics`, for each Method × Model_Type:
#       * Compute:
#           - AUC_m,  AUC_sd
#           - F1_m,   F1_sd
#           - Acc_m,  Acc_sd
#           - Sens_m, Sens_sd
#           - Spec_m, Spec_sd
#           - Prec_m, Prec_sd
#       * Store in `summary_stats` and print a summary table:
#           “Task 5 Summary Statistics (Control vs Cancer)”.
#
# ------------------------------------------------------------------------------
# STATISTICAL COMPARISON: DeLong’s Test (Section 7)
# ------------------------------------------------------------------------------
#   - Goal: For each method, test whether Full vs Init AUCs differ
#     significantly across the 30 iterations.
#
#   - For each Method m:
#       * For each iteration i:
#           - Extract Full predictions:
#                 dat_full <- subset(results_storage,
#                                     Method == m,
#                                     Model_Type == "Full",
#                                     Iteration == i)
#           - Extract Init predictions:
#                 dat_init <- subset(results_storage,
#                                     Method == m,
#                                     Model_Type == "Init",
#                                     Iteration == i)
#           - Ensure equal sample sizes for paired ROC curves.
#           - Construct ROC objects:
#                 r_full <- roc(True_Label, Prob, levels = {"Control","Cancer"})
#                 r_init <- roc(True_Label, Prob, levels = {"Control","Cancer"})
#           - Perform paired DeLong test:
#                 roc.test(r_full, r_init, method = "delong", paired = TRUE)
#           - Save p-value into p_values_vec.
#       * Summarize DeLong results for method m:
#           - Median_DeLong_P_Value = median(p_values_vec, na.rm = TRUE).
#           - Pct_Significant_Iterations = 100 × (#(p < 0.05) / n_iterations).
#           - Significance_Consensus:
#                 "Likely Significant" if >50% of iterations have p < 0.05,
#                 otherwise "Not Robust".
#       * Store in `delong_summary`.
#
# ------------------------------------------------------------------------------
# EXPORTED CSV FILES (Section 8)
# ------------------------------------------------------------------------------
#   - Task5_Raw_Testing_Results.csv
#       * results_storage:
#           Iteration, Method, Model_Type, Prob, True_Label.
#
#   - Task5_Performance_Metrics_Per_Iter.csv
#       * final_metrics:
#           Per-iteration metrics (AUC, PRC, Accuracy, Sensitivity,
#           Specificity, Precision, F1) for each Method × Model_Type.
#
#   - Task5_Summary_Performance_Stats.csv
#       * summary_stats:
#           Mean ± SD of metrics across 30 iterations for each Method × Model_Type.
#
#   - Task5_Model_Comparison_DeLong.csv
#       * delong_summary:
#           DeLong test summary comparing Full vs Init AUCs per method,
#           including median p-value and proportion of iterations with
#           significant differences.
################################################################################

################################################################################
# Data preparation for Task 5 (Control vs Cancer)
################################################################################

# We assume 'mydat_imputed' already exists from the initial data loading block
# (Task 1). If not, stop and ask the user to run that part first.
if (!exists("mydat_imputed")) {
  stop("mydat_imputed not found. Please run the initial data preparation (Task 1) first.")
}

# 1. Fresh copy
mydat_merged <- mydat_imputed

# 2. Define groups
# Group A: Control ("1X PBS" and "No Inj")
# Group B: Cancer (everything else)
levels(mydat_merged$Outcome)[levels(mydat_merged$Outcome) %in% c("1X PBS", "No Inj")] <- "Control"
levels(mydat_merged$Outcome)[!levels(mydat_merged$Outcome) %in% "Control"] <- "Cancer"

# 3. Re-level so Control is reference (0) and Cancer is positive (1)
mydat_merged$Outcome <- factor(mydat_merged$Outcome, levels = c("Control", "Cancer"))

# 4. Clean column names
names(mydat_merged) <- make.names(names(mydat_merged))

# 5. Define Full and Init datasets for Task 5
mydat_task5_full <- mydat_merged
# Initial model: Outcome + columns 5..end (same pattern as Task 1)
mydat_task5_init <- mydat_merged[, c(1, 5:ncol(mydat_merged))]

cat("Task 5 Data Prep Complete.\n")
cat("Outcome Distribution (Control vs Cancer):\n")
print(table(mydat_task5_full$Outcome))

################################################################################
# 1. LIBRARIES & SETUP
################################################################################
library(caret)
library(dplyr)
library(pROC)
library(randomForest)
library(xgboost)
library(gbm)
library(PRROC)

set.seed(1122)

################################################################################
# 2. HELPER FUNCTIONS
################################################################################
make_xgb_matrix <- function(df, target_col = "Outcome") {
  dummy <- dummyVars(formula = as.formula(paste("~ . -", target_col)), data = df)
  pred_mat <- predict(dummy, newdata = df)
  return(pred_mat)
}

# F1 helper (for Cancer as positive class)
get_f1 <- function(probs, truth, threshold) {
  if (threshold <= 0) threshold <- 0.001
  if (threshold >= 1) threshold <- 0.999
  
  preds <- factor(
    ifelse(probs >= threshold, "Cancer", "Control"),
    levels = c("Control", "Cancer")
  )
  cm <- confusionMatrix(preds, truth, positive = "Cancer")
  return(cm$byClass["F1"])
}

################################################################################
# 3. SIMULATION LOOP (30 Iterations)
################################################################################
n_iterations    <- 30
results_storage <- data.frame()

cat("\nStarting Task 5 (Control vs Cancer) - 30 iterations...\n")

for (i in 1:n_iterations) {
  cat("Processing Iteration:", i, "\n")
  
  # Stratified 80/20 split on Outcome
  trainIndex <- createDataPartition(mydat_task5_full$Outcome, p = 0.80,
                                    list = FALSE, times = 1)
  
  # Full model data
  train_full <- mydat_task5_full[trainIndex, ]
  test_full  <- mydat_task5_full[-trainIndex, ]
  
  # Initial model data
  train_init <- mydat_task5_init[trainIndex, ]
  test_init  <- mydat_task5_init[-trainIndex, ]
  
  methods     <- c("LogReg", "RF", "GBM", "XGBoost")
  model_types <- c("Full", "Init")
  
  for (m_type in model_types) {
    
    # Choose correct dataset
    if (m_type == "Full") {
      curr_train <- train_full
      curr_test  <- test_full
    } else {
      curr_train <- train_init
      curr_test  <- test_init
    }
    
    true_outcomes <- curr_test$Outcome  # factor with levels Control, Cancer
    
    for (method in methods) {
      probs <- NULL
      
      # --- 1. Logistic Regression ---
      if (method == "LogReg") {
        fit   <- glm(Outcome ~ ., data = curr_train, family = "binomial")
        probs <- predict(fit, newdata = curr_test, type = "response")
      }
      
      # --- 2. Random Forest ---
      if (method == "RF") {
        fit   <- randomForest(Outcome ~ ., data = curr_train, ntree = 500)
        probs <- predict(fit, newdata = curr_test, type = "prob")[, "Cancer"]
      }
      
      # --- 3. Gradient Boosting (GBM) ---
      if (method == "GBM") {
        curr_train_gbm <- curr_train
        curr_train_gbm$Outcome <- ifelse(curr_train_gbm$Outcome == "Cancer", 1, 0)
        
        capture.output({
          fit <- gbm(Outcome ~ ., data = curr_train_gbm,
                     distribution = "bernoulli",
                     n.trees = 100,
                     interaction.depth = 3,
                     shrinkage = 0.1,
                     cv.folds = 0)
        })
        probs <- predict(fit, newdata = curr_test,
                         n.trees = 100, type = "response")
      }
      
      # --- 4. XGBoost ---
      if (method == "XGBoost") {
        train_x <- make_xgb_matrix(curr_train)
        test_x  <- make_xgb_matrix(curr_test)
        train_y <- ifelse(curr_train$Outcome == "Cancer", 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest  <- xgb.DMatrix(data = test_x)
        
        params <- list(objective = "binary:logistic", eval_metric = "logloss")
        
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 50)
        })
        probs <- predict(fit, dtest)
      }
      
      # Save raw probabilities and labels
      tmp_res <- data.frame(
        Iteration  = i,
        Method     = method,
        Model_Type = m_type,
        Prob       = probs,
        True_Label = true_outcomes
      )
      results_storage <- rbind(results_storage, tmp_res)
    }
  }
}

################################################################################
# 4. THRESHOLD OPTIMIZATION (Maximize F1 for Cancer detection)
################################################################################
cat("\nCalculating optimal thresholds (Control vs Cancer)...\n")

combos <- unique(results_storage[, c("Method", "Model_Type")])
combos$Best_Threshold <- NA
combos$Max_F1         <- NA

for (r in 1:nrow(combos)) {
  sub_dat <- subset(results_storage,
                    Method == combos$Method[r] &
                      Model_Type == combos$Model_Type[r])
  
  thresholds <- seq(0.05, 0.95, by = 0.01)
  f1_scores <- sapply(thresholds, function(th)
    get_f1(sub_dat$Prob, sub_dat$True_Label, th))
  
  best_idx <- which.max(f1_scores)
  combos$Best_Threshold[r] <- thresholds[best_idx]
  combos$Max_F1[r]         <- f1_scores[best_idx]
}

print(combos)

################################################################################
# 5. CALCULATE FINAL METRICS (Per Iteration)
################################################################################
final_metrics <- data.frame()

cat("\nCalculating final metrics for Task 5...\n")

for (i in 1:n_iterations) {
  for (r in 1:nrow(combos)) {
    curr_meth   <- combos$Method[r]
    curr_type   <- combos$Model_Type[r]
    curr_thresh <- combos$Best_Threshold[r]
    
    dat <- subset(results_storage,
                  Iteration == i &
                    Method == curr_meth &
                    Model_Type == curr_type)
    if (nrow(dat) == 0) next
    
    # 1. AUC (ROC) – higher prob => Cancer
    roc_obj <- roc(dat$True_Label, dat$Prob,
                   levels = c("Control", "Cancer"),
                   direction = "<", quiet = TRUE)
    auc_val <- as.numeric(auc(roc_obj))
    
    # 2. PRC (Cancer as positive)
    fg <- dat$Prob[dat$True_Label == "Cancer"]
    bg <- dat$Prob[dat$True_Label == "Control"]
    pr_obj <- pr.curve(scores.class0 = fg, scores.class1 = bg, curve = FALSE)
    prc_val <- pr_obj$auc.integral
    
    # 3. Confusion Matrix at F1-optimal threshold
    preds <- factor(
      ifelse(dat$Prob >= curr_thresh, "Cancer", "Control"),
      levels = c("Control", "Cancer")
    )
    cm <- confusionMatrix(preds, dat$True_Label, positive = "Cancer")
    
    metrics_row <- data.frame(
      Iteration   = i,
      Method      = curr_meth,
      Model_Type  = curr_type,
      AUC         = auc_val,
      PRC         = prc_val,
      Accuracy    = cm$overall["Accuracy"],
      Sensitivity = cm$byClass["Sensitivity"],  # Recall for Cancer
      Specificity = cm$byClass["Specificity"],
      Precision   = cm$byClass["Precision"],
      F1          = cm$byClass["F1"]
    )
    
    final_metrics <- rbind(final_metrics, metrics_row)
  }
}

rownames(final_metrics) <- NULL

################################################################################
# 6. SUMMARY & STATS (Mean ± SD over 30 reps)
################################################################################
summary_stats <- final_metrics %>%
  group_by(Method, Model_Type) %>%
  summarise(
    AUC_m  = mean(AUC, na.rm = TRUE),  AUC_sd  = sd(AUC, na.rm = TRUE),
    F1_m   = mean(F1, na.rm = TRUE),   F1_sd   = sd(F1, na.rm = TRUE),
    Acc_m  = mean(Accuracy, na.rm = TRUE), Acc_sd  = sd(Accuracy, na.rm = TRUE),
    Sens_m = mean(Sensitivity, na.rm = TRUE), Sens_sd = sd(Sensitivity, na.rm = TRUE),
    Spec_m = mean(Specificity, na.rm = TRUE), Spec_sd = sd(Specificity, na.rm = TRUE),
    Prec_m = mean(Precision,  na.rm = TRUE), Prec_sd = sd(Precision,  na.rm = TRUE)
  ) %>%
  arrange(Method, Model_Type)

cat("\nTask 5 Summary Statistics (Control vs Cancer):\n")
print(summary_stats)

################################################################################
# 7. DeLong's Test (Full vs Init AUC)
################################################################################
cat("\nStatistical Comparison (Full vs Init) - DeLong's Test (Control vs Cancer):\n")
delong_summary  <- data.frame()
unique_methods5 <- unique(results_storage$Method)

for (m in unique_methods5) {
  p_values_vec <- c()
  
  for (i in 1:n_iterations) {
    dat_full <- subset(results_storage,
                       Method == m & Model_Type == "Full" & Iteration == i)
    dat_init <- subset(results_storage,
                       Method == m & Model_Type == "Init" & Iteration == i)
    
    if (nrow(dat_full) != nrow(dat_init) || nrow(dat_full) == 0) next
    
    r_full <- roc(dat_full$True_Label, dat_full$Prob,
                  levels = c("Control", "Cancer"),
                  direction = "<", quiet = TRUE)
    r_init <- roc(dat_init$True_Label, dat_init$Prob,
                  levels = c("Control", "Cancer"),
                  direction = "<", quiet = TRUE)
    
    test_res <- roc.test(r_full, r_init, method = "delong", paired = TRUE)
    p_values_vec <- c(p_values_vec, test_res$p.value)
  }
  
  sig_count <- sum(p_values_vec < 0.05)
  pct_sig   <- (sig_count / n_iterations) * 100
  
  delong_summary <- rbind(delong_summary, data.frame(
    Method                    = m,
    Median_DeLong_P_Value     = median(p_values_vec, na.rm = TRUE),
    Pct_Significant_Iterations = pct_sig,
    Significance_Consensus    = ifelse(pct_sig > 50, "Likely Significant", "Not Robust")
  ))
}

print(delong_summary)

################################################################################
# 8. EXPORT RESULTS
################################################################################
write.csv(results_storage,
          "Task5_Raw_Testing_Results.csv", row.names = FALSE)
write.csv(final_metrics,
          "Task5_Performance_Metrics_Per_Iter.csv", row.names = FALSE)
write.csv(summary_stats,
          "Task5_Summary_Performance_Stats.csv", row.names = FALSE)
write.csv(delong_summary,
          "Task5_Model_Comparison_DeLong.csv", row.names = FALSE)

cat("\nTask 5 Complete. Files saved to working directory.\n")


################################################################################
# Task 6: Control vs Cancer – Backward Elimination on Initial Feature Set
#
# Dependencies / Input:
#   - Assumes `mydat_task5_init` has already been created in Task 5:
#       * Binary outcome:
#             Outcome ∈ {"Control", "Cancer"}
#           where "Control" = {"1X PBS", "No Inj"} and
#                 "Cancer"  = all remaining outcome levels.
#       * Initial feature set:
#             mydat_task5_init = mydat_merged[, c(1, 5:ncol(mydat_merged))]
#           (Outcome + selected predictors, matching the “Init” design
#            for Task 5).
#
# Models considered:
#   - Logistic Regression (glm, binomial)
#   - Random Forest (ntree = 500)
#   - Gradient Boosting (GBM; distribution = "bernoulli",
#                        n.trees = 100, interaction.depth = 3, shrinkage = 0.1)
#   - XGBoost (binary:logistic, nrounds = 50)
#
# Overall goals of this script:
#   1) Starting from the full initial predictor set (Control vs Cancer),
#      perform model-specific backward elimination using variable importance
#      and AUC as tracking metrics:
#        - For each method, repeatedly:
#            * Evaluate model performance (AUC) using 30 repeated 80/20 splits.
#            * Compute and aggregate variable importance across the 30 reps.
#            * Remove the least important variable.
#          Continue until only one predictor remains.
#
#   2) For the full initial model (Step 1) only:
#        - Collect test-set probabilities and true labels across 30 reps
#          for each method in `results_storage`.
#        - Use the pooled predictions (all 30 reps per method) to find a
#          single F1-maximizing threshold (Best_Threshold) per method
#          for detecting Cancer.
#        - Compute per-iteration performance metrics at that optimized
#          threshold for the full initial model.
#
#   3) Summarize:
#        - Backward elimination history per method (how AUC changes as
#          variables are removed) for Control vs Cancer.
#        - Variable importance (raw and aggregated) for the full initial
#          Control vs Cancer model (Step 1, Init only).
#        - Final classification performance (AUC, Accuracy, Sensitivity,
#          Specificity, Precision, F1) over 30 reps for each method
#          under the initial feature set.
#
# ------------------------------------------------------------------------------
# BACKWARD ELIMINATION (PER METHOD)
# ------------------------------------------------------------------------------
#   Dataset: mydat_init = mydat_task5_init (Control vs Cancer, Init features).
#   Methods: LogReg, RF, GBM, XGBoost
#   Repetitions per step: n_reps = 30
#
#   For each method m:
#     - current_vars <- all predictors in mydat_init except Outcome.
#     - step_count <- 1
#     - While length(current_vars) >= 1:
#
#         1) For i = 1..30 (repetitions):
#              * Stratified 80/20 split on Outcome using mydat_init.
#              * Keep only Outcome + current_vars in curr_train / curr_test.
#              * Fit model m on curr_train, predict probabilities on curr_test
#                for "Cancer".
#              * Compute ROC AUC (Control vs Cancer) and store in step_aucs[i].
#              * Compute variable importance for that fitted model:
#                   - LogReg: varImp or |z-value| of coefficients.
#                   - RF: MeanDecreaseGini from randomForest::importance.
#                   - GBM: rel.inf from gbm::summary.
#                   - XGBoost: Gain from xgb.importance (if >1 variable).
#              * Construct a complete importance vector over current_vars:
#                   - Merge raw importance with full variable list.
#                   - Replace missing values with 0.
#                   - Rescale so that max importance = 100 for that repetition.
#              * Append this scaled importance to step_imps.
#
#              * Special case (Step 1 only):
#                   - Store test-set probabilities and True_Label in
#                     `results_storage`:
#                         Iteration, Method, Prob, True_Label.
#
#         2) After 30 reps (current step for this method):
#              * Compute mean AUC for this step:
#                   mean_auc <- mean(step_aucs, na.rm = TRUE)
#
#              * Aggregate variable importance over 30 reps:
#                   agg_imp <- step_imps %>%
#                              group_by(Variable) %>%
#                              summarise(Mean_Importance = mean(Importance,
#                                                                na.rm = TRUE)) %>%
#                              arrange(Mean_Importance)
#
#              * Identify the least important variable:
#                   var_to_remove <- agg_imp$Variable[1]
#                   min_imp_val   <- agg_imp$Mean_Importance[1]
#
#              * Record detailed importance and elimination history:
#                   - step_details_df:
#                        Variable-level Mean_Importance for this Step × Method
#                        (plus Step and Num_Vars_In_Model).
#                   - history_df:
#                        Method, Step, Num_Vars_In_Model,
#                        Mean_AUC = mean_auc,
#                        Removed_Variable = var_to_remove,
#                        Removed_Var_Importance = min_imp_val.
#
#              * For Step 1 only:
#                   - Save all step_imps (with Method label) into vip_storage
#                     to capture full-model variable importance (Init, Step 1).
#
#              * If more than one variable remains:
#                   - Remove var_to_remove from current_vars
#                   - step_count <- step_count + 1
#                Else:
#                   - Stop backward elimination loop for this method.
#
# ------------------------------------------------------------------------------
# THRESHOLD OPTIMIZATION (FULL INITIAL MODEL ONLY)
# ------------------------------------------------------------------------------
#   - Uses `results_storage`, which contains:
#       * One row per test observation from Step 1 (full initial model),
#         for each method and each of the 30 repetitions.
#
#   For each method m:
#     - Subset results_storage by Method == m → sub_dat.
#     - Search thresholds from 0.05 to 0.95 in increments of 0.01.
#     - For each threshold th:
#         * Convert probabilities to class labels:
#               Prob ≥ th → "Cancer"
#               Prob < th → "Control"
#         * Compute F1 via confusionMatrix (positive class = "Cancer").
#     - Select the threshold that maximizes F1:
#         * Record Best_Threshold and Max_F1 in `threshold_table` with
#           columns: Method, Best_Threshold, Max_F1.
#
# ------------------------------------------------------------------------------
# FINAL PERFORMANCE METRICS (Step 1, Per Iteration)
# ------------------------------------------------------------------------------
#   - For each method m and each iteration i = 1..30:
#       * Extract Step-1 predictions from results_storage for (m, i).
#       * Compute ROC AUC (Control vs Cancer).
#       * Apply the method-specific Best_Threshold to obtain class labels.
#       * Compute confusion-matrix metrics:
#           - Accuracy
#           - Sensitivity (Recall for Cancer)
#           - Specificity
#           - Precision
#           - F1
#       * Store in `final_metrics` with columns:
#           Iteration, Method, Model_Type = "Init",
#           AUC, Accuracy, Sensitivity, Specificity, Precision, F1.
#
# ------------------------------------------------------------------------------
# SUMMARY STATISTICS & VARIABLE IMPORTANCE (Step 1)
# ------------------------------------------------------------------------------
#   - From `final_metrics`, for each method m:
#       * Compute Mean and SD of:
#           - AUC, Accuracy, Sensitivity, Specificity, Precision, F1
#       * Save in `summary_stats` (Task 6 Performance Summary).
#
#   - From `vip_storage` (Step 1 only):
#       * Aggregate importance per Method × Variable:
#           - Mean_Importance, SD_Importance.
#       * Save in `vip_aggregated` and export per-method VIP tables.
#
# ------------------------------------------------------------------------------
# BACKWARD ELIMINATION HISTORY
# ------------------------------------------------------------------------------
#   - history_df:
#       * For each method and elimination step:
#           - Method, Step, Num_Vars_In_Model,
#             Mean_AUC, Removed_Variable, Removed_Var_Importance.
#
#   - step_details_df:
#       * Full Mean_Importance profile (all variables) for each Method × Step.
#
# ------------------------------------------------------------------------------
# EXPORTED CSV FILES
# ------------------------------------------------------------------------------
#   - Task6_Raw_Predictions.csv
#       * results_storage: Step 1 predictions per Method × Iteration.
#
#   - Task6_Variable_Importance_Raw.csv
#       * vip_storage: raw, per-rep, per-variable scaled importance (Step 1).
#
#   - Task6_Variable_Importance_Aggregated_Master.csv
#       * vip_aggregated: Mean & SD of importance per Method × Variable.
#
#   - Task6_Metrics_Per_Iteration.csv
#       * final_metrics: AUC + confusion-matrix metrics per Method × Iteration
#         for the full initial model (Init).
#
#   - Task6_Summary_Stats.csv
#       * summary_stats: Mean & SD of metrics over 30 reps per method.
#
#   - Task6_Backward_Elimination_History.csv
#       * history_df: AUC trajectory and removed variables per Method × Step.
#
#   - Task6_VIP_Aggregated_<Method>.csv
#       * Separate VIP tables for each method (Step 1 only).
################################################################################


# ==============================================================================
# 1. LIBRARIES & SETUP
# ==============================================================================
library(caret)
library(dplyr)
library(pROC)
library(randomForest)
library(xgboost)
library(gbm)
library(PRROC)
library(vip)

set.seed(1122)

# ==============================================================================
# 2. DATA SETUP
# ==============================================================================
# Ensure Task 5 data exists
if (!exists("mydat_task5_init")) {
  stop("mydat_task5_init is missing. Please run Task 5 Data Preparation first.")
}

# Use the Task 5 Init dataset (Control vs Cancer)
mydat_init <- mydat_task5_init

# Ensure Outcome is a factor with correct levels
mydat_init$Outcome <- factor(mydat_init$Outcome, levels = c("Control", "Cancer"))

# Define the full list of predictor variables
all_predictors <- setdiff(names(mydat_init), "Outcome")

# Helper for XGBoost
make_xgb_matrix <- function(df, target_col = "Outcome") {
  dummy <- dummyVars(formula = as.formula(paste("~ . -", target_col)), data = df)
  pred_mat <- predict(dummy, newdata = df)
  return(pred_mat)
}

# ==============================================================================
# 3. BACKWARD ELIMINATION LOOP
# ==============================================================================
methods <- c("LogReg", "RF", "GBM", "XGBoost")
n_reps  <- 30

history_df      <- data.frame()  # Step-level summary (Mean AUC, Removed Var)
step_details_df <- data.frame()  # Detailed importance per step
vip_storage     <- data.frame()  # Variable importance at Step 1
results_storage <- data.frame()  # Predictions at Step 1

cat("Starting Task 6: Backward Elimination (Control vs Cancer)...\n")

for (method in methods) {
  cat("\n================================================\n")
  cat("Processing Method:", method, "\n")
  cat("================================================\n")
  
  current_vars <- all_predictors
  step_count   <- 1
  
  while (length(current_vars) >= 1) {
    
    cat("  Step", step_count, "| Vars remaining:", length(current_vars), "|")
    
    step_aucs <- numeric(n_reps)
    step_imps <- data.frame()
    
    for (i in 1:n_reps) {
      # 1. Stratified split (80/20) on Control vs Cancer
      trainIndex <- createDataPartition(mydat_init$Outcome, p = 0.80,
                                        list = FALSE, times = 1)
      
      # 2. Subset to current variables + Outcome
      cols_to_keep <- c("Outcome", current_vars)
      curr_train   <- mydat_init[trainIndex, cols_to_keep, drop = FALSE]
      curr_test    <- mydat_init[-trainIndex, cols_to_keep, drop = FALSE]
      
      true_outcomes <- curr_test$Outcome
      probs   <- NULL
      imp_df  <- NULL
      
      # --- A. Logistic Regression ---
      if (method == "LogReg") {
        fit   <- glm(Outcome ~ ., data = curr_train, family = "binomial")
        probs <- predict(fit, newdata = curr_test, type = "response")
        
        tryCatch({
          raw_imp <- varImp(fit)
          if (nrow(raw_imp) > 0) {
            imp_df <- data.frame(Variable = rownames(raw_imp),
                                 Importance = raw_imp$Overall)
          } else {
            imp_df <- data.frame(
              Variable   = current_vars,
              Importance = abs(summary(fit)$coefficients[-1, "z value"])
            )
          }
        }, error = function(e) {
          imp_df <- data.frame(Variable = current_vars, Importance = 1)
        })
      }
      
      # --- B. Random Forest ---
      if (method == "RF") {
        fit   <- randomForest(Outcome ~ ., data = curr_train, ntree = 500)
        probs <- predict(fit, newdata = curr_test,
                         type = "prob")[, "Cancer"]
        
        raw_imp <- importance(fit)
        imp_df  <- data.frame(Variable = rownames(raw_imp),
                              Importance = raw_imp[, "MeanDecreaseGini"])
      }
      
      # --- C. Gradient Boosting (GBM) ---
      if (method == "GBM") {
        curr_train_gbm <- curr_train
        curr_train_gbm$Outcome <- ifelse(curr_train_gbm$Outcome == "Cancer", 1, 0)
        
        capture.output({
          fit <- gbm(Outcome ~ ., data = curr_train_gbm,
                     distribution = "bernoulli",
                     n.trees = 100, interaction.depth = 3,
                     shrinkage = 0.1, cv.folds = 0)
        })
        probs <- predict(fit, newdata = curr_test,
                         n.trees = 100, type = "response")
        
        raw_imp <- summary(fit, plotit = FALSE)
        imp_df  <- data.frame(Variable = raw_imp$var,
                              Importance = raw_imp$rel.inf)
      }
      
      # --- D. XGBoost ---
      if (method == "XGBoost") {
        train_x <- make_xgb_matrix(curr_train)
        test_x  <- make_xgb_matrix(curr_test)
        train_y <- ifelse(curr_train$Outcome == "Cancer", 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest  <- xgb.DMatrix(data = test_x)
        params <- list(objective = "binary:logistic", eval_metric = "logloss")
        
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 50)
        })
        probs <- predict(fit, dtest)
        
        if (length(current_vars) == 1) {
          imp_df <- data.frame(Variable = current_vars, Importance = 100)
        } else {
          raw_imp <- xgb.importance(model = fit)
          imp_df  <- data.frame(Variable = raw_imp$Feature,
                                Importance = raw_imp$Gain)
        }
      }
      
      # --- AUC (Control vs Cancer) ---
      roc_obj <- roc(true_outcomes, probs,
                     levels = c("Control", "Cancer"),
                     direction = "<", quiet = TRUE)
      step_aucs[i] <- as.numeric(auc(roc_obj))
      
      # --- Save predictions for Step 1 only ---
      if (step_count == 1) {
        tmp_res <- data.frame(
          Iteration  = i,
          Method     = method,
          Prob       = probs,
          True_Label = true_outcomes
        )
        results_storage <- rbind(results_storage, tmp_res)
      }
      
      # --- Process and scale importance [0,100] ---
      full_imp_template <- data.frame(Variable = current_vars)
      
      if (!is.null(imp_df)) {
        merged_imp <- merge(full_imp_template, imp_df,
                            by = "Variable", all.x = TRUE)
        merged_imp$Importance[is.na(merged_imp$Importance)] <- 0
      } else {
        merged_imp <- full_imp_template
        merged_imp$Importance <- 0
      }
      
      max_val <- max(merged_imp$Importance, na.rm = TRUE)
      if (max_val > 0) {
        merged_imp$Importance <- (merged_imp$Importance / max_val) * 100
      } else {
        merged_imp$Importance <- 0
      }
      
      step_imps <- rbind(step_imps, merged_imp)
    } # end reps
    
    # --- Save VIP for Step 1 only ---
    if (step_count == 1) {
      step1_vip <- step_imps
      step1_vip$Method <- method
      vip_storage <- rbind(vip_storage, step1_vip)
    }
    
    # --- Aggregate AUC & importance for this step ---
    mean_auc <- mean(step_aucs, na.rm = TRUE)
    
    agg_imp <- step_imps %>%
      group_by(Variable) %>%
      summarise(Mean_Importance = mean(Importance, na.rm = TRUE),
                .groups = "drop") %>%
      arrange(Mean_Importance)
    
    var_to_remove <- as.character(agg_imp$Variable[1])
    min_imp_val   <- agg_imp$Mean_Importance[1]
    
    # Save per-variable details for this step
    tmp_details <- agg_imp
    tmp_details$Method            <- method
    tmp_details$Step              <- step_count
    tmp_details$Num_Vars_In_Model <- length(current_vars)
    step_details_df <- rbind(step_details_df, tmp_details)
    
    # Save step-level history
    tmp_hist <- data.frame(
      Method              = method,
      Step                = step_count,
      Num_Vars_In_Model   = length(current_vars),
      Mean_AUC            = mean_auc,
      Removed_Variable    = var_to_remove,
      Removed_Var_Importance = min_imp_val
    )
    history_df <- rbind(history_df, tmp_hist)
    
    cat(" Mean AUC:", round(mean_auc, 4), "| Removed:", var_to_remove, "\n")
    
    # Next step
    if (length(current_vars) > 1) {
      current_vars <- setdiff(current_vars, var_to_remove)
    } else {
      break
    }
    step_count <- step_count + 1
  }
}

# ==============================================================================
# 4. THRESHOLD OPTIMIZATION (Pooled Step-1 Data)
# ==============================================================================
cat("\nOptimizing thresholds on pooled Step 1 data (Control vs Cancer)...\n")

get_f1 <- function(probs, truth, threshold) {
  if (threshold <= 0) threshold <- 0.001
  if (threshold >= 1) threshold <- 0.999
  
  preds <- factor(ifelse(probs >= threshold, "Cancer", "Control"),
                  levels = c("Control", "Cancer"))
  cm <- confusionMatrix(preds, truth, positive = "Cancer")
  return(cm$byClass["F1"])
}

if (nrow(results_storage) == 0) {
  stop("Error: results_storage is empty. Logic error in Task 6 loop.")
}

unique_methods6 <- unique(results_storage$Method)
threshold_table <- data.frame(Method = unique_methods6,
                              Best_Threshold = NA,
                              Max_F1 = NA)

for (r in 1:nrow(threshold_table)) {
  m <- threshold_table$Method[r]
  sub_dat <- subset(results_storage, Method == m)
  
  thresholds <- seq(0.05, 0.95, by = 0.01)
  f1_scores <- sapply(thresholds,
                      function(th) get_f1(sub_dat$Prob, sub_dat$True_Label, th))
  
  best_idx <- which.max(f1_scores)
  threshold_table$Best_Threshold[r] <- thresholds[best_idx]
  threshold_table$Max_F1[r]         <- f1_scores[best_idx]
}

print(threshold_table)

# ==============================================================================
# 5. CALCULATE PERFORMANCE METRICS (Step 1, Per Iteration)
# ==============================================================================
final_metrics <- data.frame()
cat("\nCalculating metrics per iteration (Step 1, Control vs Cancer)...\n")

for (i in 1:n_reps) {
  for (r in 1:nrow(threshold_table)) {
    curr_meth   <- threshold_table$Method[r]
    curr_thresh <- threshold_table$Best_Threshold[r]
    
    dat <- subset(results_storage, Iteration == i & Method == curr_meth)
    if (nrow(dat) == 0) next
    
    # AUC
    roc_obj <- roc(dat$True_Label, dat$Prob,
                   levels = c("Control", "Cancer"),
                   direction = "<", quiet = TRUE)
    auc_val <- as.numeric(auc(roc_obj))
    
    # Confusion-matrix metrics
    preds <- factor(ifelse(dat$Prob >= curr_thresh, "Cancer", "Control"),
                    levels = c("Control", "Cancer"))
    cm <- confusionMatrix(preds, dat$True_Label, positive = "Cancer")
    
    metrics_row <- data.frame(
      Iteration   = i,
      Method      = curr_meth,
      Model_Type  = "Init",
      AUC         = auc_val,
      Accuracy    = cm$overall["Accuracy"],
      Sensitivity = cm$byClass["Sensitivity"],
      Specificity = cm$byClass["Specificity"],
      Precision   = cm$byClass["Precision"],
      F1          = cm$byClass["F1"]
    )
    final_metrics <- rbind(final_metrics, metrics_row)
  }
}

# ==============================================================================
# 6. SUMMARY STATISTICS & VIP AGGREGATION
# ==============================================================================
summary_stats <- final_metrics %>%
  group_by(Method) %>%
  summarise(
    AUC_Mean  = mean(AUC, na.rm = TRUE),  AUC_SD  = sd(AUC, na.rm = TRUE),
    Acc_Mean  = mean(Accuracy, na.rm = TRUE), Acc_SD  = sd(Accuracy, na.rm = TRUE),
    Sens_Mean = mean(Sensitivity, na.rm = TRUE), Sens_SD = sd(Sensitivity, na.rm = TRUE),
    Spec_Mean = mean(Specificity, na.rm = TRUE), Spec_SD = sd(Specificity, na.rm = TRUE),
    Prec_Mean = mean(Precision,  na.rm = TRUE), Prec_SD = sd(Precision,  na.rm = TRUE),
    F1_Mean   = mean(F1, na.rm = TRUE),        F1_SD   = sd(F1, na.rm = TRUE)
  )

cat("\nTask 6 Performance Summary (Control vs Cancer):\n")
print(summary_stats)

# Variable Importance aggregation (Step 1 only)
vip_aggregated <- vip_storage %>%
  group_by(Method, Variable) %>%
  summarise(
    Mean_Importance = mean(Importance, na.rm = TRUE),
    SD_Importance   = sd(Importance,   na.rm = TRUE),
    .groups         = "drop"
  ) %>%
  arrange(Method, desc(Mean_Importance))

# Optional: print full VIP tables
unique_methods_vip <- unique(vip_aggregated$Method)
for (m in unique_methods_vip) {
  cat("\n=======================================================\n")
  cat("Variable Importance (Control vs Cancer) –", m, "\n")
  cat("=======================================================\n")
  curr_vip_table <- subset(vip_aggregated, Method == m)
  print(curr_vip_table, row.names = FALSE, n = Inf)
}

# ==============================================================================
# 7. EXPORT
# ==============================================================================
write.csv(results_storage, "Task6_Raw_Predictions.csv", row.names = FALSE)
write.csv(vip_storage,      "Task6_Variable_Importance_Raw.csv", row.names = FALSE)
write.csv(vip_aggregated,   "Task6_Variable_Importance_Aggregated_Master.csv", row.names = FALSE)
write.csv(final_metrics,    "Task6_Metrics_Per_Iteration.csv", row.names = FALSE)
write.csv(summary_stats,    "Task6_Summary_Stats.csv", row.names = FALSE)
write.csv(history_df,       "Task6_Backward_Elimination_History.csv", row.names = FALSE)

# Export separate VIP files per method
for (m in unique_methods_vip) {
  curr_vip_table <- subset(vip_aggregated, Method == m)
  fname <- paste0("Task6_VIP_Aggregated_", m, ".csv")
  write.csv(curr_vip_table, fname, row.names = FALSE)
}

cat("\nTask 6 Complete. Files saved.\n")

################################################################################
# Task 7: Control vs Cancer – Backward Elimination with Step-Level
#         Threshold Optimization
#
# Dependencies / Input:
#   - Assumes `mydat_task5_init` has already been created in Task 5:
#       * Binary outcome:
#             Outcome ∈ {"Control", "Cancer"}
#       * Initial feature set identical to Task 6 (mydat_task5_init).
#
# Models considered:
#   - Logistic Regression (glm, binomial)
#   - Random Forest (ntree = 500)
#   - Gradient Boosting (GBM; distribution = "bernoulli",
#                        n.trees = 100, interaction.depth = 3, shrinkage = 0.1)
#   - XGBoost (binary:logistic, tuned parameters, nrounds = 100)
#
# Overall goals of this script:
#   1) Starting from the full initial predictor set (Control vs Cancer),
#      perform model-specific backward elimination using AUC and variable
#      importance as tracking metrics:
#        - For each method, repeatedly:
#            * Evaluate AUC using 30 repeated 80/20 splits.
#            * Compute and aggregate variable importance across the 30 reps.
#            * Remove the least important variable.
#          Continue until only one predictor remains.
#
#   2) For every Method × Step (subset size along the elimination path):
#        - Pool test-set probabilities and true labels across all 30 reps.
#        - Use the pooled predictions to find a single F1-maximizing
#          decision threshold (Best_Threshold) for Cancer detection at that
#          Method × Step.
#
#   3) Using the step-level thresholds:
#        - For each Method × Step × Iteration:
#            * Apply the corresponding Best_Threshold to convert probabilities
#              into class labels (Cancer vs Control).
#            * Compute per-iteration performance metrics:
#                · AUC (threshold-free)
#                · Accuracy
#                · Sensitivity (Recall for Cancer)
#                · Specificity
#                · Precision
#                · F1
#        - Summarize metrics for each Method × Step across 30 reps.
#        - Identify, for each method, the “best subset” (Step) achieving the
#          highest mean AUC_m, and report the associated metrics.
#
# ------------------------------------------------------------------------------
# BACKWARD ELIMINATION (PER METHOD)
# ------------------------------------------------------------------------------
#   Dataset: mydat_init = mydat_task5_init (Control vs Cancer, Init features).
#   Methods: LogReg, RF, GBM, XGBoost
#   Repetitions per step: n_reps = 30
#
#   For each method m:
#     - current_vars <- all predictors in mydat_init except Outcome.
#     - step_count <- 1
#     - While length(current_vars) >= 1:
#
#         1) For i = 1..30 (repetitions):
#              * Stratified 80/20 split on Outcome using mydat_init.
#              * Keep only Outcome + current_vars in curr_train / curr_test.
#              * Fit model m on curr_train, predict probabilities on curr_test
#                for "Cancer".
#              * Compute ROC AUC for that repetition and store in step_aucs[i].
#              * Compute variable importance:
#                   - LogReg: varImp or |z-values|.
#                   - RF: MeanDecreaseGini.
#                   - GBM: rel.inf from gbm::summary.
#                   - XGBoost: Gain from xgb.importance (if >1 variable).
#              * Build a complete importance vector over current_vars:
#                   - Merge raw importance with full variable list.
#                   - Replace missing values with 0.
#                   - Rescale to max = 100 for that repetition.
#              * Append to step_imps.
#
#              * Save test-set predictions for this Method × Step × Iteration
#                in `predictions_df`:
#                   - Method, Step, Iteration, Num_Vars_In_Model,
#                     True_Label, Prob.
#
#         2) After 30 reps (current step for this method):
#              * Compute mean AUC for this step:
#                   mean_auc <- mean(step_aucs, na.rm = TRUE)
#
#              * Aggregate variable importance:
#                   agg_imp <- step_imps %>%
#                              group_by(Variable) %>%
#                              summarise(Mean_Importance = mean(Importance,
#                                                                na.rm = TRUE)) %>%
#                              arrange(Mean_Importance)
#
#              * Identify the least important variable:
#                   var_to_remove <- agg_imp$Variable[1]
#                   min_imp_val   <- agg_imp$Mean_Importance[1]
#
#              * Record importance and elimination history:
#                   - step_details_df:
#                        Variable-level Mean_Importance (plus Method, Step,
#                        Num_Vars_In_Model).
#                   - history_df:
#                        Method, Step, Num_Vars_In_Model,
#                        Mean_AUC = mean_auc,
#                        Removed_Variable = var_to_remove,
#                        Removed_Var_Importance = min_imp_val.
#
#              * If more than one variable remains:
#                   - Remove var_to_remove from current_vars
#                   - step_count <- step_count + 1
#                Else:
#                   - Stop backward elimination loop for this method.
#
# ------------------------------------------------------------------------------
# STEP-LEVEL THRESHOLD OPTIMIZATION
# ------------------------------------------------------------------------------
#   - Uses `predictions_df`, which contains:
#       * All test-set probabilities and true labels for every Method × Step ×
#         Iteration (30 reps per step).
#
#   For each Method m and Step s:
#     - Subset predictions_df by Method == m & Step == s → sub_dat.
#     - Pool all rows (all 30 iterations) for this Method × Step.
#     - Search thresholds from 0.05 to 0.95 in increments of 0.01.
#     - For each threshold th:
#         * Convert probabilities to class labels:
#               Prob ≥ th → "Cancer"
#               Prob < th → "Control"
#         * Compute F1 via confusionMatrix (positive class = "Cancer").
#     - Select the threshold that maximizes F1:
#         * Record Best_Threshold and Max_F1 in `threshold_table` with columns:
#             Method, Step, Best_Threshold, Max_F1.
#
# ------------------------------------------------------------------------------
# PER-ITERATION METRICS USING STEP-LEVEL THRESHOLDS
# ------------------------------------------------------------------------------
#   - For each Method m, Step s, and Iteration i:
#       * Extract predictions from predictions_df for (m, s, i).
#       * Compute ROC AUC (Control vs Cancer).
#       * Look up Best_Threshold for (m, s) in threshold_table.
#       * Apply Best_Threshold to obtain class labels:
#             Prob ≥ Best_Threshold → "Cancer"
#             Prob < Best_Threshold → "Control"
#       * Compute confusion-matrix metrics:
#             Accuracy, Sensitivity (Recall for Cancer), Specificity,
#             Precision, F1.
#       * Store in `metrics_step_iter` with columns:
#             Method, Step, Iteration, Num_Vars_In_Model,
#             Best_Threshold, AUC, Accuracy, Sensitivity,
#             Specificity, Precision, F1.
#
# ------------------------------------------------------------------------------
# SUMMARY STATISTICS BY STEP & BEST SUBSET
# ------------------------------------------------------------------------------
#   - From `metrics_step_iter`, for each Method × Step:
#       * Compute Mean and SD of:
#           - AUC, Accuracy, Sensitivity, Specificity, Precision, F1.
#       * Compute the mean Best_Threshold across iterations (Thr).
#       * Save in `metrics_by_step` with columns:
#             Method, Step, Num_Vars_In_Model,
#             AUC_m, AUC_sd,
#             Acc_m, Acc_sd,
#             Sens_m, Sens_sd,
#             Spec_m, Spec_sd,
#             Prec_m, Prec_sd,
#             F1_m, F1_sd,
#             Thr.
#
#   - Best subset selection:
#       * For each method m, identify the Step with the highest AUC_m.
#       * Save the corresponding row from metrics_by_step into
#         `best_subset_metrics` with:
#             Method, Best_Step, Num_Vars_In_Best_Subset,
#             AUC_m, AUC_sd, Acc_m, Acc_sd, Sens_m, Sens_sd,
#             Spec_m, Spec_sd, Prec_m, Prec_sd, F1_m, F1_sd, Thr.
#
# ------------------------------------------------------------------------------
# BACKWARD ELIMINATION HISTORY
# ------------------------------------------------------------------------------
#   - history_df:
#       * For each Method × Step:
#           - Method, Step, Num_Vars_In_Model,
#             Mean_AUC, Removed_Variable, Removed_Var_Importance.
#
#   - step_details_df:
#       * Mean_Importance profiles for all variables at each Method × Step.
#
# ------------------------------------------------------------------------------
# EXPORTED CSV FILES
# ------------------------------------------------------------------------------
#   - Task7_Elimination_History_Summary.csv
#       * history_df: AUC trajectory and removed variables per Method × Step.
#
#   - Task7_Variable_Ranks_Per_Step.csv
#       * step_details_df: Mean_Importance per variable at each step.
#
#   - Task7_All_Predictions_By_Step.csv
#       * predictions_df: all test-set probabilities and true labels for
#         every Method × Step × Iteration.
#
#   - Task7_Step_Level_Thresholds.csv
#       * threshold_table: Best_Threshold and Max_F1 per Method × Step.
#
#   - Task7_Metrics_Per_Step_Per_Iter.csv
#       * metrics_step_iter: per-iteration metrics using step-level thresholds.
#
#   - Task7_Metrics_By_Step_Summary.csv
#       * metrics_by_step: Mean ± SD metrics for each Method × Step, plus Thr.
#
#   - Task7_Best_Subset_Metrics.csv
#       * best_subset_metrics: one row per method summarizing metrics and
#         threshold at the best-performing subset (highest AUC_m).
################################################################################

# ==============================================================================
# 1. LIBRARIES & SETUP
# ==============================================================================
library(caret)
library(dplyr)
library(pROC)
library(randomForest)
library(xgboost)
library(gbm)
library(PRROC)
library(vip)

set.seed(1122) # Reproducibility

# ==============================================================================
# 2. DATA SETUP
# ==============================================================================
if (!exists("mydat_task5_init")) {
  stop("mydat_task5_init is missing. Please run Task 5 Data Preparation first.")
}

mydat_init <- mydat_task5_init
levels_vec <- c("Control", "Cancer")
mydat_init$Outcome <- factor(mydat_init$Outcome, levels = levels_vec)

all_predictors <- setdiff(names(mydat_init), "Outcome")

make_xgb_matrix <- function(df, target_col = "Outcome") {
  dummy <- dummyVars(formula = as.formula(paste("~ . -", target_col)), data = df)
  pred_mat <- predict(dummy, newdata = df)
  return(pred_mat)
}

# ==============================================================================
# 3. BACKWARD ELIMINATION LOOP
# ==============================================================================
methods <- c("LogReg", "RF", "GBM", "XGBoost")
n_reps  <- 30

history_df      <- data.frame()  # Step-level summary (Mean AUC, Removed Var)
step_details_df <- data.frame()  # Variable importance per step
predictions_df  <- data.frame()  # All predictions per Method × Step × Iteration

cat("Starting Task 7: Backward Elimination with metrics (Control vs Cancer)...\n")

for (method in methods) {
  cat("\n================================================\n")
  cat("Processing Method:", method, "\n")
  cat("================================================\n")
  
  current_vars <- all_predictors
  step_count   <- 1
  
  while (length(current_vars) >= 1) {
    cat("  Step", step_count, "| Vars remaining:", length(current_vars), "...\n")
    
    step_aucs <- numeric(n_reps)
    step_imps <- data.frame()
    
    for (i in 1:n_reps) {
      # 1. Stratified split 80/20
      trainIndex <- createDataPartition(mydat_init$Outcome, p = 0.80,
                                        list = FALSE, times = 1)
      
      # 2. Subset to current vars
      cols_to_keep <- c("Outcome", current_vars)
      curr_train   <- mydat_init[trainIndex, cols_to_keep, drop = FALSE]
      curr_test    <- mydat_init[-trainIndex, cols_to_keep, drop = FALSE]
      
      true_outcomes <- curr_test$Outcome
      probs   <- NULL
      imp_df  <- NULL
      
      # --- A. Logistic Regression ---
      if (method == "LogReg") {
        fit   <- glm(Outcome ~ ., data = curr_train, family = "binomial")
        probs <- predict(fit, newdata = curr_test, type = "response")
        
        tryCatch({
          raw_imp <- varImp(fit)
          if (nrow(raw_imp) > 0) {
            imp_df <- data.frame(Variable = rownames(raw_imp),
                                 Importance = raw_imp$Overall)
          } else {
            imp_df <- data.frame(
              Variable   = current_vars,
              Importance = abs(summary(fit)$coefficients[-1, "z value"])
            )
          }
        }, error = function(e) {
          imp_df <- data.frame(Variable = current_vars, Importance = 1)
        })
      }
      
      # --- B. Random Forest ---
      if (method == "RF") {
        fit   <- randomForest(Outcome ~ ., data = curr_train, ntree = 500)
        probs <- predict(fit, newdata = curr_test,
                         type = "prob")[, "Cancer"]
        
        raw_imp <- importance(fit)
        imp_df  <- data.frame(Variable = rownames(raw_imp),
                              Importance = raw_imp[, "MeanDecreaseGini"])
      }
      
      # --- C. GBM ---
      if (method == "GBM") {
        curr_train_gbm <- curr_train
        curr_train_gbm$Outcome <- ifelse(curr_train_gbm$Outcome == "Cancer", 1, 0)
        
        capture.output({
          fit <- gbm(Outcome ~ ., data = curr_train_gbm,
                     distribution = "bernoulli",
                     n.trees = 100, interaction.depth = 3,
                     shrinkage = 0.1, cv.folds = 0)
        })
        probs <- predict(fit, newdata = curr_test,
                         n.trees = 100, type = "response")
        
        raw_imp <- summary(fit, plotit = FALSE)
        imp_df  <- data.frame(Variable = raw_imp$var,
                              Importance = raw_imp$rel.inf)
      }
      
      # --- D. XGBoost (TUNED) ---
      if (method == "XGBoost") {
        train_x <- make_xgb_matrix(curr_train)
        test_x  <- make_xgb_matrix(curr_test)
        train_y <- ifelse(curr_train$Outcome == "Cancer", 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest  <- xgb.DMatrix(data = test_x)
        
        params <- list(
          objective        = "binary:logistic", 
          eval_metric      = "logloss",
          max_depth        = 9,
          eta              = 0.1,
          gamma            = 0,
          colsample_bytree = 0.8,
          min_child_weight = 1,
          subsample        = 0.8
        )
        
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 100)
        })
        probs <- predict(fit, dtest)
        
        if (length(current_vars) == 1) {
          imp_df <- data.frame(Variable = current_vars, Importance = 100)
        } else {
          raw_imp <- xgb.importance(model = fit)
          imp_df  <- data.frame(Variable = raw_imp$Feature,
                                Importance = raw_imp$Gain)
        }
      }
      
      # --- AUC (Control vs Cancer) ---
      roc_obj <- roc(true_outcomes, probs,
                     levels = levels_vec, direction = "<", quiet = TRUE)
      step_aucs[i] <- as.numeric(auc(roc_obj))
      
      # --- Save predictions for this Step × Iteration ---
      tmp_pred <- data.frame(
        Method            = method,
        Step              = step_count,
        Iteration         = i,
        Num_Vars_In_Model = length(current_vars),
        True_Label        = true_outcomes,
        Prob              = probs
      )
      predictions_df <- rbind(predictions_df, tmp_pred)
      
      # --- Process importance [0,100] ---
      full_imp_template <- data.frame(Variable = current_vars)
      
      if (!is.null(imp_df)) {
        merged_imp <- merge(full_imp_template, imp_df,
                            by = "Variable", all.x = TRUE)
        merged_imp$Importance[is.na(merged_imp$Importance)] <- 0
      } else {
        merged_imp <- full_imp_template
        merged_imp$Importance <- 0
      }
      
      max_val <- max(merged_imp$Importance, na.rm = TRUE)
      if (max_val > 0) {
        merged_imp$Importance <- (merged_imp$Importance / max_val) * 100
      } else {
        merged_imp$Importance <- 0
      }
      
      step_imps <- rbind(step_imps, merged_imp)
    } # end reps
    
    # Aggregate AUC & importance for this step
    mean_auc <- mean(step_aucs, na.rm = TRUE)
    
    agg_imp <- step_imps %>%
      group_by(Variable) %>%
      summarise(Mean_Importance = mean(Importance, na.rm = TRUE),
                .groups = "drop") %>%
      arrange(Mean_Importance)
    
    var_to_remove <- as.character(agg_imp$Variable[1])
    min_imp_val   <- agg_imp$Mean_Importance[1]
    
    # Save per-variable details
    tmp_details <- agg_imp
    tmp_details$Method            <- method
    tmp_details$Step              <- step_count
    tmp_details$Num_Vars_In_Model <- length(current_vars)
    step_details_df <- rbind(step_details_df, tmp_details)
    
    # Save step-level history
    tmp_hist <- data.frame(
      Method                 = method,
      Step                   = step_count,
      Num_Vars_In_Model      = length(current_vars),
      Mean_AUC               = mean_auc,
      Removed_Variable       = var_to_remove,
      Removed_Var_Importance = min_imp_val
    )
    history_df <- rbind(history_df, tmp_hist)
    
    cat(" Mean AUC:", round(mean_auc, 4), "| Removed:", var_to_remove, "\n")
    
    if (length(current_vars) > 1) {
      current_vars <- setdiff(current_vars, var_to_remove)
    } else {
      break
    }
    step_count <- step_count + 1
  }
}

# ==============================================================================
# 4. STEP-LEVEL THRESHOLD OPTIMIZATION (Pooled over 30 reps)
# ==============================================================================
get_f1 <- function(probs, truth, threshold) {
  if (threshold <= 0) threshold <- 0.001
  if (threshold >= 1) threshold <- 0.999
  
  preds <- factor(
    ifelse(probs >= threshold, "Cancer", "Control"),
    levels = levels_vec
  )
  cm <- confusionMatrix(preds, truth, positive = "Cancer")
  as.numeric(cm$byClass["F1"])
}

threshold_table <- data.frame()  # one row per Method × Step

for (m in methods) {
  m_dat <- subset(predictions_df, Method == m)
  if (nrow(m_dat) == 0) next
  
  steps_m <- sort(unique(m_dat$Step))
  
  for (s in steps_m) {
    sub_dat <- subset(m_dat, Step == s)
    if (nrow(sub_dat) == 0) next
    
    thresholds <- seq(0.05, 0.95, by = 0.01)
    f1_scores <- sapply(thresholds,
                        function(th) get_f1(sub_dat$Prob, sub_dat$True_Label, th))
    
    f1_scores_safe <- ifelse(is.na(f1_scores), -Inf, f1_scores)
    best_idx <- which.max(f1_scores_safe)
    best_thr <- thresholds[best_idx]
    best_f1  <- f1_scores[best_idx]
    
    threshold_table <- rbind(
      threshold_table,
      data.frame(
        Method        = m,
        Step          = s,
        Best_Threshold= best_thr,
        Max_F1        = best_f1
      )
    )
  }
}

cat("\nStep-level thresholds (Control vs Cancer, pooled over 30 reps):\n")
print(threshold_table)

# ==============================================================================
# 5. PER-ITERATION METRICS USING STEP-LEVEL THRESHOLDS
# ==============================================================================
metrics_step_iter <- data.frame()

for (m in methods) {
  m_dat <- subset(predictions_df, Method == m)
  if (nrow(m_dat) == 0) next
  
  steps_m <- sort(unique(m_dat$Step))
  
  for (s in steps_m) {
    thr_row <- subset(threshold_table, Method == m & Step == s)
    if (nrow(thr_row) == 0) next
    thr <- thr_row$Best_Threshold[1]
    
    for (i in 1:n_reps) {
      dat <- subset(m_dat, Step == s & Iteration == i)
      if (nrow(dat) == 0) next
      
      # AUC
      roc_obj <- roc(dat$True_Label, dat$Prob,
                     levels = levels_vec, direction = "<", quiet = TRUE)
      auc_val <- as.numeric(auc(roc_obj))
      
      # Apply pooled step-level threshold
      preds <- factor(
        ifelse(dat$Prob >= thr, "Cancer", "Control"),
        levels = levels_vec
      )
      cm <- confusionMatrix(preds, dat$True_Label, positive = "Cancer")
      
      metrics_row <- data.frame(
        Method            = m,
        Step              = s,
        Iteration         = i,
        Num_Vars_In_Model = unique(dat$Num_Vars_In_Model)[1],
        Best_Threshold    = thr,
        AUC        = auc_val,
        Accuracy   = cm$overall["Accuracy"],
        Sensitivity= cm$byClass["Sensitivity"],
        Specificity= cm$byClass["Specificity"],
        Precision  = cm$byClass["Precision"],
        F1         = cm$byClass["F1"]
      )
      metrics_step_iter <- rbind(metrics_step_iter, metrics_row)
    }
  }
}

# ==============================================================================
# 6. SUMMARY STATISTICS BY STEP & BEST SUBSET
# ==============================================================================
metrics_by_step <- metrics_step_iter %>%
  group_by(Method, Step, Num_Vars_In_Model) %>%
  summarise(
    AUC_m   = mean(AUC, na.rm = TRUE),
    AUC_sd  = sd(AUC,  na.rm = TRUE),
    Acc_m   = mean(Accuracy,   na.rm = TRUE),
    Acc_sd  = sd(Accuracy,     na.rm = TRUE),
    Sens_m  = mean(Sensitivity,na.rm = TRUE),
    Sens_sd = sd(Sensitivity,  na.rm = TRUE),
    Spec_m  = mean(Specificity,na.rm = TRUE),
    Spec_sd = sd(Specificity,  na.rm = TRUE),
    Prec_m  = mean(Precision,  na.rm = TRUE),
    Prec_sd = sd(Precision,    na.rm = TRUE),
    F1_m    = mean(F1,         na.rm = TRUE),
    F1_sd   = sd(F1,           na.rm = TRUE),
    Thr     = mean(Best_Threshold, na.rm = TRUE),  # <-- renamed, no SD
    .groups = "drop"
  ) %>%
  arrange(Method, Step)

# Best subset = step with highest mean AUC per method
best_subset_metrics <- metrics_by_step %>%
  group_by(Method) %>%
  slice_max(order_by = AUC_m, n = 1, with_ties = FALSE) %>%
  ungroup() %>%
  rename(
    Best_Step               = Step,
    Num_Vars_In_Best_Subset = Num_Vars_In_Model
  )

# ==============================================================================
# 7. EXPORT FILES
# ==============================================================================
write.csv(history_df,          "Task7_Elimination_History_Summary.csv", row.names = FALSE)
write.csv(step_details_df,     "Task7_Variable_Ranks_Per_Step.csv",      row.names = FALSE)
write.csv(predictions_df,      "Task7_All_Predictions_By_Step.csv",      row.names = FALSE)
write.csv(threshold_table,     "Task7_Step_Level_Thresholds.csv",        row.names = FALSE)
write.csv(metrics_step_iter,   "Task7_Metrics_Per_Step_Per_Iter.csv",    row.names = FALSE)
write.csv(metrics_by_step,     "Task7_Metrics_By_Step_Summary.csv",      row.names = FALSE)
write.csv(best_subset_metrics, "Task7_Best_Subset_Metrics.csv",          row.names = FALSE)

cat("\nTask 7 Complete. Files saved.\n")

################################################################################
# Task 8 (Add-on): SHAP Robustness Check (All Methods)
# - Task 2 & Task 6: Step 1 only (Init full feature set) -> compare to VIP
# - Task 3 & Task 7: Best subset step (per method) -> compare to variable-rank path
################################################################################

# ---- Packages ----
# install.packages("fastshap")  # if needed
library(dplyr)
library(caret)
library(randomForest)
library(gbm)
library(xgboost)
library(fastshap)

# ---- Helper: XGBoost matrix (same idea as your script) ----
make_xgb_matrix_local <- function(df, target_col = "Outcome") {
  dummy <- dummyVars(formula = as.formula(paste("~ . -", target_col)), data = df)
  pred_mat <- predict(dummy, newdata = df)
  return(pred_mat)
}

# ---- Helper: run SHAP for Step 1 (full model) on repeated 80/20 splits ----
run_shap_step1 <- function(mydat_init, levels_vec, positive_label,
                           n_reps = 30, nsim_fastshap = 100,
                           out_prefix = "TaskX") {
  
  mydat_init <- mydat_init
  mydat_init$Outcome <- factor(mydat_init$Outcome, levels = levels_vec)
  
  all_vars <- setdiff(names(mydat_init), "Outcome")
  methods <- c("LogReg", "RF", "GBM", "XGBoost")
  
  shap_storage <- data.frame()
  
  # For comparability across runs
  set.seed(1122)
  
  for (method in methods) {
    
    for (i in 1:n_reps) {
      
      # Stratified split
      trainIndex <- createDataPartition(mydat_init$Outcome, p = 0.80, list = FALSE, times = 1)
      train_df <- mydat_init[trainIndex, , drop = FALSE]
      test_df  <- mydat_init[-trainIndex, , drop = FALSE]
      
      X_train <- train_df[, all_vars, drop = FALSE]
      X_test  <- test_df[,  all_vars, drop = FALSE]
      
      fit <- NULL
      
      # -------------------
      # 1) Logistic Regression
      # -------------------
      if (method == "LogReg") {
        fit <- glm(Outcome ~ ., data = train_df, family = "binomial")
        
        # fastshap needs a prediction wrapper that returns numeric probs
        pred_fun <- function(object, newdata) as.numeric(predict(object, newdata = newdata, type = "response"))
        
        set.seed(1122 + i)  # fastshap uses randomness
        shap_mat <- fastshap::explain(
          object = fit,
          X = X_train,
          newdata = X_test,
          pred_wrapper = pred_fun,
          nsim = nsim_fastshap,
          adjust = TRUE
        )
        
        imp <- colMeans(abs(shap_mat))
      }
      
      # -------------------
      # 2) Random Forest
      # -------------------
      if (method == "RF") {
        fit <- randomForest(Outcome ~ ., data = train_df, ntree = 500)
        
        pred_fun <- function(object, newdata) {
          as.numeric(predict(object, newdata = newdata, type = "prob")[, positive_label])
        }
        
        set.seed(1122 + i)
        shap_mat <- fastshap::explain(
          object = fit,
          X = X_train,
          newdata = X_test,
          pred_wrapper = pred_fun,
          nsim = nsim_fastshap,
          adjust = TRUE
        )
        
        imp <- colMeans(abs(shap_mat))
      }
      
      # -------------------
      # 3) GBM
      # -------------------
      if (method == "GBM") {
        train_gbm <- train_df
        train_gbm$Outcome <- ifelse(train_gbm$Outcome == positive_label, 1, 0)
        
        capture.output({
          fit <- gbm(
            Outcome ~ .,
            data = train_gbm,
            distribution = "bernoulli",
            n.trees = 100,
            interaction.depth = 3,
            shrinkage = 0.1,
            cv.folds = 0
          )
        })
        
        pred_fun <- function(object, newdata) {
          as.numeric(predict(object, newdata = newdata, n.trees = 100, type = "response"))
        }
        
        set.seed(1122 + i)
        shap_mat <- fastshap::explain(
          object = fit,
          X = X_train,
          newdata = X_test,
          pred_wrapper = pred_fun,
          nsim = nsim_fastshap,
          adjust = TRUE
        )
        
        imp <- colMeans(abs(shap_mat))
      }
      
      # -------------------
      # 4) XGBoost (use exact TreeSHAP via predcontrib)
      # -------------------
      if (method == "XGBoost") {
        
        train_x <- make_xgb_matrix_local(train_df)
        test_x  <- make_xgb_matrix_local(test_df)
        train_y <- ifelse(train_df$Outcome == positive_label, 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest  <- xgb.DMatrix(data = test_x)
        
        params <- list(objective = "binary:logistic", eval_metric = "logloss")
        
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 50)
        })
        
        shap_contrib <- predict(fit, dtest, predcontrib = TRUE)
        shap_contrib <- shap_contrib[, colnames(shap_contrib) != "BIAS", drop = FALSE]
        imp <- colMeans(abs(shap_contrib))
        
        # Ensure names exist
        if (is.null(names(imp))) names(imp) <- colnames(shap_contrib)
      }
      
      # Store per-iteration mean(|SHAP|) per feature
      shap_storage <- rbind(
        shap_storage,
        data.frame(
          Iteration = i,
          Method = method,
          Feature = names(imp),
          MeanAbsSHAP = as.numeric(imp),
          stringsAsFactors = FALSE
        )
      )
    } # end reps
  } # end methods
  
  # Aggregate across reps
  shap_agg <- shap_storage %>%
    group_by(Method, Feature) %>%
    summarise(
      MeanAbsSHAP = mean(MeanAbsSHAP, na.rm = TRUE),
      SDAbsSHAP   = sd(MeanAbsSHAP, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(Method, desc(MeanAbsSHAP))
  
  write.csv(shap_storage, paste0(out_prefix, "_SHAP_Raw_ByIter.csv"), row.names = FALSE)
  write.csv(shap_agg,     paste0(out_prefix, "_SHAP_Aggregated.csv"), row.names = FALSE)
  
  return(list(raw = shap_storage, agg = shap_agg))
}

# ---- Helper: reconstruct variable set for a given Method at a given Step (Task3/7) ----
vars_at_step <- function(all_predictors, history_df_method, step) {
  # history_df_method has one row per Step, and Removed_Variable for that step
  # Variables IN step s = all_predictors minus Removed_Variable from steps 1..(s-1)
  if (step <= 1) return(all_predictors)
  removed_before <- history_df_method$Removed_Variable[history_df_method$Step %in% 1:(step - 1)]
  setdiff(all_predictors, removed_before)
}

# ---- Helper: run SHAP for best subset step (Task3/7) ----
run_shap_best_subset <- function(mydat_init, levels_vec, positive_label,
                                 best_subset_csv, history_csv,
                                 n_reps = 30, nsim_fastshap = 100,
                                 out_prefix = "TaskY") {
  
  mydat_init <- mydat_init
  mydat_init$Outcome <- factor(mydat_init$Outcome, levels = levels_vec)
  all_predictors <- setdiff(names(mydat_init), "Outcome")
  
  best_df <- read.csv(best_subset_csv, stringsAsFactors = FALSE)
  hist_df <- read.csv(history_csv, stringsAsFactors = FALSE)
  
  # Ensure Step is numeric
  if ("Best_Step" %in% names(best_df)) best_df$Best_Step <- as.integer(best_df$Best_Step)
  hist_df$Step <- as.integer(hist_df$Step)
  
  methods <- unique(best_df$Method)
  
  shap_storage <- data.frame()
  
  set.seed(1122)
  
  for (method in methods) {
    
    best_step <- best_df$Best_Step[best_df$Method == method][1]
    hist_m <- subset(hist_df, Method == method)
    
    curr_vars <- vars_at_step(all_predictors, hist_m, best_step)
    
    for (i in 1:n_reps) {
      
      trainIndex <- createDataPartition(mydat_init$Outcome, p = 0.80, list = FALSE, times = 1)
      train_df <- mydat_init[trainIndex, c("Outcome", curr_vars), drop = FALSE]
      test_df  <- mydat_init[-trainIndex, c("Outcome", curr_vars), drop = FALSE]
      
      X_train <- train_df[, curr_vars, drop = FALSE]
      X_test  <- test_df[,  curr_vars, drop = FALSE]
      
      fit <- NULL
      
      if (method == "LogReg") {
        fit <- glm(Outcome ~ ., data = train_df, family = "binomial")
        pred_fun <- function(object, newdata) as.numeric(predict(object, newdata = newdata, type = "response"))
        
        set.seed(1122 + i)
        shap_mat <- fastshap::explain(fit, X = X_train, newdata = X_test, pred_wrapper = pred_fun,
                                      nsim = nsim_fastshap, adjust = TRUE)
        imp <- colMeans(abs(shap_mat))
      }
      
      if (method == "RF") {
        fit <- randomForest(Outcome ~ ., data = train_df, ntree = 500)
        pred_fun <- function(object, newdata) as.numeric(predict(object, newdata = newdata, type = "prob")[, positive_label])
        
        set.seed(1122 + i)
        shap_mat <- fastshap::explain(fit, X = X_train, newdata = X_test, pred_wrapper = pred_fun,
                                      nsim = nsim_fastshap, adjust = TRUE)
        imp <- colMeans(abs(shap_mat))
      }
      
      if (method == "GBM") {
        train_gbm <- train_df
        train_gbm$Outcome <- ifelse(train_gbm$Outcome == positive_label, 1, 0)
        
        capture.output({
          fit <- gbm(Outcome ~ ., data = train_gbm, distribution = "bernoulli",
                     n.trees = 100, interaction.depth = 3, shrinkage = 0.1, cv.folds = 0)
        })
        
        pred_fun <- function(object, newdata) as.numeric(predict(object, newdata = newdata, n.trees = 100, type = "response"))
        
        set.seed(1122 + i)
        shap_mat <- fastshap::explain(fit, X = X_train, newdata = X_test, pred_wrapper = pred_fun,
                                      nsim = nsim_fastshap, adjust = TRUE)
        imp <- colMeans(abs(shap_mat))
      }
      
      if (method == "XGBoost") {
        train_x <- make_xgb_matrix_local(train_df)
        test_x  <- make_xgb_matrix_local(test_df)
        train_y <- ifelse(train_df$Outcome == positive_label, 1, 0)
        
        dtrain <- xgb.DMatrix(data = train_x, label = train_y)
        dtest  <- xgb.DMatrix(data = test_x)
        
        params <- list(objective = "binary:logistic", eval_metric = "logloss")
        
        capture.output({
          fit <- xgb.train(params = params, data = dtrain, nrounds = 100)
        })
        
        shap_contrib <- predict(fit, dtest, predcontrib = TRUE)
        shap_contrib <- shap_contrib[, colnames(shap_contrib) != "BIAS", drop = FALSE]
        imp <- colMeans(abs(shap_contrib))
        if (is.null(names(imp))) names(imp) <- colnames(shap_contrib)
      }
      
      shap_storage <- rbind(
        shap_storage,
        data.frame(
          Iteration = i,
          Method = method,
          Best_Step = best_step,
          Feature = names(imp),
          MeanAbsSHAP = as.numeric(imp),
          stringsAsFactors = FALSE
        )
      )
    }
  }
  
  shap_agg <- shap_storage %>%
    group_by(Method, Best_Step, Feature) %>%
    summarise(
      MeanAbsSHAP = mean(MeanAbsSHAP, na.rm = TRUE),
      SDAbsSHAP   = sd(MeanAbsSHAP, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    arrange(Method, desc(MeanAbsSHAP))
  
  write.csv(shap_storage, paste0(out_prefix, "_SHAP_Raw_ByIter_BestSubset.csv"), row.names = FALSE)
  write.csv(shap_agg,     paste0(out_prefix, "_SHAP_Aggregated_BestSubset.csv"), row.names = FALSE)
  
  return(list(raw = shap_storage, agg = shap_agg))
}

# ==============================================================================
# A) Task 2: CS vs CR (Init, Step 1 only)  ----
# ==============================================================================
# Rebuild mydat_init exactly as your Task 2 expects (Outcome + cols 5..end of mydat_task1)
mydat_init_T2 <- mydat_task1[, c(1, 5:ncol(mydat_task1))]
res_T2_shap <- run_shap_step1(
  mydat_init = mydat_init_T2,
  levels_vec = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"),
  positive_label = "CISPLATIN RESISTANT",
  n_reps = 30,
  nsim_fastshap = 100,
  out_prefix = "Task2"
)

# ==============================================================================
# B) Task 3: CS vs CR (Best subset step per method)  ----
# ==============================================================================
# Uses files that Task 3 already exports
res_T3_shap <- run_shap_best_subset(
  mydat_init = mydat_init_T2,
  levels_vec = c("CISPLATIN SENSITIVE", "CISPLATIN RESISTANT"),
  positive_label = "CISPLATIN RESISTANT",
  best_subset_csv = "Task3_Best_Subset_Metrics.csv",
  history_csv     = "Task3_Elimination_History_Summary.csv",
  n_reps = 30,
  nsim_fastshap = 100,
  out_prefix = "Task3"
)

# ==============================================================================
# C) Task 6: Control vs Cancer (Init, Step 1 only)  ----
# ==============================================================================
mydat_init_T6 <- mydat_task5_init
res_T6_shap <- run_shap_step1(
  mydat_init = mydat_init_T6,
  levels_vec = c("Control", "Cancer"),
  positive_label = "Cancer",
  n_reps = 30,
  nsim_fastshap = 100,
  out_prefix = "Task6"
)

# ==============================================================================
# D) Task 7: Control vs Cancer (Best subset step per method)  ----
# ==============================================================================
res_T7_shap <- run_shap_best_subset(
  mydat_init = mydat_init_T6,
  levels_vec = c("Control", "Cancer"),
  positive_label = "Cancer",
  best_subset_csv = "Task7_Best_Subset_Metrics.csv",
  history_csv     = "Task7_Elimination_History_Summary.csv",
  n_reps = 30,
  nsim_fastshap = 100,
  out_prefix = "Task7"
)

# ==============================================================================
# (Optional) Agreement check vs VIP tables (Step 1 tasks only: Task2, Task6)
# - Your code exports per-method VIP tables like Task2_VIP_Aggregated_<Method>.csv
# ==============================================================================
compare_shap_vs_vip <- function(shap_agg_csv, vip_prefix, out_csv) {
  
  shap <- read.csv(shap_agg_csv, stringsAsFactors = FALSE)
  
  # Expect VIP files: paste0(vip_prefix, "_", Method, ".csv")
  methods <- unique(shap$Method)
  out <- data.frame()
  
  for (m in methods) {
    vip_file <- paste0(vip_prefix, "_", m, ".csv")
    if (!file.exists(vip_file)) next
    
    vip <- read.csv(vip_file, stringsAsFactors = FALSE)
    
    # VIP columns usually: Method, Variable, Mean_Importance, SD_Importance
    # SHAP columns: Method, Feature, MeanAbsSHAP, SDAbsSHAP
    sub_s <- subset(shap, Method == m)
    sub_v <- vip
    
    merged <- merge(sub_v, sub_s, by.x = "Variable", by.y = "Feature", all = FALSE)
    
    # Rank agreement + top-k overlap
    merged$rank_vip  <- rank(-merged$Mean_Importance, ties.method = "average")
    merged$rank_shap <- rank(-merged$MeanAbsSHAP, ties.method = "average")
    
    rho <- suppressWarnings(cor(merged$rank_vip, merged$rank_shap, method = "spearman", use = "complete.obs"))
    
    topk <- function(df, col, k) head(df[order(-df[[col]]), "Variable"], k)
    top10_overlap <- length(intersect(topk(merged, "Mean_Importance", 10), topk(merged, "MeanAbsSHAP", 10))) / 10
    top20_overlap <- length(intersect(topk(merged, "Mean_Importance", 20), topk(merged, "MeanAbsSHAP", 20))) / 20
    
    out <- rbind(out, data.frame(
      Method = m,
      SpearmanRankCorrelation = rho,
      Top10Overlap = top10_overlap,
      Top20Overlap = top20_overlap
    ))
  }
  
  write.csv(out, out_csv, row.names = FALSE)
  return(out)
}

# Example usage:
compare_shap_vs_vip("Task2_SHAP_Aggregated.csv", "Task2_VIP_Aggregated", "Task2_SHAP_vs_VIP_Agreement.csv")
compare_shap_vs_vip("Task6_SHAP_Aggregated.csv", "Task6_VIP_Aggregated", "Task6_SHAP_vs_VIP_Agreement.csv")

cat("\nTask 8 SHAP add-on complete. SHAP CSVs exported.\n")
