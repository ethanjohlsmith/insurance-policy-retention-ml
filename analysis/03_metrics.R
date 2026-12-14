# -----------------------------------------------------------------------------
# 03_metrics.R - test-set metrics for all three models from the saved
# prediction files (outputs/pred_*.csv). Every model is scored on the same
# 86,970-policy test set (test_30perc.rds).
#   Rscript analysis/03_metrics.R
# -----------------------------------------------------------------------------
suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(yardstick); library(rlang) })

CLASSES <- c("ACT", "SUR", "CAN_LAP")
MODELS  <- c(mlr = "Penalised multinomial logistic", fda = "FDA-MARS",
             hgb = "Histogram gradient boosting")
files   <- c(mlr = "outputs/pred_mlr.csv", fda = "outputs/pred_fdamars.csv",
             hgb = "outputs/pred_hgb.csv")

preds <- lapply(files, function(f) {
  d <- read.csv(f, check.names = FALSE)
  d$truth <- factor(d$truth, levels = CLASSES)
  d$pred  <- factor(d$pred,  levels = CLASSES)
  d
})
stopifnot(length(unique(sapply(preds, nrow))) == 1,
          all(sapply(preds, function(d) identical(d$truth, preds$fda$truth))))  # same test set

per_class <- list(); overall <- list(); confusion <- list(); roc <- list()
for (m in names(MODELS)) {
  d  <- preds[[m]]
  cm <- table(Observed = d$truth, Predicted = d$pred)
  confusion[[m]] <- as.data.frame(cm) %>% mutate(model = MODELS[[m]])
  n  <- sum(cm)
  pc <- lapply(CLASSES, function(k) {
    TP <- cm[k, k]; FN <- sum(cm[k, ]) - TP; FP <- sum(cm[, k]) - TP; TN <- n - TP - FN - FP
    sens <- TP / (TP + FN); spec <- TN / (TN + FP); prec <- TP / (TP + FP)
    bin <- d %>% mutate(y = factor(ifelse(truth == k, k, "other"), levels = c(k, "other")))
    auc <- roc_auc(bin, truth = y, !!sym(k))$.estimate
    roc[[paste(m, k)]] <<- roc_curve(bin, truth = y, !!sym(k)) %>%
      mutate(model = MODELS[[m]], class = k)
    data.frame(model = MODELS[[m]], class = k, Sensitivity = sens, Specificity = spec,
               Precision = prec, F1 = 2 * prec * sens / (prec + sens),
               `Balanced accuracy` = (sens + spec) / 2, AUC = auc, check.names = FALSE)
  })
  per_class[[m]] <- bind_rows(pc)
  ht <- roc_auc(d, truth = truth, all_of(CLASSES), estimator = "hand_till")$.estimate
  overall[[m]] <- data.frame(model = MODELS[[m]], Accuracy = sum(diag(cm)) / n,
                             `Macro F1` = mean(per_class[[m]]$F1),
                             `Micro F1` = sum(diag(cm)) / n,   # equals accuracy for single-label multiclass
                             `Balanced accuracy` = mean(per_class[[m]]$Sensitivity),
                             `Hand-Till AUC` = ht, check.names = FALSE)
}

write.csv(bind_rows(per_class), "outputs/metrics_per_class.csv", row.names = FALSE)
write.csv(bind_rows(overall),   "outputs/metrics_overall.csv",   row.names = FALSE)
write.csv(bind_rows(confusion), "outputs/confusion.csv",        row.names = FALSE)

# Thin ROC curves to ~400 points per curve for the web
roc_df <- bind_rows(roc) %>% filter(is.finite(.threshold)) %>%
  mutate(fpr = 1 - specificity) %>%
  group_by(model, class) %>%
  slice(unique(round(seq(1, n(), length.out = min(n(), 400))))) %>%
  ungroup() %>% select(model, class, fpr, tpr = sensitivity)
roc_df <- bind_rows(roc_df,
                    distinct(roc_df, model, class) %>% mutate(fpr = 0, tpr = 0),
                    distinct(roc_df, model, class) %>% mutate(fpr = 1, tpr = 1)) %>%
  arrange(model, class, fpr, tpr)
write.csv(roc_df, "outputs/roc_curves.csv", row.names = FALSE)

print(bind_rows(overall), digits = 4)
print(bind_rows(per_class), digits = 4)
