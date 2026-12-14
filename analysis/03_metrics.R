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

# -----------------------------------------------------------------------------
# Constants for the app: real class mix (prior correction), a typical-policy
# baseline (for explanations), what-if ranges, preset profiles, test scores.
# The test set keeps the portfolio's real class mix (stratified split).
# -----------------------------------------------------------------------------
library(jsonlite)
test <- readRDS("../test_30perc.rds")
NUMERIC <- c("INCOME", "PREMIUM", "PS_LAPSE1", "TERM")
FACTORS <- c("SECTOR", "PAYMENT_MODE", "PAYER_GENDER", "PRODUCT_GROUP", "PAYER_AGE_GROUP",
             "PAYER_MARITAL_STATUS", "COMPANY_NAME", "PAYPOINT_NAME")
mode_of <- function(x) names(sort(table(x), decreasing = TRUE))[1]
typical <- function(d) c(lapply(setNames(NUMERIC, NUMERIC), function(v) unname(round(median(d[[v]]), 1))),
                         lapply(setNames(FACTORS, FACTORS), function(v) mode_of(d[[v]])))
preset_of <- function(...) {
  f <- list(...); d <- test
  for (k in names(f)) d <- d[d[[k]] == f[[k]], ]
  out <- typical(d); out[names(f)] <- f; out$n <- nrow(d); out
}
ov <- bind_rows(overall)
write_json(list(
  priors   = as.list(prop.table(table(test$STATUS))[CLASSES]),
  baseline = typical(test),
  ranges   = lapply(setNames(NUMERIC, NUMERIC), function(v) unname(quantile(test[[v]], c(.02, .98)))),
  presets  = list(
    typical_funeral = preset_of(PRODUCT_GROUP = "FUNERAL", PAYMENT_MODE = "RSO", PAYPOINT_NAME = "PAYPOINT224"),  # most common real combination
    young_risk_debit = preset_of(PRODUCT_GROUP = "RISK", PAYMENT_MODE = "ADD", PAYER_AGE_GROUP = "18-25"),
    older_invest_rso = preset_of(PRODUCT_GROUP = "INVEST", PAYMENT_MODE = "RSO", PAYER_AGE_GROUP = "46-55"),
    risk_rso_mid = preset_of(PRODUCT_GROUP = "RISK", PAYMENT_MODE = "RSO", PAYER_AGE_GROUP = "36-45")),
  metrics  = setNames(lapply(seq_len(nrow(ov)), function(i) list(macro_f1 = ov$`Macro F1`[i], accuracy = ov$Accuracy[i])),
                      c("mlr", "fda", "hgb"))
), "app/app_constants.json", auto_unbox = TRUE, digits = 6, pretty = TRUE)
cat("wrote app/app_constants.json\n")

# FDA-MARS class centroids in the discriminant space (from the saved model, via
# app/fdamars.json). With equal priors the model predicts the nearest centroid,
# so these define the decision regions drawn in the report.
fj <- jsonlite::fromJSON("app/fdamars.json")
write.csv(data.frame(STATUS = fj$classes, c1 = fj$means[, 1], c2 = fj$means[, 2], prior = fj$prior),
          "outputs/fdamars_centroids.csv", row.names = FALSE)
cat("wrote outputs/fdamars_centroids.csv\n")
