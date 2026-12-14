# -----------------------------------------------------------------------------
# 01_prepare.R
#
# Builds every input the site and the Shinylive app need, from the saved files
# in the project folder. Run from the cv-site/ folder:
#   Rscript analysis/01_prepare.R
#
#   * FDA-MARS: the saved model (final_FDA_MARS_model.rds) is NOT refitted. It is
#     only used to score the saved 30% test set, and exported to JSON so the
#     browser app can reproduce its predictions.
#   * Penalised multinomial logistic regression (LASSO, glmnet): fitted on the
#     SAME training file (train_70perc_SMOTED.rds) and scored on the SAME test
#     file (test_30perc.rds) as FDA-MARS and the HGB classifier.
#   * EDA aggregates (no row-level data is published).
# -----------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(jsonlite)
  library(mda); library(earth); library(glmnet)
})

set.seed(2025)
root <- ".."                               # project folder holding the saved files
out  <- "outputs"; dir.create(out, showWarnings = FALSE); dir.create("checks", showWarnings = FALSE)
app  <- "app";     dir.create(app, showWarnings = FALSE)

CLASSES  <- c("ACT", "SUR", "CAN_LAP")
NUMERIC  <- c("INCOME", "PREMIUM", "PS_LAPSE1", "TERM")
FACTORS  <- c("SECTOR", "PAYMENT_MODE", "PAYER_GENDER", "PRODUCT_GROUP",
              "PAYER_AGE_GROUP", "PAYER_MARITAL_STATUS", "COMPANY_NAME",
              "PAYPOINT_NAME")
FEATURES <- c(NUMERIC, FACTORS)

train <- readRDS(file.path(root, "train_70perc_SMOTED.rds"))
test  <- readRDS(file.path(root, "test_30perc.rds"))
stopifnot(identical(levels(train$STATUS), CLASSES),
          identical(levels(test$STATUS),  CLASSES))
for (f in FACTORS) stopifnot(identical(levels(train[[f]]), levels(test[[f]])))
cat("train:", nrow(train), " test:", nrow(test), "\n")

# Shared split summary (used on the site)
split_tbl <- bind_rows(
  test  %>% count(STATUS) %>% mutate(set = "Test (30%)"),
  train %>% count(STATUS) %>% mutate(set = "Train (70%, SMOTE-NC)")
)
write.csv(split_tbl, file.path(out, "split_counts.csv"), row.names = FALSE)

# Factor levels: one source of truth for the app
levels_list <- lapply(setNames(FACTORS, FACTORS), function(f) levels(train[[f]]))
write_json(levels_list, file.path(app, "levels.json"), auto_unbox = TRUE, pretty = TRUE)

# -----------------------------------------------------------------------------
# 1. FDA-MARS: score the test set with the saved model (no refit)
# -----------------------------------------------------------------------------
fda <- readRDS(file.path(root, "final_FDA_MARS_model.rds"))
stopifnot(sum(fda$confusion) == nrow(train))   # was fitted on this exact training file

p_fda <- predict(fda, newdata = test, type = "posterior")[, CLASSES]
pred_fda <- data.frame(truth = test$STATUS, p_fda, check.names = FALSE)
pred_fda$pred <- factor(CLASSES[max.col(p_fda, ties.method = "first")], levels = CLASSES)
write.csv(pred_fda, file.path(out, "pred_fdamars.csv"), row.names = FALSE)

# Discriminant variates of a test sample (for the canonical-space scatter)
idx_var <- sample(nrow(test), 4000)
var_fda <- predict(fda, newdata = test[idx_var, ], type = "variates")
write.csv(data.frame(STATUS = test$STATUS[idx_var], v1 = var_fda[, 1], v2 = var_fda[, 2]),
          file.path(out, "fdamars_variates_sample.csv"), row.names = FALSE)

# MARS basis functions and coefficients
fit <- fda$fit
coef_tbl <- data.frame(term = rownames(fit$coefficients), round(fit$coefficients, 8),
                       row.names = NULL, check.names = FALSE)
names(coef_tbl)[-1] <- paste0("theta_", seq_len(ncol(coef_tbl) - 1))
write.csv(coef_tbl, file.path(out, "fdamars_terms.csv"), row.names = FALSE)
write.csv(data.frame(dimension = seq_along(fda$percent.explained),
                     cumulative_pct = as.numeric(fda$percent.explained)),
          file.path(out, "fdamars_percent_explained.csv"), row.names = FALSE)

# Export for the browser app: earth basis + FDA scoring constants
sel  <- fit$selected.terms
fda_export <- list(
  namesx       = fit$namesx,                         # model.matrix columns earth sees
  dirs         = unname(lapply(sel, function(i) as.numeric(fit$dirs[i, ]))),
  cuts         = unname(lapply(sel, function(i) as.numeric(fit$cuts[i, ]))),
  coefficients = unname(lapply(seq_len(nrow(fit$coefficients)), function(i) as.numeric(fit$coefficients[i, ]))),
  theta        = unname(lapply(seq_len(nrow(fda$theta.mod)), function(i) as.numeric(fda$theta.mod[i, ]))),
  values       = as.numeric(fda$values),
  means        = unname(lapply(seq_len(nrow(fda$means)), function(i) as.numeric(fda$means[i, ]))),
  prior        = as.numeric(fda$prior),
  dimension    = fda$dimension,
  classes      = rownames(fda$means),
  numeric      = NUMERIC,
  factors      = FACTORS
)
write_json(fda_export, file.path(app, "fdamars.json"), digits = NA, auto_unbox = TRUE)

# Reference predictions so the Python port can be checked against R
write.csv(cbind(test[1:300, FEATURES], p_fda[1:300, ]),
          file.path("checks", "fdamars_reference_300.csv"), row.names = FALSE)

# -----------------------------------------------------------------------------
# 2. Penalised multinomial logistic regression on the SAME split
# -----------------------------------------------------------------------------
form <- as.formula(paste("~", paste(FEATURES, collapse = " + ")))
x_tr <- model.matrix(form, train)[, -1]
x_te <- model.matrix(form, test)[, -1]
stopifnot(identical(colnames(x_tr), colnames(x_te)))

# Inverse class-frequency weights (as in the original report). On the SMOTE-NC
# balanced training set every class has the same count, so the weights are all 1.
w <- as.numeric(nrow(train) / (length(CLASSES) * table(train$STATUS)[as.character(train$STATUS)]))
cat("distinct class weights:", unique(round(w, 6)), "\n")

foldid <- sample(rep(1:5, length.out = nrow(train)))
t0 <- Sys.time()
cv_mlr <- cv.glmnet(x_tr, train$STATUS, family = "multinomial", alpha = 1,
                    weights = w, foldid = foldid, type.measure = "class",
                    nlambda = 60)
cat("cv.glmnet took", format(Sys.time() - t0), "\n")
saveRDS(cv_mlr, file.path(out, "mlr_cvglmnet.rds"))

write.csv(data.frame(log_lambda = log(cv_mlr$lambda), cvm = cv_mlr$cvm,
                     cvup = cv_mlr$cvup, cvlo = cv_mlr$cvlo, nzero = cv_mlr$nzero),
          file.path(out, "mlr_cv_curve.csv"), row.names = FALSE)
write_json(list(lambda_min = cv_mlr$lambda.min, lambda_1se = cv_mlr$lambda.1se),
           file.path(out, "mlr_lambdas.json"), auto_unbox = TRUE, digits = NA)

p_mlr <- predict(cv_mlr, newx = x_te, s = "lambda.min", type = "response")[, CLASSES, 1]
pred_mlr <- data.frame(truth = test$STATUS, p_mlr, check.names = FALSE)
pred_mlr$pred <- factor(CLASSES[max.col(p_mlr, ties.method = "first")], levels = CLASSES)
write.csv(pred_mlr, file.path(out, "pred_mlr.csv"), row.names = FALSE)

# Coefficients at lambda.min (original scale) -> site table + app JSON
cf <- coef(cv_mlr, s = "lambda.min")
coef_mat <- sapply(CLASSES, function(k) as.numeric(cf[[k]]))
rownames(coef_mat) <- rownames(cf[[1]])
write.csv(data.frame(term = rownames(coef_mat), coef_mat, row.names = NULL, check.names = FALSE),
          file.path(out, "mlr_coefficients.csv"), row.names = FALSE)
write_json(list(columns = rownames(coef_mat)[-1],
                intercept = as.numeric(coef_mat[1, ]),
                beta = unname(lapply(seq_len(nrow(coef_mat) - 1), function(i) as.numeric(coef_mat[i + 1, ]))),
                classes = CLASSES),
           file.path(app, "mlr.json"), digits = NA, auto_unbox = TRUE)
write.csv(cbind(test[1:300, FEATURES], p_mlr[1:300, ]),
          file.path("checks", "mlr_reference_300.csv"), row.names = FALSE)

# -----------------------------------------------------------------------------
# 3. EDA aggregates (cleaned data, before rare-level collapsing)
# -----------------------------------------------------------------------------
eda <- readRDS(file.path(root, "cleaned_selected_data_Ethan.rds")) %>%
  filter(STATUS != "EXP", PAYER_AGE_GROUP != "<18") %>%
  mutate(STATUS = factor(case_when(STATUS %in% c("CAN", "LAP") ~ "CAN_LAP",
                                   TRUE ~ as.character(STATUS)), levels = CLASSES),
         PAYER_AGE_GROUP = droplevels(PAYER_AGE_GROUP))
cat("EDA rows:", nrow(eda), "\n")

by_status <- function(var) {
  eda %>% count(level = .data[[var]], STATUS) %>%
    group_by(level) %>% mutate(group_n = sum(n), pct = 100 * n / group_n) %>%
    ungroup() %>% mutate(variable = var, level = as.character(level))
}
income_grp <- eda %>%
  mutate(INCOME_GROUP = cut(INCOME, c(-Inf, 1000, 5000, 10000, 20000, 50000, Inf),
                            labels = c("<1k", "1k-5k", "5k-10k", "10k-20k", "20k-50k", "50k+"),
                            right = FALSE))
eda_cat <- bind_rows(lapply(c("PAYMENT_MODE", "PRODUCT_GROUP", "PAYER_AGE_GROUP",
                              "PAYER_GENDER", "PAYER_MARITAL_STATUS"), by_status),
                     income_grp %>% count(level = INCOME_GROUP, STATUS) %>%
                       group_by(level) %>% mutate(group_n = sum(n), pct = 100 * n / group_n) %>%
                       ungroup() %>% mutate(variable = "INCOME_GROUP", level = as.character(level)))
write.csv(eda_cat, file.path(out, "eda_by_status.csv"), row.names = FALSE)
write.csv(eda %>% count(STATUS) %>% mutate(pct = 100 * n / sum(n)),
          file.path(out, "eda_status.csv"), row.names = FALSE)

# Numeric association (correlation) on the cleaned numeric variables
grp <-readRDS(file.path(root, "clean_selected_collapsed_grouped_Ethan.rds"))
cor_mat <- cor(grp[, c("INCOME", "PREMIUM", "TERM", "PS_LAPSE1", "PAYER_AGE_AT_COMMENCEMENT")])
write.csv(as.data.frame(as.table(cor_mat)) %>% setNames(c("var1", "var2", "r")),
          file.path(out, "eda_correlation.csv"), row.names = FALSE)

# Binned numeric distributions by status for the site and the app's explorer
numeric_bins <- function(var, breaks) {
  x <- grp[[var]]
  b <- cut(x, breaks, include.lowest = TRUE, right = FALSE)
  as.data.frame(table(bin = as.integer(b), STATUS = grp$STATUS)) %>%
    mutate(bin = as.integer(as.character(bin)),
           lo = breaks[bin], hi = breaks[bin + 1], variable = var) %>%
    rename(n = Freq)
}
bins_spec <- list(
  PREMIUM   = seq(0, 1000, by = 10),
  INCOME    = seq(0, 20000, by = 250),
  TERM      = seq(0, 100, by = 1),
  PS_LAPSE1 = seq(50, 100, by = 0.5),
  PAYER_AGE_AT_COMMENCEMENT = seq(18, 80, by = 1)
)
bins_tbl <- bind_rows(Map(numeric_bins, names(bins_spec), bins_spec))
write.csv(bins_tbl, file.path(out, "eda_numeric_bins.csv"), row.names = FALSE)
write.csv(bins_tbl, file.path(app, "eda_numeric_bins.csv"), row.names = FALSE)
write.csv(eda_cat, file.path(app, "eda_by_status.csv"), row.names = FALSE)
write_json(lapply(bins_spec, function(b) c(min(b), max(b))), file.path(app, "bins_range.json"))
for (v in names(bins_spec)) {
  cat(sprintf("%s: %.2f%% of rows inside the binned range\n", v,
              100 * mean(grp[[v]] >= min(bins_spec[[v]]) & grp[[v]] < max(bins_spec[[v]]))))
}

# -----------------------------------------------------------------------------
# 4. Pre- vs post-cleaning summaries (raw extract vs cleaned modelling data)
# -----------------------------------------------------------------------------
raw <- read.csv(file.path(root, "data", "data.csv"))
num <- function(x) suppressWarnings(as.numeric(gsub("[,$ ]", "", x)))
summ <- function(x) { x <- x[!is.na(x)]
  c(Min = min(x), Q1 = unname(quantile(x, .25)), Median = median(x), Mean = mean(x),
    Q3 = unname(quantile(x, .75)), Max = max(x)) }
clean_cols <- c(PREMIUM = "PREMIUM", INCOME = "INCOME", TERM = "TERM", PS_LAPSE1 = "PS_LAPSE1")
raw_cols   <- c(PREMIUM = "PREMIUM", INCOME = "INCOME", TERM = "TERM", PS_LAPSE1 = "ps_lapse1")
prepost <- bind_rows(lapply(names(clean_cols), function(v) bind_rows(
  data.frame(variable = v, stage = "Raw extract", t(summ(num(raw[[raw_cols[v]]])))),
  data.frame(variable = v, stage = "Cleaned", t(summ(grp[[clean_cols[v]]]))))))
write.csv(prepost, file.path(out, "pre_post_cleaning.csv"), row.names = FALSE)
write.csv(data.frame(stage = c("Raw extract", "After de-duplication (report)", "Modelling data"),
                     rows = c(nrow(raw), 295813, nrow(grp))),
          file.path(out, "row_counts.csv"), row.names = FALSE)

cat("Done.\n")
