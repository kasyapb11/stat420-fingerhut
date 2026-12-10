# ---- Sensitivity to unobserved confounding (Lecture 10, binary outcome) ----
library(arrow); library(data.table); library(xgboost)
setwd("~/Documents/UCLA/STAT 420/Finance - Final Project")
set.seed(2026)
pct <- function(x) sprintf("%.2f%%", 100 * x)

# ---- 1. Data: eligible single-account customers, outcome = shipped within 90 days ----
d <- as.data.table(read_parquet("accounts.parquet"))
d <- d[started_after_cutoff == TRUE]

# Keep customers with exactly one account before Jan 31 (no interference between
# accounts; counting only pre-blast accounts avoids selecting on post-treatment events)
library(DBI); library(duckdb)
con <- dbConnect(duckdb()); dbExecute(con, "INSTALL icu; LOAD icu;")
single <- dbGetQuery(con, "
  WITH a AS (SELECT account_id, MIN(customer_id) AS customer_id, MIN(event_timestamp) AS first_ts
             FROM 'events.parquet' GROUP BY account_id)
  SELECT account_id FROM a WHERE first_ts < '2022-01-31' AND customer_id IN (
    SELECT customer_id FROM a WHERE first_ts < '2022-01-31'
    GROUP BY customer_id HAVING COUNT(*) = 1)")
d <- d[account_id %in% single$account_id]

d[, Y := as.integer(!is.na(days_to_ship) & days_to_ship <= 90)]
d[, X := 1L - got_blast]          # flipped: X = 1 means NOT promoted, so TRR > 1

Z <- c("days_since_start", "n_promos_before", "n_catalogs_before",
       "n_cust_events_before", "n_cust_events_last30", "days_inactive_before",
       "ever_cart", "phone_approved")
z_bin <- c("ever_cart", "phone_approved")   # benchmarks (binary)

op_dat <- d[, c("Y", "X", Z), with = FALSE]
dim(op_dat); mean(op_dat$Y)

# ---- 2. Vignette helpers ----
fit_xgb <- function(df, y) {
  dtrain <- xgb.DMatrix(as.matrix(df), label = y)
  xgb.train(params = list(objective = "binary:logistic", eval_metric = "logloss",
                          eta = 0.05, max_depth = 3, nthread = 4),
            data = dtrain, nrounds = 150, verbose = 0)
}
predict_xgb <- function(model, newdata, intervention = NULL, X = "X") {
  d <- copy(newdata)
  if (!is.null(intervention)) d[, (X) := intervention]
  predict(model, as.matrix(d))
}

# ---- 3. Cross-fitted risks + LOCO quantities (vignette loop, unchanged) ----
x_nm <- "X"; y_nm <- "Y"; k <- 5L
fold_id <- sample(rep(seq_len(k), length.out = nrow(op_dat)))
df_y_all <- op_dat[, setdiff(names(op_dat), y_nm), with = FALSE]
y_all <- op_dat[[y_nm]]

s_y_x1 <- 0; s_y_x0 <- 0; n_tot <- 0L
zero <- setNames(numeric(length(z_bin)), z_bin)
s_z1_x1 <- s_z1_x0 <- s_z0_x1 <- s_z0_x0 <- zero
s_y_x1_z1 <- s_y_x1_z0 <- s_y_x0_z1 <- s_y_x0_z0 <- zero

for (fold in seq_len(k)) {
  idx_test <- which(fold_id == fold); idx_train <- which(fold_id != fold)
  n_tot <- n_tot + length(idx_test)
  
  outcome_model <- fit_xgb(df_y_all[idx_train], y_all[idx_train])
  outcome_test <- copy(df_y_all[idx_test])
  s_y_x1 <- s_y_x1 + sum(predict_xgb(outcome_model, outcome_test, intervention = 1L))
  s_y_x0 <- s_y_x0 + sum(predict_xgb(outcome_model, outcome_test, intervention = 0L))
  
  for (zj in z_bin) {
    selection_vars <- setdiff(names(op_dat), c(y_nm, zj))
    selection_data <- op_dat[, ..selection_vars]
    selection_model <- fit_xgb(selection_data[idx_train], op_dat[[zj]][idx_train])
    selection_test <- copy(selection_data[idx_test])
    q1 <- predict_xgb(selection_model, selection_test, intervention = 1L)
    q0 <- predict_xgb(selection_model, selection_test, intervention = 0L)
    s_z1_x1[zj] <- s_z1_x1[zj] + sum(q1);     s_z1_x0[zj] <- s_z1_x0[zj] + sum(q0)
    s_z0_x1[zj] <- s_z0_x1[zj] + sum(1 - q1); s_z0_x0[zj] <- s_z0_x0[zj] + sum(1 - q0)
    
    d1 <- copy(outcome_test); d0 <- copy(outcome_test)
    d1[, c("X", zj) := list(1L, 1L)]; d0[, c("X", zj) := list(1L, 0L)]
    s_y_x1_z1[zj] <- s_y_x1_z1[zj] + sum(predict_xgb(outcome_model, d1))
    s_y_x1_z0[zj] <- s_y_x1_z0[zj] + sum(predict_xgb(outcome_model, d0))
    d1[, X := 0L]; d0[, X := 0L]
    s_y_x0_z1[zj] <- s_y_x0_z1[zj] + sum(predict_xgb(outcome_model, d1))
    s_y_x0_z0[zj] <- s_y_x0_z0[zj] + sum(predict_xgb(outcome_model, d0))
  }
  cat("fold", fold, "done\n")
}

# ---- 4. TRR and E-value ----
risk_x1 <- s_y_x1 / n_tot          # P(ship | do(not promoted))
risk_x0 <- s_y_x0 / n_tot          # P(ship | do(promoted))
trr <- risk_x1 / risk_x0
rr_or <- max(trr, 1 / trr)                 # orient so RR >= 1 (vignette's question)
e_value <- rr_or + sqrt(rr_or * (rr_or - 1))
data.frame(Quantity = c("P(Y | do(not promoted))", "P(Y | do(promoted))", "TRR", "E-value"),
           Estimate = c(pct(risk_x1), pct(risk_x0), sprintf("%.2f", trr), sprintf("%.2f", e_value)))

# E-value for the confidence interval: use the CI end of your DML ATE
# (promoted minus not promoted, as a proportion) that is closest to zero.
evalue_ci <- function(ate_ci_upper, risk_not) {
  rr <- risk_not / (risk_not + ate_ci_upper)
  if (rr <= 1) return(1)            # CI includes 0, so E-value for the CI is 1
  rr + sqrt(rr * (rr - 1))
}
evalue_ci(0, risk_x1)               # all DML CIs now include 0, so this is 1

# ---- 5. LOCO benchmarks ----
rr_xz <- sapply(z_bin, function(zj) max(s_z1_x1[zj] / s_z1_x0[zj], s_z0_x1[zj] / s_z0_x0[zj]))
rr_yz <- sapply(z_bin, function(zj) {
  a <- s_y_x1_z1[zj] / s_y_x1_z0[zj]; b <- s_y_x0_z1[zj] / s_y_x0_z0[zj]
  max(a, b, 1 / a, 1 / b)
})
inverse_bias <- (rr_xz + rr_yz - 1) / (rr_xz * rr_yz)
loco <- data.frame(Hidden.covariate = z_bin,
                   RR_XZ = sprintf("%.2f", rr_xz), RR_ZY = sprintf("%.2f", rr_yz),
                   Adjusted.lower.bound = sprintf("%.2f", rr_or * inverse_bias))
loco[order(rr_xz, decreasing = TRUE), ]