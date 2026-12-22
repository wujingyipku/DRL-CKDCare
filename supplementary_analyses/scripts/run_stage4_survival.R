#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
pat <- read.csv(args[1], stringsAsFactors = FALSE, na.strings = c("", "NA", "NaN"))
tv  <- read.csv(args[2], stringsAsFactors = FALSE, na.strings = c("", "NA", "NaN"))
out_csv <- args[3]
covs <- c("age", "sex", "baseline_egfr", "baseline_dipstick", "ht", "dm", "prior_any_cvd", "visit_freq_per_yr")
res <- list()

fit_cs_fg <- function(dat, cohort_lbl, oc_lbl, tcol, scol, is_comp, exp_col) {
  keep <- unique(c(tcol, scol, exp_col, covs))
  sub <- dat[complete.cases(dat[, keep, drop = FALSE]), ]
  sub <- sub[sub[[tcol]] > 0, ]
  if (nrow(sub) < 40 || sum(sub[[scol]] == 1) < 5) return()
  sub$cs_ev <- as.integer(sub[[scol]] == 1)
  rhs <- paste(c(exp_col, covs), collapse = " + ")
  cf <- tryCatch(coxph(as.formula(paste0("Surv(", tcol, ", cs_ev) ~ ", rhs)), data = sub), error = function(e) NULL)
  if (!is.null(cf)) {
    zph <- tryCatch(cox.zph(cf), error = function(e) NULL)
    php <- if (!is.null(zph) && "GLOBAL" %in% rownames(zph$table)) as.numeric(zph$table["GLOBAL", "p"]) else NA_real_
    sc <- summary(cf)$coefficients
    b <- sc[exp_col, "coef"]; se <- sc[exp_col, "se(coef)"]; pv <- sc[exp_col, "Pr(>|z|)"]
    res[[length(res) + 1]] <<- data.frame(
      analysis = cohort_lbl, outcome = oc_lbl, model_type = if (is_comp) "Cause-Specific Cox" else "Cox PH",
      exposure = exp_col, n_at_risk = nrow(sub), n_events = sum(sub$cs_ev),
      hr_or_shr = round(exp(b), 4), ci95_low = round(exp(b - 1.96 * se), 4), ci95_high = round(exp(b + 1.96 * se), 4),
      p_value = round(pv, 5), ph_global_p = round(php, 4), stringsAsFactors = FALSE)
  }
  if (is_comp && sum(sub[[scol]] == 2) > 0) {
    sub$fgs <- factor(sub[[scol]], levels = c(0, 1, 2), labels = c("censor", "event", "death"))
    fgd <- tryCatch(finegray(as.formula(paste0("Surv(", tcol, ", fgs) ~ .")),
                             data = sub[, c(tcol, "fgs", exp_col, covs), drop = FALSE], etype = "event"), error = function(e) NULL)
    if (!is.null(fgd) && nrow(fgd) > 0) {
      fgf <- tryCatch(coxph(as.formula(paste0("Surv(fgstart, fgstop, fgstatus) ~ ", rhs)), data = fgd, weights = fgwt), error = function(e) NULL)
      if (!is.null(fgf)) {
        sc <- summary(fgf)$coefficients
        b <- sc[exp_col, "coef"]; se <- sc[exp_col, "robust se"]; pv <- sc[exp_col, "Pr(>|z|)"]
        res[[length(res) + 1]] <<- data.frame(
          analysis = cohort_lbl, outcome = oc_lbl, model_type = "Fine-Gray Competing Risk",
          exposure = exp_col, n_at_risk = nrow(sub), n_events = sum(sub[[scol]] == 1),
          hr_or_shr = round(exp(b), 4), ci95_low = round(exp(b - 1.96 * se), 4), ci95_high = round(exp(b + 1.96 * se), 4),
          p_value = round(pv, 5), ph_global_p = NA_real_, stringsAsFactors = FALSE)
      }
    }
  }
}

ocs <- list(c("All-Cause Mortality", "death", 0), c("Incident Kidney Failure", "kf", 1),
            c("Incident CVD", "cvd", 1), c("Incident Heart Failure", "hf", 1), c("Incident Stroke", "stroke", 1))
for (lm in list(c("Active-Rx Landmark: First 2 visits", "lm_v2_"), c("Active-Rx Landmark: 6 months", "lm_6m_"), c("Active-Rx Landmark: 12 months", "lm_12m_"))) {
  for (o in ocs) fit_cs_fg(pat, lm[1], o[1], paste0(lm[2], "time_", o[2]), paste0(lm[2], "status_", o[2]), as.integer(o[3]) == 1, paste0(lm[2], "active_conc_per10"))
}
# B5: Exclude <=90-day crash-landers (incident KF within 90 days of index visit)
no_crash <- pat[!( !is.na(pat$status_kf) & pat$status_kf == 1 & !is.na(pat$time_kf) & pat$time_kf <= (90.0 / 365.25) ), ]
fit_cs_fg(no_crash, "All Patients (Excl. <=90d Crash-Landers)", "Incident Kidney Failure", "time_kf", "status_kf", TRUE, "conc_per10")
fit_cs_fg(no_crash[!is.na(no_crash$active_conc_per10), ], "Active-Rx (Excl. <=90d Crash-Landers)", "Incident Kidney Failure", "time_kf", "status_kf", TRUE, "active_conc_per10")

# Time-varying counting-process Cox with cluster-robust SE by patient
for (tv_sp in list(c("Time-Varying Cumulative Concordance (All Patients)", "tv_all_conc_per10"),
                   c("Time-Varying Cumulative Concordance (Active-Rx)", "tv_act_conc_per10"))) {
  for (o in ocs) {
    oc <- o[2]; sub <- tv[tv[[paste0("keep_", oc)]] == 1 & !is.na(tv[[tv_sp[2]]]), ]
    sub <- sub[sub[[paste0("stop_", oc)]] > sub$tstart, ]
    if (nrow(sub) < 50 || sum(sub[[paste0("ev_", oc)]]) < 5) next
    rhs <- paste(c(tv_sp[2], covs), collapse = " + ")
    cf <- tryCatch(coxph(as.formula(paste0("Surv(tstart, stop_", oc, ", ev_", oc, ") ~ ", rhs)), data = sub, cluster = pid), error = function(e) NULL)
    if (!is.null(cf)) {
      sc <- summary(cf)$coefficients; b <- sc[tv_sp[2], "coef"]
      se <- if ("robust se" %in% colnames(sc)) sc[tv_sp[2], "robust se"] else sc[tv_sp[2], "se(coef)"]
      res[[length(res) + 1]] <- data.frame(
        analysis = tv_sp[1], outcome = o[1], model_type = "Time-Varying Cox (Cluster-Robust)",
        exposure = tv_sp[2], n_at_risk = length(unique(sub$pid)), n_events = sum(sub[[paste0("ev_", oc)]]),
        hr_or_shr = round(exp(b), 4), ci95_low = round(exp(b - 1.96 * se), 4), ci95_high = round(exp(b + 1.96 * se), 4),
        p_value = round(sc[tv_sp[2], "Pr(>|z|)"], 5), ph_global_p = NA_real_, stringsAsFactors = FALSE)
    }
  }
}
write.csv(do.call(rbind, res), out_csv, row.names = FALSE)
