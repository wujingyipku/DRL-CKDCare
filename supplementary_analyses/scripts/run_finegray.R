#!/usr/bin/env Rscript
suppressPackageStartupMessages(library(survival))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: run_finegray.R <input_csv> <output_csv>")
}
in_csv <- args[1]
out_csv <- args[2]

df <- read.csv(in_csv, stringsAsFactors = FALSE, na.strings = c("", "NA", "NaN"))

fit_model_set <- function(dat, outcome_name, time_col, status_col, is_competing,
                          cohort_label, exp_var, exp_type) {
  sub <- dat[!is.na(dat[[time_col]]) & !is.na(dat[[status_col]]) & !is.na(dat[[exp_var]]), ]
  sub <- sub[sub[[time_col]] > 0, ]
  if (nrow(sub) < 50) return(NULL)

  n_at_risk <- nrow(sub)
  n_events <- sum(sub[[status_col]] == 1)
  n_comp <- if (is_competing) sum(sub[[status_col]] == 2) else 0
  if (n_events < 5) return(NULL)

  cov_sets <- list(
    Model1_Crude = character(0),
    Model2_AgeSexStage = c("age", "sex", "baseline_egfr"),
    Model3_Full = c("age", "sex", "baseline_egfr", "baseline_dipstick",
                    "ht", "dm", "prior_any_cvd", "visit_freq_per_yr")
  )

  res_list <- list()

  for (m_name in names(cov_sets)) {
    covs <- cov_sets[[m_name]]
    keep_cols <- unique(c(time_col, status_col, exp_var, covs))
    mdat <- sub[complete.cases(sub[, keep_cols, drop = FALSE]), ]
    if (nrow(mdat) < 50 || sum(mdat[[status_col]] == 1) < 5) next

    if (exp_type == "factor3") {
      mdat[[exp_var]] <- factor(mdat[[exp_var]], levels = c("Low", "Medium", "High"))
      if (length(unique(mdat[[exp_var]])) < 2) next
    }

    rhs <- paste(c(exp_var, covs), collapse = " + ")

    # 1. Cause-specific Cox PH (event == 1; competing event == 2 censored)
    mdat$cs_event <- as.integer(mdat[[status_col]] == 1)
    f_cox <- as.formula(paste0("Surv(", time_col, ", cs_event) ~ ", rhs))
    cox_fit <- tryCatch(coxph(f_cox, data = mdat), error = function(e) NULL)

    ph_p <- NA_real_
    if (!is.null(cox_fit)) {
      zph <- tryCatch(cox.zph(cox_fit), error = function(e) NULL)
      if (!is.null(zph) && "GLOBAL" %in% rownames(zph$table)) {
        ph_p <- as.numeric(zph$table["GLOBAL", "p"])
      }
      s_cox <- summary(cox_fit)$coefficients
      terms <- grep(paste0("^", exp_var), rownames(s_cox), value = TRUE)
      for (tm in terms) {
        beta <- s_cox[tm, "coef"]
        se <- s_cox[tm, "se(coef)"]
        pval <- s_cox[tm, "Pr(>|z|)"]
        hr <- exp(beta)
        lo <- exp(beta - 1.96 * se)
        hi <- exp(beta + 1.96 * se)
        res_list[[length(res_list) + 1]] <- data.frame(
          cohort = cohort_label,
          outcome = outcome_name,
          model_type = if (is_competing) "Cause-Specific Cox" else "Cox PH",
          adjustment = m_name,
          exposure_term = tm,
          n_at_risk = nrow(mdat),
          n_events = sum(mdat$cs_event == 1),
          n_competing = if (is_competing) sum(mdat[[status_col]] == 2) else 0,
          hr_or_shr = round(hr, 4),
          ci95_low = round(lo, 4),
          ci95_high = round(hi, 4),
          p_value = round(pval, 5),
          ph_global_p = round(ph_p, 4),
          stringsAsFactors = FALSE
        )
      }
    }

    # 2. Fine-Gray subdistribution hazard (when competing death present)
    if (is_competing && sum(mdat[[status_col]] == 2) > 0) {
      mdat$fg_status <- factor(mdat[[status_col]], levels = c(0, 1, 2),
                               labels = c("censor", "event", "death"))
      f_fg_prep <- as.formula(paste0("Surv(", time_col, ", fg_status) ~ ."))
      fg_dat <- tryCatch(
        finegray(f_fg_prep, data = mdat[, c(time_col, "fg_status", exp_var, covs), drop = FALSE],
                 etype = "event"),
        error = function(e) NULL
      )
      if (!is.null(fg_dat) && nrow(fg_dat) > 0) {
        f_fg <- as.formula(paste0("Surv(fgstart, fgstop, fgstatus) ~ ", rhs))
        fg_fit <- tryCatch(coxph(f_fg, data = fg_dat, weights = fgwt), error = function(e) NULL)
        if (!is.null(fg_fit)) {
          s_fg <- summary(fg_fit)$coefficients
          terms <- grep(paste0("^", exp_var), rownames(s_fg), value = TRUE)
          se_col <- if ("robust se" %in% colnames(s_fg)) "robust se" else "se(coef)"
          for (tm in terms) {
            beta <- s_fg[tm, "coef"]
            se <- s_fg[tm, se_col]
            pval <- s_fg[tm, "Pr(>|z|)"]
            shr <- exp(beta)
            lo <- exp(beta - 1.96 * se)
            hi <- exp(beta + 1.96 * se)
            res_list[[length(res_list) + 1]] <- data.frame(
              cohort = cohort_label,
              outcome = outcome_name,
              model_type = "Fine-Gray sHR",
              adjustment = m_name,
              exposure_term = tm,
              n_at_risk = nrow(mdat),
              n_events = sum(mdat[[status_col]] == 1),
              n_competing = sum(mdat[[status_col]] == 2),
              hr_or_shr = round(shr, 4),
              ci95_low = round(lo, 4),
              ci95_high = round(hi, 4),
              p_value = round(pval, 5),
              ph_global_p = NA_real_,
              stringsAsFactors = FALSE
            )
          }
        }
      }
    }
  }
  if (length(res_list) == 0) return(NULL)
  do.call(rbind, res_list)
}

all_res <- list()
outcomes <- list(
  list(name = "All-cause mortality", t = "time_death", s = "status_death", comp = FALSE),
  list(name = "Incident KF", t = "time_kf", s = "status_kf", comp = TRUE),
  list(name = "Incident CVD", t = "time_cvd", s = "status_cvd", comp = TRUE),
  list(name = "Incident HF", t = "time_hf", s = "status_hf", comp = TRUE),
  list(name = "Incident Stroke", t = "time_stroke", s = "status_stroke", comp = TRUE),
  list(name = "Sustained KF (S9)", t = "time_sustained_kf", s = "status_sustained_kf", comp = TRUE)
)

exposures <- list(
  list(cohort = "All patients", var = "conc_per10", type = "cont"),
  list(cohort = "All patients", var = "conc_group", type = "factor3"),
  list(cohort = "Active-Rx (excl. 0==0)", var = "active_conc_per10", type = "cont"),
  list(cohort = "Active-Rx (excl. 0==0)", var = "active_conc_group", type = "factor3")
)

for (oc in outcomes) {
  if (!(oc$t %in% colnames(df)) || !(oc$s %in% colnames(df))) next
  for (ex in exposures) {
    if (!(ex$var %in% colnames(df))) next
    r <- fit_model_set(df, oc$name, oc$t, oc$s, oc$comp, ex$cohort, ex$var, ex$type)
    if (!is.null(r)) all_res[[length(all_res) + 1]] <- r
  }
}

# Landmark S10 columns if present
lm_specs <- list(
  list(label = "Landmark: First 2 visits", exp = "lm_v2_conc_per10", grp = "lm_v2_conc_group", prefix = "lm_v2_"),
  list(label = "Landmark: 6 months", exp = "lm_6m_conc_per10", grp = "lm_6m_conc_group", prefix = "lm_6m_"),
  list(label = "Landmark: 12 months", exp = "lm_12m_conc_per10", grp = "lm_12m_conc_group", prefix = "lm_12m_")
)
for (lm in lm_specs) {
  for (oc_short in c("death", "kf", "cvd", "hf", "stroke")) {
    tc <- paste0(lm$prefix, "time_", oc_short)
    sc <- paste0(lm$prefix, "status_", oc_short)
    if (!(tc %in% colnames(df)) || !(sc %in% colnames(df))) next
    is_comp <- (oc_short != "death")
    oc_label <- switch(oc_short,
      death = "All-cause mortality",
      kf = "Incident KF",
      cvd = "Incident CVD",
      hf = "Incident HF",
      stroke = "Incident Stroke"
    )
    for (pair in list(list(v = lm$exp, tp = "cont"), list(v = lm$grp, tp = "factor3"))) {
      if (pair$v %in% colnames(df)) {
        r <- fit_model_set(df, oc_label, tc, sc, is_comp, lm$label, pair$v, pair$tp)
        if (!is.null(r)) all_res[[length(all_res) + 1]] <- r
      }
    }
  }
}

if (length(all_res) > 0) {
  final_df <- do.call(rbind, all_res)
  write.csv(final_df, out_csv, row.names = FALSE)
  cat(sprintf("Saved %d Cox/Fine-Gray rows to %s\n", nrow(final_df), out_csv))
} else {
  stop("No Cox/Fine-Gray models succeeded!")
}
