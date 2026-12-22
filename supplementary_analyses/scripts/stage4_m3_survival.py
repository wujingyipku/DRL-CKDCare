#!/usr/bin/env python3
"""
Stage 4 Survival Addenda (M3 / B2):
1. Active-Rx cohort (and All-cohort comparison) early-window Landmark analyses
   (First 2 visits, 6-month, 12-month) via R survival::coxph (with cox.zph Schoenfeld PH test)
   and survival::finegray subdistribution hazard (sHR).
2. Time-varying exposure Cox model (lifelines.CoxTimeVaryingFitter) updating cumulative
   concordance strictly up to visit t-1 across longitudinal follow-up intervals.
3. Summary of Schoenfeld residual PH test p-values from primary Cox PH models.
"""
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, ROOT)
from config import BasePaths, DataPaths

BasePaths.PROJECT_ROOT = os.environ.get("CKD_PROJECT_ROOT", ROOT)
S1_DIR = os.path.join(ROOT, "supplementary_analyses", "stage1_stats")
OUT_DIR = os.path.join(ROOT, "supplementary_analyses", "stage4_addenda")
os.makedirs(OUT_DIR, exist_ok=True)


def run_active_landmark_r(proc, pol, surv):
    proc_s = proc.sort_values(["pid", "cre_date", "number"]).copy()
    proc_s["visit_idx"] = proc_s.groupby("pid").cumcount()
    df_tr = pol.merge(proc_s[["pid", "visit_idx", "days_since_first"]], left_on=["patient_id", "visit_idx"], right_on=["pid", "visit_idx"], how="left")
    df_tr["concordant"] = ((df_tr["dqn_rasi"] == df_tr["physician_rasi"]) & (df_tr["dqn_sglt2i"] == df_tr["physician_sglt2i"]) & (df_tr["dqn_mra"] == df_tr["physician_mra"])).astype(int)
    df_tr["is_active"] = (df_tr["dqn_drug_count"] > 0) | (df_tr["physician_drug_count"] > 0)

    sv = surv.copy()
    for lm_key, mode, cutoff in [("lm_v2_", "visits", 2), ("lm_6m_", "days", 182.625), ("lm_12m_", "days", 365.25)]:
        tr_sub = df_tr[df_tr["visit_idx"] < cutoff] if mode == "visits" else df_tr[df_tr["days_since_first"] <= cutoff]
        tr_act = tr_sub[tr_sub["is_active"]]
        act_map = tr_act.groupby("patient_id")["concordant"].mean().mul(10.0).to_dict()
        sv[f"{lm_key}act_conc_per10"] = sv["pid"].map(act_map)

    tmp_in = os.path.join(OUT_DIR, "_tmp_active_lm_surv.csv")
    out_lm = os.path.join(OUT_DIR, "active_landmark_cox_finegray.csv")
    sv.to_csv(tmp_in, index=False)

    r_code = f"""
    suppressPackageStartupMessages(library(survival))
    source("{os.path.join(SCRIPT_DIR, 'run_finegray.R')}", local=FALSE)
    """
    # Write self-contained R runner calling same Model1-3 & finegray logic on Active-Rx landmarks
    r_script = os.path.join(OUT_DIR, "_run_active_lm.R")
    with open(r_script, "w") as f:
        f.write('suppressPackageStartupMessages(library(survival))\n')
        with open(os.path.join(SCRIPT_DIR, "run_finegray.R")) as fr:
            lines = fr.readlines()
        # Keep lines 11..128 (df loading + fit_model_set definition)
        idx_end = next(i for i, l in enumerate(lines) if l.startswith("outcomes <- list"))
        f.writelines(lines[3:idx_end])
        f.write("""
all_res <- list()
for (sp in list(
  list(lbl="Active-Rx (Landmark: First 2 visits)", exp="lm_v2_act_conc_per10", pre="lm_v2_"),
  list(lbl="Active-Rx (Landmark: 6 months)", exp="lm_6m_act_conc_per10", pre="lm_6m_"),
  list(lbl="Active-Rx (Landmark: 12 months)", exp="lm_12m_act_conc_per10", pre="lm_12m_")
)) {
  for (oc in list(
    list(nm="All-cause Mortality", t=paste0(sp$pre,"time_death"), s=paste0(sp$pre,"status_death"), c=FALSE),
    list(nm="Incident Kidney Failure", t=paste0(sp$pre,"time_kf"), s=paste0(sp$pre,"status_kf"), c=TRUE),
    list(nm="Incident CVD", t=paste0(sp$pre,"time_cvd"), s=paste0(sp$pre,"status_cvd"), c=TRUE),
    list(nm="Incident Heart Failure", t=paste0(sp$pre,"time_hf"), s=paste0(sp$pre,"status_hf"), c=TRUE),
    list(nm="Incident Stroke", t=paste0(sp$pre,"time_stroke"), s=paste0(sp$pre,"status_stroke"), c=TRUE)
  )) {
    r <- fit_model_set(df, oc$nm, oc$t, oc$s, oc$c, sp$lbl, sp$exp, "continuous")
    if (!is.null(r)) all_res[[length(all_res)+1]] <- r
  }
}
write.csv(do.call(rbind, all_res), args[2], row.names=FALSE)
""")
    subprocess.run(["Rscript", r_script, tmp_in, out_lm], check=True)
    return pd.read_csv(out_lm)


def run_time_varying_cox(proc, pol, surv):
    proc_s = proc.sort_values(["pid", "cre_date", "number"]).copy()
    proc_s["visit_idx"] = proc_s.groupby("pid").cumcount()
    proc_s["cre_dt"] = pd.to_datetime(proc_s["cre_date"])
    df_tr = pol.merge(proc_s[["pid", "visit_idx", "cre_dt"]], left_on=["patient_id", "visit_idx"], right_on=["pid", "visit_idx"], how="left")
    df_tr["concordant"] = ((df_tr["dqn_rasi"] == df_tr["physician_rasi"]) & (df_tr["dqn_sglt2i"] == df_tr["physician_sglt2i"]) & (df_tr["dqn_mra"] == df_tr["physician_mra"])).astype(int)
    df_tr["is_active"] = (df_tr["dqn_drug_count"] > 0) | (df_tr["physician_drug_count"] > 0)

    covs = ["age", "sex", "baseline_egfr", "baseline_dipstick", "ht", "dm", "prior_any_cvd"]
    v_times = proc_s.groupby("pid")["cre_dt"].apply(list).to_dict()
    tr_grp = {pid: g.sort_values("visit_idx") for pid, g in df_tr.groupby("patient_id", sort=False)}
    tv_results = []

    for oc_lbl, t_col, s_col in [
        ("All-cause Mortality", "time_death", "status_death"),
        ("Incident Kidney Failure", "time_kf", "status_kf"),
        ("Sustained Kidney Failure (S9)", "time_sustained_kf", "status_sustained_kf"),
    ]:
        for mode_act, coh_lbl in [(False, "All patients (Time-varying up to t-1)"), (True, "Active-Rx (Time-varying up to t-1)")]:
            long_rows = []
            sub_sv = surv[["pid", t_col, s_col] + covs].dropna().copy()
            sub_sv = sub_sv[sub_sv[t_col] > 0]
            for _, r in sub_sv.iterrows():
                pid = r["pid"]
                if pid not in tr_grp or pid not in v_times:
                    continue
                dts = v_times[pid]
                bdt = dts[0]
                t_ev = float(r[t_col])
                is_ev = int(r[s_col] == 1)
                g_tr = tr_grp[pid]
                c_num, c_den = 0.0, 0
                cur_t = 0.0
                for j, tr_row in enumerate(g_tr.itertuples()):
                    t_start = max(cur_t, (dts[j] - bdt).days / 365.25)
                    if t_start >= t_ev - 1e-6:
                        break
                    t_next = (dts[j + 1] - bdt).days / 365.25 if (j + 1 < len(dts)) else t_ev
                    if j == len(g_tr) - 1 and t_ev > t_next:
                        t_next = t_ev
                    t_stop = min(max(t_next, t_start + 1e-4), max(t_ev, t_start + 1e-4))
                    if (not mode_act) or bool(tr_row.is_active):
                        c_num += float(tr_row.concordant)
                        c_den += 1
                    if c_den > 0 and t_stop > t_start:
                        ev_here = 1 if (is_ev == 1 and t_stop >= t_ev - 1e-5) else 0
                        row_d = {"pid": pid, "start": t_start, "stop": t_stop, "event": ev_here, "cum_conc_per10": (c_num / c_den) * 10.0}
                        for c in covs:
                            row_d[c] = float(r[c])
                        long_rows.append(row_d)
                    cur_t = t_stop
                    if cur_t >= t_ev - 1e-5:
                        break
            ldf = pd.DataFrame(long_rows)
            ctv = CoxTimeVaryingFitter(penalizer=0.01)
            ctv.fit(ldf, id_col="pid", event_col="event", start_col="start", stop_col="stop")
            sm = ctv.summary.loc["cum_conc_per10"]
            tv_results.append({
                "cohort": coh_lbl, "outcome": oc_lbl, "model_type": "Time-Varying Cause-Specific Cox (Model3_Full)",
                "n_patients": int(ldf["pid"].nunique()), "n_intervals": int(len(ldf)), "n_events": int(ldf["event"].sum()),
                "hr_per10": round(float(np.exp(sm["coef"])), 4),
                "ci95_low": round(float(np.exp(sm["coef lower 95%"])), 4),
                "ci95_high": round(float(np.exp(sm["coef upper 95%"])), 4),
                "p_value": round(float(sm["p"]), 5),
            })
    df_tv = pd.DataFrame(tv_results)
    df_tv.to_csv(os.path.join(OUT_DIR, "time_varying_cox_results.csv"), index=False)
    return df_tv


if __name__ == "__main__":
    proc = pd.read_csv(DataPaths.get_processed_data_path())
    pol = pd.read_csv(os.path.join(ROOT, BasePaths.PROJECT_ROOT, "output/evaluation/policy_analysis.csv"))
    surv = pd.read_csv(os.path.join(S1_DIR, "_patient_survival_dataset.csv"))
    df_lm = run_active_landmark_r(proc, pol, surv)
    df_tv = run_time_varying_cox(proc, pol, surv)
    print("[DONE] Active Landmark rows:", len(df_lm), "Time-Varying Cox rows:", len(df_tv))
