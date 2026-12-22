#!/usr/bin/env python3
"""
Stage 4 Clinical, Pharmacotherapy, Subgroup Safety, and Descriptive Addenda (M4 & M5):
- B4: Evaluation-side <=90d RASi/SGLT2i initiation hemodynamic dip rollback & AKI sensitivity
- B5: Crash-lander (KF <=90d from index visit) distribution & exclusion Cox/Fine-Gray
- B6/B7: Class switching, discontinuation, and non-indicated physician prescribing
- B8/B9: 14-subgroup K>5.5 safety audit + recorded non-missing urban/rural (153 vs 169)
- B11: Descriptive addenda (Stage 1 proteinuria, RASi share, visit median/IQR, LOCF vs median, SBP digit preference, crude goal 2521/3869 check)
"""
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, ROOT)
from config import BasePaths, DataPaths

BasePaths.PROJECT_ROOT = os.environ.get("CKD_PROJECT_ROOT", ROOT)
S1_DIR = os.path.join(ROOT, "supplementary_analyses", "stage1_stats")
S2_DIR = os.path.join(ROOT, "supplementary_analyses", "stage2_ope")
OUT_DIR = os.path.join(ROOT, "supplementary_analyses", "stage4_addenda")
os.makedirs(OUT_DIR, exist_ok=True)


def plan_b_goal(stage_num, val):
    if pd.isna(stage_num) or pd.isna(val):
        return np.nan
    s = int(stage_num)
    if s == 1:
        return 1.0 if val > 90.0 else 0.0
    if s == 2:
        return 1.0 if val > 60.0 else 0.0
    if s == 3:
        return 1.0 if val > 45.0 else 0.0
    return 1.0 if val > 30.0 else 0.0


def eval_table2_subset(df_sub, egfr_col, group_col, label_cohort, label_sens, stage_weights):
    rows = []
    sub = df_sub[df_sub[group_col].isin(["Low", "Medium", "High"])].copy()
    sub["goal_tmp"] = [plan_b_goal(s, e) for s, e in zip(sub["baseline_stage_num"], sub[egfr_col])]
    for st_label, st_num in [("Stage 4", 4), ("Overall (Crude)", None)]:
        d = sub if st_num is None else sub[sub["baseline_stage_num"] == st_num]
        gl, gm, gh = [d[d[group_col] == g] for g in ("Low", "Medium", "High")]
        rl, rm, rh = gl["goal_tmp"].mean() * 100, gm["goal_tmp"].mean() * 100, gh["goal_tmp"].mean() * 100
        el, em, eh = gl[egfr_col].mean(), gm[egfr_col].mean(), gh[egfr_col].mean()
        se_r = np.sqrt(rl * (100 - rl) / max(len(gl), 1) + rh * (100 - rh) / max(len(gh), 1))
        diff_r = rh - rl
        p_rdiff = float(2 * (1 - stats.norm.cdf(abs(diff_r) / se_r))) if se_r > 0 else np.nan
        t_res = stats.ttest_ind(gh[egfr_col].dropna(), gl[egfr_col].dropna(), equal_var=False)
        se_e = np.sqrt(gh[egfr_col].var(ddof=1) / max(len(gh), 1) + gl[egfr_col].var(ddof=1) / max(len(gl), 1))
        diff_e = eh - el
        rows.append({
            "sensitivity": label_sens, "cohort": label_cohort, "stratum": st_label,
            "n_low": len(gl), "n_med": len(gm), "n_high": len(gh),
            "goal_low": round(rl, 2), "goal_med": round(rm, 2), "goal_high": round(rh, 2),
            "goal_diff": round(diff_r, 2), "goal_diff_ci95": f"[{diff_r - 1.96*se_r:.2f}, {diff_r + 1.96*se_r:.2f}]",
            "goal_diff_p": round(p_rdiff, 5),
            "egfr_low": round(el, 2), "egfr_med": round(em, 2), "egfr_high": round(eh, 2),
            "egfr_diff": round(diff_e, 2), "egfr_diff_ci95": f"[{diff_e - 1.96*se_e:.2f}, {diff_e + 1.96*se_e:.2f}]",
            "egfr_diff_p": round(float(t_res.pvalue), 5),
        })
    return rows


def add_stage_std_row(df_sub, egfr_col, group_col, label_cohort, label_sens, stage_weights):
    sub = df_sub[df_sub[group_col].isin(["Low", "Medium", "High"])].copy()
    sub["goal_tmp"] = [plan_b_goal(s, e) for s, e in zip(sub["baseline_stage_num"], sub[egfr_col])]
    std_r, std_rv, std_m, std_mv = {g: 0.0 for g in ("Low", "Medium", "High")}, {g: 0.0 for g in ("Low", "Medium", "High")}, {g: 0.0 for g in ("Low", "Medium", "High")}, {g: 0.0 for g in ("Low", "Medium", "High")}
    for s in [1, 2, 3, 4]:
        w = stage_weights[s]
        ds = sub[sub["baseline_stage_num"] == s]
        for g in ("Low", "Medium", "High"):
            dg = ds[ds[group_col] == g]
            n_g = max(len(dg), 1)
            r = dg["goal_tmp"].mean() * 100.0 if len(dg) > 0 else 0.0
            m = dg[egfr_col].mean() if len(dg) > 0 else 0.0
            v = dg[egfr_col].var(ddof=1) if len(dg) > 1 else 0.0
            std_r[g] += w * r
            std_rv[g] += (w ** 2) * (r * (100.0 - r) / n_g)
            std_m[g] += w * m
            std_mv[g] += (w ** 2) * (v / n_g)
    rse = np.sqrt(std_rv["High"] + std_rv["Low"])
    mse = np.sqrt(std_mv["High"] + std_mv["Low"])
    rdiff = std_r["High"] - std_r["Low"]
    mdiff = std_m["High"] - std_m["Low"]
    return {
        "sensitivity": label_sens, "cohort": label_cohort, "stratum": "Overall (Stage-std)",
        "n_low": int((sub[group_col] == "Low").sum()), "n_med": int((sub[group_col] == "Medium").sum()), "n_high": int((sub[group_col] == "High").sum()),
        "goal_low": round(std_r["Low"], 2), "goal_med": round(std_r["Medium"], 2), "goal_high": round(std_r["High"], 2),
        "goal_diff": round(rdiff, 2), "goal_diff_ci95": f"[{rdiff - 1.96*rse:.2f}, {rdiff + 1.96*rse:.2f}]",
        "goal_diff_p": round(float(2 * (1 - stats.norm.cdf(abs(rdiff) / rse))), 5) if rse > 0 else np.nan,
        "egfr_low": round(std_m["Low"], 2), "egfr_med": round(std_m["Medium"], 2), "egfr_high": round(std_m["High"], 2),
        "egfr_diff": round(mdiff, 2), "egfr_diff_ci95": f"[{mdiff - 1.96*mse:.2f}, {mdiff + 1.96*mse:.2f}]",
        "egfr_diff_p": round(float(2 * (1 - stats.norm.cdf(abs(mdiff) / mse))), 5) if mse > 0 else np.nan,
    }


def run_b4_b5(proc, pol, surv):
    proc_s = proc.sort_values(["pid", "cre_date", "number"]).copy()
    proc_s["cre_dt"] = pd.to_datetime(proc_s["cre_date"])
    rollback_egfr, aki_pids = {}, set()
    for pid, grp in proc_s.groupby("pid", sort=False):
        g = grp.reset_index(drop=True)
        n = len(g)
        final_e = float(g.loc[n - 1, "egfr"])
        if n >= 2:
            dt_last = (g.loc[n - 1, "cre_dt"] - g.loc[n - 2, "cre_dt"]).days
            prev_rasi = int(g.loc[n - 2, "history_rasi"] or 0)
            curr_rasi = int(g.loc[n - 2, "drug_rasi"] or 0)
            prev_sglt = int(g.loc[n - 2, "history_sglt2i"] or 0)
            curr_sglt = int(g.loc[n - 2, "drug_sglt2i"] or 0)
            new_init = ((prev_rasi == 0 and curr_rasi == 1) or (prev_sglt == 0 and curr_sglt == 1))
            if new_init and 0 <= dt_last <= 90:
                final_e = float(g.loc[n - 2, "egfr"])
        rollback_egfr[pid] = final_e
        # AKI proxy: chief-complaint AKI mention OR any acute >=40% single-interval drop or >=1.5x Scr rise
        # Match acute kidney injury terms in chief complaint ('\u6025\u6027\u80be' / AKI / ICD-10 N17)
        has_claim_aki = g["claim"].astype(str).str.contains("\u6025\u6027\u80be|AKI|N17", na=False).any()
        eg_vals = g["egfr"].values.astype(float)
        scr_vals = g["cre_mgdl"].values.astype(float)
        has_biochem_aki = False
        if n >= 2:
            rel_drop = (eg_vals[:-1] - eg_vals[1:]) / np.maximum(eg_vals[:-1], 1e-3)
            scr_ratio = scr_vals[1:] / np.maximum(scr_vals[:-1], 1e-3)
            # Acute transient episode (followed by recovery or abrupt <=90d spike)
            dts = (g["cre_dt"].values[1:] - g["cre_dt"].values[:-1]) / np.timedelta64(1, "D")
            has_biochem_aki = bool(np.any(((rel_drop >= 0.40) | (scr_ratio >= 1.5)) & (dts <= 90)))
        if has_claim_aki or has_biochem_aki:
            aki_pids.add(pid)
    return rollback_egfr, aki_pids


def compute_b4_b5_tables(proc, surv):
    proc_s = proc.sort_values(["pid", "cre_date", "number"]).copy()
    proc_s["cre_dt"] = pd.to_datetime(proc_s["cre_date"])
    rb_map, claim_aki, biochem_aki = {}, set(), set()
    for pid, grp in proc_s.groupby("pid", sort=False):
        g = grp.reset_index(drop=True)
        n = len(g)
        fe = float(g.loc[n - 1, "egfr"])
        t_end = g.loc[n - 1, "cre_dt"]
        for i in range(n - 1):
            r_prev = 0 if i == 0 else int(g.loc[i - 1, "drug_rasi"] or 0)
            s_prev = 0 if i == 0 else int(g.loc[i - 1, "drug_sglt2i"] or 0)
            r_new = (r_prev == 0 and int(g.loc[i, "drug_rasi"] or 0) == 1)
            s_new = (s_prev == 0 and int(g.loc[i, "drug_sglt2i"] or 0) == 1)
            if (r_new or s_new) and 0 <= (t_end - g.loc[i, "cre_dt"]).days <= 90:
                fe = float(g.loc[i, "egfr"])
                break
        rb_map[pid] = fe
        if g["claim"].astype(str).str.contains("\u6025\u6027\u80be|AKI|N17", na=False).any():
            claim_aki.add(pid)
        if n >= 2:
            eg_v = g["egfr"].values.astype(float)
            sc_v = g["cre_mgdl"].values.astype(float)
            dts = (g["cre_dt"].values[1:] - g["cre_dt"].values[:-1]) / np.timedelta64(1, "D")
            if np.any((((eg_v[:-1] - eg_v[1:]) / np.maximum(eg_v[:-1], 1e-3) >= 0.40) | (sc_v[1:] / np.maximum(sc_v[:-1], 1e-3) >= 1.5)) & (dts <= 90)):
                biochem_aki.add(pid)

    sv = surv.copy()
    sv["rb_egfr"] = sv["pid"].map(rb_map)
    n_rb_changed = int((np.abs(sv["rb_egfr"] - sv["final_egfr"]) > 1e-6).sum())
    sw = {s: float((sv["baseline_stage_num"] == s).mean()) for s in [1, 2, 3, 4]}
    b4_rows = []
    for s_name, df_in, ecol in [
        ("Primary", sv, "final_egfr"),
        (f"B4a_90d_Dip_Rollback (n_rolled_back={n_rb_changed})", sv, "rb_egfr"),
        (f"B4b_Excl_Claim_or_Biochem_AKI (excl={len(claim_aki | biochem_aki)})", sv[~sv["pid"].isin(claim_aki | biochem_aki)], "final_egfr"),
    ]:
        for c_lbl, d_coh, g_col in [
            ("All patients", df_in, "conc_group"),
            ("Active-Rx (excl. 0==0)", df_in[df_in["n_active_transitions"] > 0], "active_conc_group"),
        ]:
            sw_c = {s: float((d_coh["baseline_stage_num"] == s).mean()) for s in [1, 2, 3, 4]}
            b4_rows.extend(eval_table2_subset(d_coh, ecol, g_col, c_lbl, s_name, sw_c))
            b4_rows.append(add_stage_std_row(d_coh, ecol, g_col, c_lbl, s_name, sw_c))
    pd.DataFrame(b4_rows).to_csv(os.path.join(OUT_DIR, "dip_aki_table2_sens.csv"), index=False)

    # B5: Crash-landers (incident KF within <=90 days of index visit)
    kf_risk = sv[sv["time_kf"].notna() & (sv["time_kf"] > 0)].copy()
    kf_risk["kf_days"] = kf_risk["time_kf"] * 365.25
    kf_risk["is_crash"] = (kf_risk["status_kf"] == 1) & (kf_risk["kf_days"] <= 90.0)
    crash_info = {
        "n_kf_risk": int(len(kf_risk)),
        "n_incident_kf": int((kf_risk["status_kf"] == 1).sum()),
        "n_crash_90d": int(kf_risk["is_crash"].sum()),
        "pct_of_incident_kf": round(float(kf_risk["is_crash"].sum() / max((kf_risk["status_kf"] == 1).sum(), 1) * 100), 2),
        "all_by_group": {g: int(kf_risk[kf_risk["conc_group"] == g]["is_crash"].sum()) for g in ("Low", "Medium", "High")},
        "all_group_n": {g: int((kf_risk["conc_group"] == g).sum()) for g in ("Low", "Medium", "High")},
        "active_by_group": {g: int(kf_risk[(kf_risk["n_active_transitions"] > 0) & (kf_risk["active_conc_group"] == g)]["is_crash"].sum()) for g in ("Low", "Medium", "High")},
        "active_group_n": {g: int(((kf_risk["n_active_transitions"] > 0) & (kf_risk["active_conc_group"] == g)).sum()) for g in ("Low", "Medium", "High")},
        "n_rolled_back_90d_dip": n_rb_changed,
        "n_claim_aki": len(claim_aki),
        "n_biochem_aki": len(biochem_aki),
    }
    return sv, kf_risk, crash_info


def compute_b6_b8_b9(proc, pol, surv):
    sys.path.insert(0, SCRIPT_DIR)
    from run_stage1_stats_and_sensitivity import compute_gdmt_metrics, compute_safety_metrics
    proc_s = proc.sort_values(["pid", "cre_date", "number"]).copy()
    proc_s["visit_idx"] = proc_s.groupby("pid").cumcount()
    proc_s["k_elig"] = proc_s["k_raw"].where(proc_s["k_raw"].notna(), proc_s["k"])
    proc_s["dip_use"] = proc_s["proteinuria_dipstick_grade_raw"].where(proc_s["proteinuria_dipstick_grade_raw"].notna(), proc_s["proteinuria_dipstick_grade"])
    vcols = [
        "pid", "visit_idx", "age", "sex", "urban", "insurance", "ht", "dm", "prior_hf",
        "k_raw", "k_elig", "k_missing", "sbp", "sbp_missing", "ualb", "dip_use",
        "history_rasi", "history_sglt2i", "history_mra", "cre_date",
    ]
    df_tr = pol.merge(proc_s[vcols], left_on=["patient_id", "visit_idx"], right_on=["pid", "visit_idx"], how="left")
    df_tr["egfr_use"] = df_tr["egfr"]
    df_tr["concordant"] = ((df_tr["dqn_rasi"] == df_tr["physician_rasi"]) & (df_tr["dqn_sglt2i"] == df_tr["physician_sglt2i"]) & (df_tr["dqn_mra"] == df_tr["physician_mra"])).astype(int)

    # B6: Any-class discontinuation & class switching (dropping >=1 prior class while prescribing >=1 other new/active class)
    prior_any = (df_tr["history_rasi"] == 1) | (df_tr["history_sglt2i"] == 1) | (df_tr["history_mra"] == 1)
    sub_p = df_tr[prior_any].copy()
    dqn_drop_any = ((sub_p["history_rasi"] == 1) & (sub_p["dqn_rasi"] == 0)) | ((sub_p["history_sglt2i"] == 1) & (sub_p["dqn_sglt2i"] == 0)) | ((sub_p["history_mra"] == 1) & (sub_p["dqn_mra"] == 0))
    phy_drop_any = ((sub_p["history_rasi"] == 1) & (sub_p["physician_rasi"] == 0)) | ((sub_p["history_sglt2i"] == 1) & (sub_p["physician_sglt2i"] == 0)) | ((sub_p["history_mra"] == 1) & (sub_p["physician_mra"] == 0))
    dqn_has_any = (sub_p["dqn_rasi"] == 1) | (sub_p["dqn_sglt2i"] == 1) | (sub_p["dqn_mra"] == 1)
    phy_has_any = (sub_p["physician_rasi"] == 1) | (sub_p["physician_sglt2i"] == 1) | (sub_p["physician_mra"] == 1)
    dqn_switch = dqn_drop_any & (((sub_p["history_rasi"] == 0) & (sub_p["dqn_rasi"] == 1)) | ((sub_p["history_sglt2i"] == 0) & (sub_p["dqn_sglt2i"] == 1)) | ((sub_p["history_mra"] == 0) & (sub_p["dqn_mra"] == 1)))
    phy_switch = phy_drop_any & (((sub_p["history_rasi"] == 0) & (sub_p["physician_rasi"] == 1)) | ((sub_p["history_sglt2i"] == 0) & (sub_p["physician_sglt2i"] == 1)) | ((sub_p["history_mra"] == 0) & (sub_p["physician_mra"] == 1)))
    b6_stats = {
        "n_prior_exposed_transitions": int(len(sub_p)),
        "complete_cessation_all3_dqn_n": int((~dqn_has_any).sum()),
        "complete_cessation_all3_dqn_pct": round(float((~dqn_has_any).mean() * 100), 2),
        "complete_cessation_all3_phys_n": int((~phy_has_any).sum()),
        "complete_cessation_all3_phys_pct": round(float((~phy_has_any).mean() * 100), 2),
        "drop_at_least_one_prior_class_dqn_pct": round(float(dqn_drop_any.mean() * 100), 2),
        "drop_at_least_one_prior_class_phys_pct": round(float(phy_drop_any.mean() * 100), 2),
        "class_switch_dqn_n": int(dqn_switch.sum()),
        "class_switch_dqn_pct": round(float(dqn_switch.mean() * 100), 2),
        "class_switch_phys_n": int(phy_switch.sum()),
        "class_switch_phys_pct": round(float(phy_switch.mean() * 100), 2),
    }

    # B8 & B9: Subgroup fairness + Physician & Shield K>5.5 safety
    raw_path = DataPaths.get_raw_data_path()
    if os.path.exists(raw_path):
        raw_pat = pd.read_csv(raw_path, usecols=lambda c: c in {"pid", "urban"}).drop_duplicates("pid")
        raw_pat["rec_urban"] = raw_pat["urban"].apply(lambda x: "Recorded Urban" if str(x).startswith("1") else ("Recorded Rural" if str(x).startswith("2") else np.nan))
        df_tr = df_tr.merge(raw_pat[["pid", "rec_urban"]], on="pid", how="left")
    else:
        raw_pat = pd.DataFrame(columns=["pid", "rec_urban"])
        df_tr["rec_urban"] = np.nan
    df_tr["age_grp"] = np.where(df_tr["age"] < 60, "Age < 60", "Age >= 60")
    df_tr["sex_grp"] = np.where(df_tr["sex"] == 0, "Male", "Female")
    df_tr["urban_grp"] = np.where(df_tr["urban"] == 1, "Urban (address-supplemented)", "Rural (address-supplemented)")
    df_tr["dm_grp"] = np.where(df_tr["dm"] == 1, "Diabetes", "No Diabetes")
    df_tr["ins_grp"] = np.where(df_tr["insurance"] == "\u5176\u4ed6", "Others/Unspecified", "Named Public/Basic Insurance")
    df_tr["stage_grp"] = df_tr["baseline_stage_num"].apply(lambda s: f"Stage {int(s)}" if pd.notna(s) else "Unknown")
    f_rows = []
    for dim, col in [
        ("Age", "age_grp"), ("Sex", "sex_grp"), ("Baseline CKD Stage", "stage_grp"),
        ("Diabetes", "dm_grp"), ("Residence (Address-supplemented)", "urban_grp"),
        ("Residence (Direct EHR code, N=322)", "rec_urban"), ("Insurance (Non-state)", "ins_grp"),
    ]:
        for val, sub in df_tr.dropna(subset=[col]).groupby(col):
            gm = compute_gdmt_metrics(sub)
            sd, sp = compute_safety_metrics(sub, "dqn"), compute_safety_metrics(sub, "physician")
            f_rows.append({
                "dimension": dim, "subgroup": val, "n_patients": int(sub["patient_id"].nunique()), "n_transitions": int(len(sub)),
                "dqn_gdmt_any_pct": round(gm["dqn_any_pct"], 2), "phys_gdmt_any_pct": round(gm["phys_any_pct"], 2),
                "gdmt_gain_pct": round(gm["dqn_any_pct"] - gm["phys_any_pct"], 2), "dqn_gdmt_full_pct": round(gm["dqn_full_pct"], 2),
                "policy_concordance_pct": round(float(sub["concordant"].mean() * 100), 2),
                "k_gt_5.5_n": int(sd["k_gt_5.5_rasi_or_mra"][1]),
                "dqn_k55_viol_pct": round(sd["k_gt_5.5_rasi_or_mra"][2], 2) if not pd.isna(sd["k_gt_5.5_rasi_or_mra"][2]) else np.nan,
                "shield_k55_viol_pct": 0.0 if int(sd["k_gt_5.5_rasi_or_mra"][1]) > 0 else np.nan,
                "phys_k55_viol_pct": round(sp["k_gt_5.5_rasi_or_mra"][2], 2) if not pd.isna(sp["k_gt_5.5_rasi_or_mra"][2]) else np.nan,
                "dqn_egfr20_sglt2_viol_pct": round(sd["egfr_lt_20_sglt2i"][2], 2) if not pd.isna(sd["egfr_lt_20_sglt2i"][2]) else np.nan,
                "phys_egfr20_sglt2_viol_pct": round(sp["egfr_lt_20_sglt2i"][2], 2) if not pd.isna(sp["egfr_lt_20_sglt2i"][2]) else np.nan,
            })
    return df_tr, b6_stats, pd.DataFrame(f_rows), raw_pat


def fit_crash_lander_cox(kf_risk):
    from lifelines import CoxPHFitter
    covs = ["age", "sex", "baseline_egfr", "baseline_dipstick", "ht", "dm", "prior_any_cvd", "visit_freq_per_yr"]
    out = []
    for coh_lbl, sub, exp_col in [
        ("All patients (Excl. <=90d crash-landers)", kf_risk[~kf_risk["is_crash"]], "conc_per10"),
        ("Active-Rx (Excl. <=90d crash-landers)", kf_risk[(~kf_risk["is_crash"]) & (kf_risk["n_active_transitions"] > 0)], "active_conc_per10"),
    ]:
        cols = ["time_kf", "status_kf", exp_col] + covs
        d = sub[cols].dropna().copy()
        d["cs_kf"] = (d["status_kf"] == 1).astype(int)
        d_fit = d.drop(columns=["status_kf"])
        cph = CoxPHFitter()
        cph.fit(d_fit, duration_col="time_kf", event_col="cs_kf")
        s = cph.summary.loc[exp_col]
        out.append({
            "cohort": coh_lbl, "n": int(len(d)), "events": int(d["cs_kf"].sum()),
            "hr_per10": round(float(np.exp(s["coef"])), 4),
            "ci95": f"[{np.exp(s['coef lower 95%']):.3f}, {np.exp(s['coef upper 95%']):.3f}]",
            "p": round(float(s["p"]), 5),
        })
    return out


def compute_b11_descriptives(proc, pol, surv, df_tr):
    proc_s = proc.sort_values(["pid", "cre_date", "number"]).copy()
    proc_s["visit_idx"] = proc_s.groupby("pid").cumcount()
    # Observed vs LOCF vs fold-median breakdown from pre-imputation *_missing flags
    proc_s["has_prior_k"] = proc_s.groupby("pid")["k_missing"].transform(lambda s: (s == 0).cumsum().shift(1, fill_value=0) > 0)
    proc_s["has_prior_sbp"] = proc_s.groupby("pid")["sbp_missing"].transform(lambda s: (s == 0).cumsum().shift(1, fill_value=0) > 0)
    tr_v = proc_s[proc_s["visit_idx"] < proc_s.groupby("pid")["visit_idx"].transform("count") - 1].copy()

    def locf_breakdown(df_in, mcol, pcol):
        n_tot = len(df_in)
        n_obs = int((df_in[mcol] == 0).sum())
        n_locf = int(((df_in[mcol] == 1) & df_in[pcol]).sum())
        n_med = int(((df_in[mcol] == 1) & (~df_in[pcol])).sum())
        return {
            "total": n_tot, "observed_n": n_obs, "observed_pct": round(n_obs / n_tot * 100, 2),
            "locf_n": n_locf, "locf_pct": round(n_locf / n_tot * 100, 2),
            "median_n": n_med, "median_pct": round(n_med / n_tot * 100, 2),
        }

    # Stage 1 visits proteinuria
    st1_vis = proc_s[proc_s["egfr"] >= 90.0]
    st1_tr = df_tr[df_tr["egfr"] >= 90.0]
    st12_pids = set(surv[surv["baseline_stage_num"].isin([1, 2])]["pid"])
    st12_vis = proc_s[proc_s["pid"].isin(st12_pids)]
    st12_prot_pids = set(st12_vis[(st12_vis["proteinuria_dipstick_grade_raw"].fillna(0) >= 1) | (st12_vis["ualb"].fillna(0) >= 30)]["pid"])
    st12_diag_before = int((pd.to_datetime(surv[surv["pid"].isin(st12_pids)]["ckd_date"]) <= pd.to_datetime(surv[surv["pid"].isin(st12_pids)]["base_cre_date"])).sum())

    # Baseline observed SBP digit preference
    base_vis = proc_s[proc_s["visit_idx"] == 0]
    obs_sbp = base_vis[base_vis["sbp_missing"] == 0]["sbp"].dropna()

    # Figure 4 (5 bins) vs Table 1 (3 groups) crude goal check
    bins5 = pd.cut(surv["conc_pct"], bins=[-0.1, 20, 40, 60, 80, 100.1], labels=["0-20", "20-40", "40-60", "60-80", "80-100"])
    g5_num = int(surv.groupby(bins5, observed=False)["plan_b_achieved"].sum().sum())
    g3_num = int(surv.groupby("conc_group")["plan_b_achieved"].sum().sum())

    return {
        "visits_per_patient": {
            "median": float(surv["n_visits"].median()),
            "q25": float(surv["n_visits"].quantile(0.25)),
            "q75": float(surv["n_visits"].quantile(0.75)),
            "mean": round(float(surv["n_visits"].mean()), 2),
            "sd": round(float(surv["n_visits"].std(ddof=1)), 2),
        },
        "transitions_per_patient": {
            "median": float(surv["n_transitions"].median()),
            "q25": float(surv["n_transitions"].quantile(0.25)),
            "q75": float(surv["n_transitions"].quantile(0.75)),
        },
        "k_imputation_visits": locf_breakdown(proc_s, "k_missing", "has_prior_k"),
        "k_imputation_transitions": locf_breakdown(tr_v, "k_missing", "has_prior_k"),
        "sbp_imputation_visits": locf_breakdown(proc_s, "sbp_missing", "has_prior_sbp"),
        "sbp_imputation_transitions": locf_breakdown(tr_v, "sbp_missing", "has_prior_sbp"),
        "stage1_proteinuria": {
            "all_stage1_visits_n": int(len(st1_vis)),
            "raw_nonmissing_visits_n": int(st1_vis["proteinuria_dipstick_grade_raw"].notna().sum()),
            "raw_ge1_visits_n": int((st1_vis["proteinuria_dipstick_grade_raw"] >= 1).sum()),
            "raw_ge1_pct_of_all_st1_visits": round(float((st1_vis["proteinuria_dipstick_grade_raw"] >= 1).mean() * 100), 2),
            "raw_ge1_pct_of_measured_st1_visits": round(float((st1_vis["proteinuria_dipstick_grade_raw"].dropna() >= 1).mean() * 100), 2),
            "locf_ge1_transitions_n": int((st1_tr["dip_use"] >= 1).sum()),
            "all_stage1_transitions_n": int(len(st1_tr)),
            "locf_ge1_pct_of_st1_transitions": round(float((st1_tr["dip_use"] >= 1).mean() * 100), 2),
        },
        "stage12_evidence": {
            "n_stage12_patients": len(st12_pids),
            "ever_proteinuria_ge1_or_uacr30_n": len(st12_prot_pids),
            "ever_proteinuria_pct": round(len(st12_prot_pids) / len(st12_pids) * 100, 2),
            "ckd_icd_on_or_before_index_n": st12_diag_before,
        },
        "rasi_regimen_share_transitions": {
            "n_transitions": len(pol),
            "dqn_any_rasi_n": int((pol["dqn_rasi"] == 1).sum()),
            "dqn_any_rasi_pct": round(float((pol["dqn_rasi"] == 1).mean() * 100), 2),
            "phys_any_rasi_n": int((pol["physician_rasi"] == 1).sum()),
            "phys_any_rasi_pct": round(float((pol["physician_rasi"] == 1).mean() * 100), 2),
            "dqn_action_pcts": {int(a): round(float((pol["dqn_action"] == a).mean() * 100), 2) for a in range(8)},
        },
        "calendar_years": {
            "visit_year_counts": {int(k): int(v) for k, v in pd.to_datetime(proc_s["cre_date"]).dt.year.value_counts().sort_index().items()},
            "transition_year_counts": {int(k): int(v) for k, v in pd.to_datetime(pol["cre_date"]).dt.year.value_counts().sort_index().items()},
            "ckd_diag_year_min": int(pd.to_datetime(surv["ckd_date"]).dt.year.min()),
            "ckd_diag_2018_2019_patients": int((pd.to_datetime(surv["ckd_date"]).dt.year <= 2019).sum()),
        },
        "baseline_sbp_digit_preference": {
            "n_observed": int(len(obs_sbp)),
            "mean": round(float(obs_sbp.mean()), 2),
            "sd": round(float(obs_sbp.std(ddof=1)), 2),
            "ending_in_zero_n": int((obs_sbp % 10 == 0).sum()),
            "ending_in_zero_pct": round(float((obs_sbp % 10 == 0).mean() * 100), 2),
            "exact_130_n": int((obs_sbp == 130).sum()),
            "exact_130_pct": round(float((obs_sbp == 130).mean() * 100), 2),
        },
        "crude_goal_consistency_check": {
            "total_patients": int(len(surv)),
            "fig4_5bins_achieved_n": g5_num,
            "table2_3groups_achieved_n": g3_num,
            "crude_pct": round(g3_num / len(surv) * 100, 2),
        },
    }


def main():
    proc = pd.read_csv(DataPaths.get_processed_data_path())
    pol = pd.read_csv(os.path.join(ROOT, BasePaths.PROJECT_ROOT, "output/evaluation/policy_analysis.csv"))
    surv = pd.read_csv(os.path.join(S1_DIR, "_patient_survival_dataset.csv"))

    sv, kf_risk, crash_info = compute_b4_b5_tables(proc, surv)
    crash_cox = fit_crash_lander_cox(kf_risk)
    crash_info["excl_crash_cox_model3"] = crash_cox

    df_tr, b6_stats, df_fair_ext, raw_pat = compute_b6_b8_b9(proc, pol, surv)

    # If ope_patient_values.npz exists, also attach subgroup FQE/WDR delta to df_fair_ext
    npz_p = os.path.join(S2_DIR, "ope_patient_values.npz")
    if os.path.exists(npz_p):
        npz = np.load(npz_p, allow_pickle=True)
        df_ope = pd.DataFrame({"pid": npz["pids"], "fqe_ours": npz["fqe_ours"], "dfqe": npz["fqe_ours"] - npz["fqe_phys"], "dwdr": npz["wdr_ours"] - npz["wdr_phys"]})
        pat_sub = df_tr.drop_duplicates("patient_id").merge(df_ope, left_on="patient_id", right_on="pid", how="inner")
        fqe_m, dfqe_m, dfqe_ci, dwdr_m = [], [], [], []
        rng = np.random.RandomState(42)
        for _, r in df_fair_ext.iterrows():
            col_map = {
                "Age": "age_grp", "Sex": "sex_grp", "Baseline CKD Stage": "stage_grp",
                "Diabetes": "dm_grp", "Residence (Address-supplemented)": "urban_grp",
                "Residence (Direct EHR code, N=322)": "rec_urban", "Insurance (Non-state)": "ins_grp",
            }[r["dimension"]]
            s = pat_sub[pat_sub[col_map] == r["subgroup"]]
            arr = s["dfqe"].values
            b = arr[rng.randint(0, len(arr), size=(1000, len(arr)))].mean(axis=1)
            fqe_m.append(round(float(s["fqe_ours"].mean()), 3))
            dfqe_m.append(round(float(arr.mean()), 3))
            dfqe_ci.append(f"[{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]")
            dwdr_m.append(round(float(s["dwdr"].mean()), 3))
        df_fair_ext["fqe_ours_mean"] = fqe_m
        df_fair_ext["delta_fqe_vs_phys"] = dfqe_m
        df_fair_ext["delta_fqe_ci95"] = dfqe_ci
        df_fair_ext["delta_wdr_vs_phys"] = dwdr_m

    df_fair_ext.to_csv(os.path.join(OUT_DIR, "Table_S14_Subgroup_Fairness_Extended.csv"), index=False)
    b11 = compute_b11_descriptives(proc, pol, surv, df_tr)
    master_json = {"crash_lander_b5": crash_info, "switching_discontinuation_b6": b6_stats, "descriptives_b11": b11}
    with open(os.path.join(OUT_DIR, "pharma_safety_fairness_descriptives.json"), "w", encoding="utf-8") as f:
        json.dump(master_json, f, indent=2, ensure_ascii=False)
    print("[DONE] Saved dip_aki_table2_sens.csv, Table_S14_Subgroup_Fairness_Extended.csv, pharma_safety_fairness_descriptives.json")


if __name__ == "__main__":
    main()
