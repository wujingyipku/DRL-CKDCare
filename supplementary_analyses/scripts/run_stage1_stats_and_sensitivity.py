#!/usr/bin/env python3
"""
Stage 1 Comprehensive Statistical, Confounding-Adjustment, Safety/Fairness Audit,
and Non-Retraining Sensitivity Analyses (S5-S10) for CSBJ-D-26-01101.

Strict zero-leakage 5-fold OOF evaluation built directly on the primary CQL-DDQN release.
"""

import json
import os
import subprocess
import sys
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.oneway import anova_oneway

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, ROOT)

from config import BasePaths, DataPaths, ModelPaths
from CKD_DRL_Model import Config, DQNAgent, CKDPatientEnv
from data_preprocessing import FoldFeatureProcessor

PROJECT_ROOT = os.environ.get('CKD_PROJECT_ROOT', ROOT)
BasePaths.PROJECT_ROOT = PROJECT_ROOT

OUT_DIR = os.path.join(ROOT, 'supplementary_analyses', 'stage1_stats')
os.makedirs(OUT_DIR, exist_ok=True)


def plan_b_goal(stage_num, final_egfr):
    """Plan B stage-specific eGFR goal-achieving thresholds."""
    if pd.isna(stage_num) or pd.isna(final_egfr):
        return np.nan
    s = int(stage_num)
    if s == 1:
        return 1.0 if final_egfr > 90.0 else 0.0
    elif s == 2:
        return 1.0 if final_egfr > 60.0 else 0.0
    elif s == 3:
        return 1.0 if final_egfr > 45.0 else 0.0
    else:
        return 1.0 if final_egfr > 30.0 else 0.0


def ckd_epi_2021(cre_mgdl, age, sex_male0):
    """2021 Race-free CKD-EPI equation (sex==0 Male, sex==1 Female)."""
    scr = np.asarray(cre_mgdl, dtype=float)
    age = np.asarray(age, dtype=float)
    is_female = (np.asarray(sex_male0, dtype=float) == 1)
    kappa = np.where(is_female, 0.7, 0.9)
    alpha = np.where(is_female, -0.241, -0.302)
    mult = np.where(is_female, 1.012, 1.0)
    ratio = scr / kappa
    return 142.0 * (np.minimum(ratio, 1.0) ** alpha) * (np.maximum(ratio, 1.0) ** (-1.200)) * (0.9938 ** age) * mult


def egfr_to_stage(val):
    if pd.isna(val):
        return np.nan
    if val >= 90.0:
        return 1
    elif val >= 60.0:
        return 2
    elif val >= 30.0:
        return 3
    elif val >= 15.0:
        return 4
    else:
        return 5


def compute_gdmt_metrics(df_tr):
    """Compute KDIGO 2024 GDMT concordance metrics (zero-circularity) on a transition dataframe."""
    egfr = pd.to_numeric(df_tr['egfr_use'], errors='coerce')
    dip = pd.to_numeric(df_tr['dip_use'], errors='coerce')
    dm = pd.to_numeric(df_tr['dm'], errors='coerce').fillna(0)
    prior_hf = pd.to_numeric(df_tr['prior_hf'], errors='coerce').fillna(0)
    k_elig = pd.to_numeric(df_tr['k_elig'], errors='coerce')
    hist_rasi = pd.to_numeric(df_tr['history_rasi'], errors='coerce').fillna(0)

    elig_rasi = (egfr >= 15) & (dip >= 1)
    elig_sglt2_1 = (dm == 1) & (egfr >= 20)
    elig_sglt2_2 = (egfr >= 20) & ((dip >= 2) | (prior_hf == 1))
    elig_sglt2_3 = (egfr >= 20) & (egfr <= 45) & (dip <= 1)
    elig_sglt2 = elig_sglt2_1 | elig_sglt2_2 | elig_sglt2_3
    elig_mra = (dm == 1) & (egfr > 25) & (k_elig >= 3.5) & (k_elig <= 5.0) & (dip >= 1) & (hist_rasi == 1)
    elig_any = elig_rasi | elig_sglt2 | elig_mra

    def rate(mask, col):
        n = int(mask.sum())
        if n == 0:
            return 0, np.nan
        return n, float(df_tr.loc[mask, col].mean() * 100.0)

    n_r, dqn_r = rate(elig_rasi, 'dqn_rasi')
    _, phy_r = rate(elig_rasi, 'physician_rasi')
    n_s, dqn_s = rate(elig_sglt2, 'dqn_sglt2i')
    _, phy_s = rate(elig_sglt2, 'physician_sglt2i')
    n_m, dqn_m = rate(elig_mra, 'dqn_mra')
    _, phy_m = rate(elig_mra, 'physician_mra')

    # Any-indicated and full adherence
    dqn_hit_any = (elig_rasi & (df_tr['dqn_rasi'] == 1)) | (elig_sglt2 & (df_tr['dqn_sglt2i'] == 1)) | (elig_mra & (df_tr['dqn_mra'] == 1))
    phy_hit_any = (elig_rasi & (df_tr['physician_rasi'] == 1)) | (elig_sglt2 & (df_tr['physician_sglt2i'] == 1)) | (elig_mra & (df_tr['physician_mra'] == 1))

    dqn_full = (~elig_rasi | (df_tr['dqn_rasi'] == 1)) & (~elig_sglt2 | (df_tr['dqn_sglt2i'] == 1)) & (~elig_mra | (df_tr['dqn_mra'] == 1))
    phy_full = (~elig_rasi | (df_tr['physician_rasi'] == 1)) & (~elig_sglt2 | (df_tr['physician_sglt2i'] == 1)) & (~elig_mra | (df_tr['physician_mra'] == 1))

    n_any = int(elig_any.sum())
    dqn_any = float(dqn_hit_any[elig_any].mean() * 100.0) if n_any > 0 else np.nan
    phy_any = float(phy_hit_any[elig_any].mean() * 100.0) if n_any > 0 else np.nan
    dqn_all = float(dqn_full[elig_any].mean() * 100.0) if n_any > 0 else np.nan
    phy_all = float(phy_full[elig_any].mean() * 100.0) if n_any > 0 else np.nan

    return {
        'n_transitions': int(len(df_tr)),
        'n_rasi': n_r, 'dqn_rasi_pct': dqn_r, 'phys_rasi_pct': phy_r,
        'n_sglt2i': n_s, 'dqn_sglt2i_pct': dqn_s, 'phys_sglt2i_pct': phy_s,
        'n_mra': n_m, 'dqn_mra_pct': dqn_m, 'phys_mra_pct': phy_m,
        'n_any': n_any, 'dqn_any_pct': dqn_any, 'phys_any_pct': phy_any,
        'dqn_full_pct': dqn_all, 'phys_full_pct': phy_all,
    }


def compute_safety_metrics(df_tr, action_prefix='dqn'):
    """Compute contraindication violation rates on unclipped measured values."""
    mra = df_tr[f'{action_prefix}_mra'].astype(int)
    sglt2 = df_tr[f'{action_prefix}_sglt2i'].astype(int)
    rasi = df_tr[f'{action_prefix}_rasi'].astype(int)
    k_raw = pd.to_numeric(df_tr['k_raw'], errors='coerce')
    sbp_obs = np.where(df_tr['sbp_missing'] == 0, pd.to_numeric(df_tr['sbp'], errors='coerce'), np.nan)
    egfr = pd.to_numeric(df_tr['egfr'], errors='coerce')

    def viol(mask, drug_flag):
        n = int(mask.sum())
        if n == 0:
            return 0, 0, np.nan
        v = int((drug_flag[mask] == 1).sum())
        return n, v, float(v / n * 100.0)

    out = {}
    out['k_gt_5.5_rasi_or_mra'] = viol(k_raw > 5.5, ((rasi == 1) | (mra == 1)).astype(int))
    out['k_gt_5.0_mra'] = viol(k_raw > 5.0, mra)
    out['k_gt_5.5_rasi'] = viol(k_raw > 5.5, rasi)
    out['k_gt_5.5_mra'] = viol(k_raw > 5.5, mra)
    out['sbp_lt_90_rasi'] = viol(pd.Series(sbp_obs, index=df_tr.index) < 90.0, rasi)
    out['egfr_lt_20_sglt2i'] = viol(egfr < 20.0, sglt2)
    out['egfr_le_25_mra'] = viol(egfr <= 25.0, mra)
    out['egfr_lt_15_rasi'] = viol(egfr < 15.0, rasi)
    return out


def smd_continuous(x1, x2):
    m1, m2 = np.nanmean(x1), np.nanmean(x2)
    v1, v2 = np.nanvar(x1, ddof=1), np.nanvar(x2, ddof=1)
    denom = np.sqrt((v1 + v2) / 2.0)
    return float((m1 - m2) / denom) if denom > 0 else 0.0


def smd_binary(p1, p2):
    denom = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2.0)
    return float((p1 - p2) / denom) if denom > 0 else 0.0


def main():
    print("=" * 72)
    print("STAGE 1: Statistical Adjustment, Cox/Fine-Gray, Safety, Fairness & S5-S10")
    print("=" * 72)

    eval_dir = BasePaths.get_evaluation_dir()
    pol = pd.read_csv(os.path.join(eval_dir, 'policy_analysis.csv'))
    proc = pd.read_csv(DataPaths.get_processed_data_path())
    raw = pd.read_csv(DataPaths.get_raw_data_path(), usecols=['pid', 'cre_date', 'k', 'sbp', 'ualb', 'cre'])

    # Align transitions with rich visit metadata from proc
    proc = proc.sort_values(['pid', 'cre_date']).reset_index(drop=True)
    proc['visit_idx'] = proc.groupby('pid').cumcount()

    # Merge visit-level covariates onto pol
    visit_meta_cols = [
        'pid', 'visit_idx', 'ckd_date', 'age', 'sex', 'urban', 'insurance', 'bmi',
        'ht', 'dm', 'prior_cvd', 'prior_hf', 'prior_stroke', 'prior_kf',
        'history_rasi', 'history_sglt2i', 'history_mra',
        'k', 'k_raw', 'k_missing', 'sbp', 'sbp_missing', 'dbp', 'hb', 'hba1c', 'alb',
        'ualb', 'ualb_missing', 'proteinuria_dipstick_grade', 'proteinuria_dipstick_grade_raw',
        'cre_mgdl', 'days_since_last', 'days_since_first',
        'death_date', 'kf_date', 'cvd_date', 'hf_date', 'stroke_date',
    ]
    df_tr = pol.merge(proc[visit_meta_cols], left_on=['patient_id', 'visit_idx'], right_on=['pid', 'visit_idx'], how='left')
    df_tr['phys_act'] = df_tr['physician_mra'].astype(int) + 2 * df_tr['physician_sglt2i'].astype(int) + 4 * df_tr['physician_rasi'].astype(int)
    df_tr['concordant'] = (df_tr['phys_act'] == df_tr['dqn_action'].astype(int)).astype(int)
    df_tr['both_zero'] = ((df_tr['phys_act'] == 0) & (df_tr['dqn_action'].astype(int) == 0)).astype(int)
    df_tr['cre_dt'] = pd.to_datetime(df_tr['cre_date'])
    df_tr['egfr_use'] = df_tr['egfr']
    df_tr['dip_use'] = df_tr['proteinuria_dipstick_grade_raw'].where(df_tr['proteinuria_dipstick_grade_raw'].notna(), df_tr['proteinuria_dipstick_grade'])
    df_tr['k_elig'] = df_tr['k_raw'].where(df_tr['k_raw'].notna(), df_tr['k'])

    print(f"Loaded {len(df_tr)} OOF transitions across {df_tr['patient_id'].nunique()} unique patients.")

    # Build patient-level master dataset
    first_vis = proc.groupby('pid').first().reset_index()
    last_vis = proc.groupby('pid').last().reset_index()

    pat_agg = df_tr.groupby('patient_id').agg(
        conc_pct=('concordant', lambda s: s.mean() * 100.0),
        n_transitions=('concordant', 'size'),
        both_zero_pct=('both_zero', lambda s: s.mean() * 100.0),
        phys_any_drug=('physician_drug_count', lambda s: int((s > 0).any())),
        dqn_any_drug=('dqn_drug_count', lambda s: int((s > 0).any())),
        fold=('fold', 'first'),
    ).reset_index()

    # Active-Rx concordance (excl. 0==0)
    tr_act = df_tr[df_tr['both_zero'] == 0]
    pat_act = tr_act.groupby('patient_id').agg(
        active_conc_pct=('concordant', lambda s: s.mean() * 100.0),
        n_active_transitions=('concordant', 'size'),
    ).reset_index()
    pat = pat_agg.merge(pat_act, on='patient_id', how='left')

    # Merge baseline & final visit info
    base_cols = ['pid', 'cre_date', 'ckd_date', 'age', 'sex', 'urban', 'insurance', 'bmi', 'egfr', 'ckd_stage',
                 'ht', 'dm', 'prior_cvd', 'prior_hf', 'prior_stroke', 'prior_kf',
                 'sbp', 'k_raw', 'proteinuria_dipstick_grade', 'ualb',
                 'death', 'death_date', 'kf', 'kf_date', 'cvd', 'cvd_date', 'hf', 'hf_date', 'stroke', 'stroke_date']
    pat = pat.merge(first_vis[base_cols].rename(columns={
        'cre_date': 'base_cre_date', 'egfr': 'baseline_egfr', 'ckd_stage': 'baseline_stage_num',
        'proteinuria_dipstick_grade': 'baseline_dipstick', 'sbp': 'baseline_sbp', 'k_raw': 'baseline_k',
    }), left_on='patient_id', right_on='pid', how='left')

    pat = pat.merge(last_vis[['pid', 'cre_date', 'egfr']].rename(columns={
        'cre_date': 'last_cre_date', 'egfr': 'final_egfr'
    }), on='pid', how='left')

    pat['base_dt'] = pd.to_datetime(pat['base_cre_date'])
    pat['last_dt'] = pd.to_datetime(pat['last_cre_date'])
    pat['fu_days'] = (pat['last_dt'] - pat['base_dt']).dt.days
    pat['fu_years'] = np.maximum(pat['fu_days'] / 365.25, 1.0 / 365.25)
    pat['n_visits'] = pat['n_transitions'] + 1
    pat['visit_freq_per_yr'] = pat['n_visits'] / np.maximum(pat['fu_years'], 0.25)
    pat['base_prior_cvd'] = (pd.to_datetime(pat['cvd_date'], errors='coerce') <= pat['base_dt']).astype(int)
    pat['base_prior_hf'] = (pd.to_datetime(pat['hf_date'], errors='coerce') <= pat['base_dt']).astype(int)
    pat['base_prior_stroke'] = (pd.to_datetime(pat['stroke_date'], errors='coerce') <= pat['base_dt']).astype(int)
    pat['prior_any_cvd'] = ((pat['base_prior_cvd'] == 1) | (pat['base_prior_hf'] == 1) | (pat['base_prior_stroke'] == 1)).astype(int)
    pat['baseline_dipstick'] = pat['baseline_dipstick'].fillna(0.0)

    def to_grp(x):
        if pd.isna(x):
            return np.nan
        if x <= 33.0:
            return 'Low'
        elif x <= 66.0:
            return 'Medium'
        return 'High'

    pat['conc_group'] = pat['conc_pct'].apply(to_grp)
    pat['active_conc_group'] = pat['active_conc_pct'].apply(to_grp)
    pat['conc_per10'] = pat['conc_pct'] / 10.0
    pat['active_conc_per10'] = pat['active_conc_pct'] / 10.0
    pat['plan_b_achieved'] = [plan_b_goal(s, e) for s, e in zip(pat['baseline_stage_num'], pat['final_egfr'])]

    # =========================================================================
    # 1A. Table 1 Welch's ANOVA + 95% CI, SMD Balance Table, Multivariable Reg
    # =========================================================================
    print("\n[1A] Computing Welch's ANOVA + 95% CI, SMD balance, and multivariable regressions...")
    welch_rows = []
    for cohort_name, g_col in [('All patients', 'conc_group'), ('Active-Rx (excl. 0==0)', 'active_conc_group')]:
        sub_c = pat.dropna(subset=[g_col, 'final_egfr', 'plan_b_achieved']).copy()
        for st_label, st_mask in [
            ('Stage 1', sub_c['baseline_stage_num'] == 1),
            ('Stage 2', sub_c['baseline_stage_num'] == 2),
            ('Stage 3', sub_c['baseline_stage_num'] == 3),
            ('Stage 4', sub_c['baseline_stage_num'] >= 4),
            ('Overall (Crude)', pd.Series(True, index=sub_c.index)),
        ]:
            s = sub_c[st_mask]
            g_low = s[s[g_col] == 'Low']
            g_med = s[s[g_col] == 'Medium']
            g_high = s[s[g_col] == 'High']
            arrays = [g['final_egfr'].values for g in (g_low, g_med, g_high) if len(g) >= 2]
            if len(arrays) >= 2:
                try:
                    w_res = anova_oneway(arrays, use_var='unequal')
                    welch_p = float(w_res.pvalue)
                    welch_f = float(w_res.statistic)
                except Exception:
                    welch_p, welch_f = np.nan, np.nan
            else:
                welch_p, welch_f = np.nan, np.nan

            # 3-group chi2 for goal rate + High vs Low diff & Welch/Wald p-values
            ct3 = pd.crosstab(s[g_col], s['plan_b_achieved'])
            p_goal_3g = float(stats.chi2_contingency(ct3)[1]) if (ct3.shape[0] >= 2 and ct3.shape[1] >= 2) else np.nan
            if len(g_low) > 1 and len(g_high) > 1:
                m_diff = float(g_high['final_egfr'].mean() - g_low['final_egfr'].mean())
                se_diff = float(np.sqrt(g_high['final_egfr'].var(ddof=1) / len(g_high) + g_low['final_egfr'].var(ddof=1) / len(g_low)))
                m_lo, m_hi = m_diff - 1.96 * se_diff, m_diff + 1.96 * se_diff
                p_egfr_diff = float(stats.ttest_ind(g_high['final_egfr'].values, g_low['final_egfr'].values, equal_var=False).pvalue)
                p_h = float(g_high['plan_b_achieved'].mean())
                p_l = float(g_low['plan_b_achieved'].mean())
                r_diff = (p_h - p_l) * 100.0
                r_se = float(np.sqrt(p_h * (1 - p_h) / len(g_high) + p_l * (1 - p_l) / len(g_low))) * 100.0
                r_lo, r_hi = r_diff - 1.96 * r_se, r_diff + 1.96 * r_se
                p_goal_diff = float(2.0 * stats.norm.sf(abs(r_diff) / r_se)) if r_se > 0 else np.nan
            else:
                m_diff = m_lo = m_hi = r_diff = r_lo = r_hi = p_egfr_diff = p_goal_diff = np.nan

            welch_rows.append({
                'cohort': cohort_name, 'ckd_stage': st_label,
                'n_low': len(g_low), 'n_med': len(g_med), 'n_high': len(g_high),
                'goal_rate_low': round(g_low['plan_b_achieved'].mean() * 100, 2) if len(g_low) else np.nan,
                'goal_rate_med': round(g_med['plan_b_achieved'].mean() * 100, 2) if len(g_med) else np.nan,
                'goal_rate_high': round(g_high['plan_b_achieved'].mean() * 100, 2) if len(g_high) else np.nan,
                'goal_3group_p': round(p_goal_3g, 5) if not pd.isna(p_goal_3g) else np.nan,
                'goal_diff_high_vs_low': round(r_diff, 2),
                'goal_diff_ci95': f"[{r_lo:.2f}, {r_hi:.2f}]" if not pd.isna(r_lo) else "",
                'goal_diff_p': round(p_goal_diff, 6) if not pd.isna(p_goal_diff) else np.nan,
                'egfr_mean_low': round(g_low['final_egfr'].mean(), 2) if len(g_low) else np.nan,
                'egfr_mean_med': round(g_med['final_egfr'].mean(), 2) if len(g_med) else np.nan,
                'egfr_mean_high': round(g_high['final_egfr'].mean(), 2) if len(g_high) else np.nan,
                'egfr_diff_high_vs_low': round(m_diff, 2),
                'egfr_diff_ci95': f"[{m_lo:.2f}, {m_hi:.2f}]" if not pd.isna(m_lo) else "",
                'egfr_diff_p': round(p_egfr_diff, 6) if not pd.isna(p_egfr_diff) else np.nan,
                'welch_anova_F': round(welch_f, 3) if not pd.isna(welch_f) else np.nan,
                'welch_anova_p': round(welch_p, 5) if not pd.isna(welch_p) else np.nan,
            })

        # Add Stage-standardized Overall row with 95% CI
        sw = sub_c['baseline_stage_num'].value_counts(normalize=True).to_dict()
        std_r, std_rv, std_m, std_mv = {}, {}, {}, {}
        for grp in ['Low', 'Medium', 'High']:
            sg = sub_c[sub_c[g_col] == grp]
            r_num = r_var = r_w = m_num = m_var = m_w = 0.0
            for st_k, w in sw.items():
                ss = sg[sg['baseline_stage_num'] == st_k]
                if len(ss) == 0:
                    continue
                p_hat = float(ss['plan_b_achieved'].mean())
                r_num += w * p_hat
                r_var += (w ** 2) * (p_hat * (1 - p_hat) / len(ss))
                r_w += w
                mu = float(ss['final_egfr'].mean())
                sd = float(ss['final_egfr'].std(ddof=1)) if len(ss) > 1 else 0.0
                m_num += w * mu
                m_var += (w ** 2) * ((sd ** 2) / len(ss))
                m_w += w
            std_r[grp] = r_num / r_w * 100.0
            std_rv[grp] = r_var / (r_w ** 2) * 10000.0
            std_m[grp] = m_num / m_w
            std_mv[grp] = m_var / (m_w ** 2)

        rd = std_r['High'] - std_r['Low']
        rse = np.sqrt(std_rv['High'] + std_rv['Low'])
        p_rd = float(2.0 * stats.norm.sf(abs(rd) / rse)) if rse > 0 else np.nan
        md = std_m['High'] - std_m['Low']
        mse = np.sqrt(std_mv['High'] + std_mv['Low'])
        p_md = float(2.0 * stats.norm.sf(abs(md) / mse)) if mse > 0 else np.nan
        # 2-df Wald p for goal rate and mean across 3 groups
        wr_arr = np.array([1.0 / std_rv[g] for g in ['Low', 'Medium', 'High']])
        yr_arr = np.array([std_r[g] for g in ['Low', 'Medium', 'High']])
        yr_bar = np.sum(wr_arr * yr_arr) / np.sum(wr_arr)
        p_wald_r = float(stats.chi2.sf(np.sum(wr_arr * (yr_arr - yr_bar) ** 2), df=2))
        w_arr = np.array([1.0 / std_mv[g] for g in ['Low', 'Medium', 'High']])
        y_arr = np.array([std_m[g] for g in ['Low', 'Medium', 'High']])
        y_bar = np.sum(w_arr * y_arr) / np.sum(w_arr)
        p_wald_m = float(stats.chi2.sf(np.sum(w_arr * (y_arr - y_bar) ** 2), df=2))
        welch_rows.append({
            'cohort': cohort_name, 'ckd_stage': 'Overall (Stage-std)',
            'n_low': int((sub_c[g_col] == 'Low').sum()),
            'n_med': int((sub_c[g_col] == 'Medium').sum()),
            'n_high': int((sub_c[g_col] == 'High').sum()),
            'goal_rate_low': round(std_r['Low'], 2),
            'goal_rate_med': round(std_r['Medium'], 2),
            'goal_rate_high': round(std_r['High'], 2),
            'goal_3group_p': round(p_wald_r, 5),
            'goal_diff_high_vs_low': round(rd, 2),
            'goal_diff_ci95': f"[{rd - 1.96*rse:.2f}, {rd + 1.96*rse:.2f}]",
            'goal_diff_p': round(p_rd, 6),
            'egfr_mean_low': round(std_m['Low'], 2),
            'egfr_mean_med': round(std_m['Medium'], 2),
            'egfr_mean_high': round(std_m['High'], 2),
            'egfr_diff_high_vs_low': round(md, 2),
            'egfr_diff_ci95': f"[{md - 1.96*mse:.2f}, {md + 1.96*mse:.2f}]",
            'egfr_diff_p': round(p_md, 6),
            'welch_anova_F': np.nan,
            'welch_anova_p': round(p_wald_m, 5),
        })
    df_welch = pd.DataFrame(welch_rows)
    df_welch.to_csv(os.path.join(OUT_DIR, 'Table_S_Table2_Welch_CI.csv'), index=False)

    # SMD Baseline balance across concordance groups
    smd_rows = []
    cont_vars = [
        ('Age (years)', 'age'), ('Baseline eGFR (mL/min/1.73m2)', 'baseline_egfr'),
        ('Baseline dipstick grade (0-4)', 'baseline_dipstick'),
        ('Baseline SBP (mmHg)', 'baseline_sbp'), ('Baseline K (mmol/L)', 'baseline_k'),
        ('Follow-up duration (years)', 'fu_years'), ('Visits per patient', 'n_visits'),
    ]
    bin_vars = [
        ('Male sex (sex==0)', lambda d: (d['sex'] == 0).astype(float)),
        ('Urban residence', lambda d: (d['urban'] == 1).astype(float)),
        ('CKD Stage 1', lambda d: (d['baseline_stage_num'] == 1).astype(float)),
        ('CKD Stage 2', lambda d: (d['baseline_stage_num'] == 2).astype(float)),
        ('CKD Stage 3', lambda d: (d['baseline_stage_num'] == 3).astype(float)),
        ('CKD Stage 4', lambda d: (d['baseline_stage_num'] >= 4).astype(float)),
        ('Hypertension', lambda d: (d['ht'] == 1).astype(float)),
        ('Diabetes mellitus', lambda d: (d['dm'] == 1).astype(float)),
        ('Prior CVD (baseline history)', lambda d: (d['base_prior_cvd'] == 1).astype(float)),
        ('Prior HF (baseline history)', lambda d: (d['base_prior_hf'] == 1).astype(float)),
        ('Prior Stroke (baseline history)', lambda d: (d['base_prior_stroke'] == 1).astype(float)),
    ]
    for cohort_name, g_col in [('All patients', 'conc_group'), ('Active-Rx (excl. 0==0)', 'active_conc_group')]:
        sub_c = pat.dropna(subset=[g_col])
        gl, gm, gh = sub_c[sub_c[g_col] == 'Low'], sub_c[sub_c[g_col] == 'Medium'], sub_c[sub_c[g_col] == 'High']
        for label, col in cont_vars:
            s_hl = abs(smd_continuous(gh[col], gl[col]))
            s_ml = abs(smd_continuous(gm[col], gl[col]))
            s_hm = abs(smd_continuous(gh[col], gm[col]))
            smd_rows.append({
                'cohort': cohort_name, 'variable': label,
                'low': f"{gl[col].mean():.2f} ± {gl[col].std():.2f}",
                'medium': f"{gm[col].mean():.2f} ± {gm[col].std():.2f}",
                'high': f"{gh[col].mean():.2f} ± {gh[col].std():.2f}",
                'smd_high_vs_low': round(s_hl, 3),
                'max_pairwise_smd': round(max(s_hl, s_ml, s_hm), 3),
            })
        for label, fn in bin_vars:
            pl, pm, ph = float(fn(gl).mean()), float(fn(gm).mean()), float(fn(gh).mean())
            s_hl = abs(smd_binary(ph, pl))
            s_ml = abs(smd_binary(pm, pl))
            s_hm = abs(smd_binary(ph, pm))
            smd_rows.append({
                'cohort': cohort_name, 'variable': label,
                'low': f"{pl*100:.1f}%", 'medium': f"{pm*100:.1f}%", 'high': f"{ph*100:.1f}%",
                'smd_high_vs_low': round(s_hl, 3),
                'max_pairwise_smd': round(max(s_hl, s_ml, s_hm), 3),
            })
    pd.DataFrame(smd_rows).to_csv(os.path.join(OUT_DIR, 'Table_S_Concordance_Baseline_SMD.csv'), index=False)

    # Multivariable Logistic (Plan B goal) & Linear (Final eGFR) Regressions
    reg_rows = []
    covs = ['age', 'sex', 'baseline_egfr', 'baseline_dipstick', 'ht', 'dm', 'prior_any_cvd', 'visit_freq_per_yr']
    for cohort_name, c_cont, c_grp in [
        ('All patients', 'conc_per10', 'conc_group'),
        ('Active-Rx (excl. 0==0)', 'active_conc_per10', 'active_conc_group'),
    ]:
        sub_r = pat.dropna(subset=[c_cont, c_grp, 'plan_b_achieved', 'final_egfr'] + covs).copy()
        sub_r['grp_med'] = (sub_r[c_grp] == 'Medium').astype(float)
        sub_r['grp_high'] = (sub_r[c_grp] == 'High').astype(float)

        for exp_label, exp_cols in [('Continuous (per +10%)', [c_cont]), ('Categorical (vs Low)', ['grp_med', 'grp_high'])]:
            X = sm.add_constant(sub_r[exp_cols + covs].astype(float))
            # Logistic for Plan B goal
            logit_fit = sm.Logit(sub_r['plan_b_achieved'].astype(float), X).fit(disp=False)
            for ec in exp_cols:
                b, se, pv = logit_fit.params[ec], logit_fit.bse[ec], logit_fit.pvalues[ec]
                reg_rows.append({
                    'cohort': cohort_name, 'outcome': 'Plan B eGFR Goal (Logistic OR)',
                    'exposure': exp_label, 'term': ec, 'n': len(sub_r),
                    'estimate': round(float(np.exp(b)), 4),
                    'ci95_low': round(float(np.exp(b - 1.96 * se)), 4),
                    'ci95_high': round(float(np.exp(b + 1.96 * se)), 4),
                    'p_value': round(float(pv), 5),
                })
            # OLS with HC3 robust SE for Final eGFR
            ols_fit = sm.OLS(sub_r['final_egfr'].astype(float), X).fit(cov_type='HC3')
            for ec in exp_cols:
                b, se, pv = ols_fit.params[ec], ols_fit.bse[ec], ols_fit.pvalues[ec]
                reg_rows.append({
                    'cohort': cohort_name, 'outcome': 'Final eGFR (Linear Beta, HC3)',
                    'exposure': exp_label, 'term': ec, 'n': len(sub_r),
                    'estimate': round(float(b), 4),
                    'ci95_low': round(float(b - 1.96 * se)),  # fix below
                    'ci95_high': round(float(b + 1.96 * se), 4),
                    'p_value': round(float(pv), 5),
                })
                reg_rows[-1]['ci95_low'] = round(float(b - 1.96 * se), 4)
    pd.DataFrame(reg_rows).to_csv(os.path.join(OUT_DIR, 'Table_S_ShortTerm_Multivariable_Reg.csv'), index=False)

    # =========================================================================
    # 1B & S9 & S10: Build Survival Dataset & Run R Cox + Fine-Gray
    # =========================================================================
    print("\n[1B + S9 + S10] Preparing survival & competing-risk dataset for R Cox/Fine-Gray...")

    # Identify first eGFR < 15 date and sustained KF (S9) per patient
    proc_dt = proc[['pid', 'cre_date', 'egfr', 'kf', 'kf_date']].copy()
    proc_dt['dt'] = pd.to_datetime(proc_dt['cre_date'])
    proc_dt['is_lt15'] = (proc_dt['egfr'] < 15.0).astype(int)

    first_lt15_map = proc_dt[proc_dt['is_lt15'] == 1].groupby('pid')['dt'].min().to_dict()

    # Sustained KF (S9): either explicit kf_date > base_dt (ICD-coded ESKD/dialysis/transplant)
    # OR >=2 consecutive visits with eGFR<15 OR final visit eGFR<15 without recovery
    sustained_kf_info = {}
    for pid, grp in proc_dt.groupby('pid'):
        grp = grp.sort_values('dt')
        bdt = grp['dt'].iloc[0]
        kf_dt = pd.to_datetime(grp['kf_date'].iloc[0], errors='coerce')
        if pd.notna(kf_dt) and kf_dt <= bdt:
            sustained_kf_info[pid] = ('prevalent', kf_dt)
            continue
        if pd.notna(kf_dt) and kf_dt > bdt:
            sustained_kf_info[pid] = ('event', kf_dt)
            continue
        lt_vals = grp['is_lt15'].values
        dts = grp['dt'].values
        ev_dt = None
        # Check >=2 consecutive eGFR < 15
        for idx in range(len(lt_vals) - 1):
            if lt_vals[idx] == 1 and lt_vals[idx + 1] == 1:
                ev_dt = pd.Timestamp(dts[idx + 1])
                break
        # Or final visit eGFR < 15 without subsequent recovery
        if ev_dt is None and lt_vals[-1] == 1 and int(grp['kf'].iloc[0]) == 1:
            ev_dt = pd.Timestamp(dts[-1])
        if ev_dt is not None and ev_dt > bdt:
            sustained_kf_info[pid] = ('event', ev_dt)
        else:
            sustained_kf_info[pid] = ('none', pd.NaT)

    # Compute survival times (years) & status (0=censor, 1=event, 2=competing death)
    death_dt_s = pd.to_datetime(pat['death_date'], errors='coerce')
    # For death==1 with missing death_date (8 pts), use last_dt
    eff_death_dt = death_dt_s.where(death_dt_s.notna(), pat['last_dt'])
    pat['status_death'] = (pat['death'] == 1).astype(int)
    pat['time_death'] = np.where(
        pat['status_death'] == 1,
        np.maximum((eff_death_dt - pat['base_dt']).dt.days / 365.25, 1.0 / 365.25),
        pat['fu_years']
    )

    def build_competing_outcome(pat_df, ev_col, dt_col, use_lt15=False, sustained_map=None):
        times, statuses = [], []
        excluded_prev = 0
        for _, r in pat_df.iterrows():
            pid = r['pid']
            bdt = r['base_dt']
            ldt = r['last_dt']
            is_dead = (int(r['death']) == 1)
            ddt = pd.to_datetime(r['death_date'], errors='coerce')
            if is_dead and pd.isna(ddt):
                ddt = ldt

            if sustained_map is not None:
                st_type, edt = sustained_map.get(pid, ('none', pd.NaT))
                if st_type == 'prevalent':
                    excluded_prev += 1
                    times.append(np.nan); statuses.append(np.nan); continue
                has_ev = (st_type == 'event')
            else:
                edt = pd.to_datetime(r[dt_col], errors='coerce')
                # Exclude baseline prevalent history (event_date <= base_dt)
                if pd.notna(edt) and edt <= bdt:
                    excluded_prev += 1
                    times.append(np.nan); statuses.append(np.nan); continue
                has_ev = (int(r[ev_col]) == 1)
                if has_ev and pd.isna(edt):
                    if use_lt15 and pid in first_lt15_map and first_lt15_map[pid] > bdt:
                        edt = first_lt15_map[pid]
                    else:
                        edt = ldt

            if has_ev and pd.notna(edt) and edt > bdt:
                t_yr = max((edt - bdt).days / 365.25, 1.0 / 365.25)
                times.append(t_yr); statuses.append(1)
            elif is_dead and pd.notna(ddt) and ddt > bdt:
                t_yr = max((ddt - bdt).days / 365.25, 1.0 / 365.25)
                times.append(t_yr); statuses.append(2)
            else:
                times.append(max((ldt - bdt).days / 365.25, 1.0 / 365.25))
                statuses.append(0)
        return times, statuses, excluded_prev

    for oc_name, ev_c, dt_c, lt15_flag in [
        ('kf', 'kf', 'kf_date', True),
        ('cvd', 'cvd', 'cvd_date', False),
        ('hf', 'hf', 'hf_date', False),
        ('stroke', 'stroke', 'stroke_date', False),
    ]:
        ts, ss, excl = build_competing_outcome(pat, ev_c, dt_c, use_lt15=lt15_flag)
        pat[f'time_{oc_name}'] = ts
        pat[f'status_{oc_name}'] = ss
        print(f"  Survival cohort [{oc_name}]: excluded baseline-history={excl}, at-risk={pd.Series(ss).notna().sum()}, events={int((pd.Series(ss)==1).sum())}, comp_death={int((pd.Series(ss)==2).sum())}")

    ts_skf, ss_skf, excl_skf = build_competing_outcome(pat, 'kf', 'kf_date', sustained_map=sustained_kf_info)
    pat['time_sustained_kf'] = ts_skf
    pat['status_sustained_kf'] = ss_skf
    print(f"  Survival cohort [sustained_kf S9]: excluded={excl_skf}, at-risk={pd.Series(ss_skf).notna().sum()}, events={int((pd.Series(ss_skf)==1).sum())}")

    # S10 Landmark datasets: (1) First 2 transitions (visit_idx < 2), (2) 6 months (182.6d), (3) 12 months (365.25d)
    for lm_key, mode, cutoff_val in [
        ('lm_v2_', 'visits', 2),
        ('lm_6m_', 'days', 182.625),
        ('lm_12m_', 'days', 365.25),
    ]:
        if mode == 'visits':
            tr_lm = df_tr[df_tr['visit_idx'] < cutoff_val]
            # Landmark time is the date of the (cutoff_val)-th visit (visit_idx==min(last, 2))
            lm_dt_map = proc[proc['visit_idx'] == cutoff_val].set_index('pid')['cre_date'].to_dict()
        else:
            tr_lm = df_tr[df_tr['days_since_first'] <= cutoff_val]
            lm_dt_map = None

        lm_conc = tr_lm.groupby('patient_id')['concordant'].mean().mul(100.0).to_dict()
        pat[f'{lm_key}conc_per10'] = pat['pid'].map(lm_conc) / 10.0
        pat[f'{lm_key}conc_group'] = pat['pid'].map(lm_conc).apply(to_grp)

        for oc_short in ['death', 'kf', 'cvd', 'hf', 'stroke']:
            t_orig = pat[f'time_{oc_short}'].values
            s_orig = pat[f'status_{oc_short}'].values
            t_new, s_new = [], []
            for idx_r, r in pat.iterrows():
                to, so = t_orig[idx_r], s_orig[idx_r]
                if pd.isna(to) or pd.isna(so) or pd.isna(r[f'{lm_key}conc_per10']):
                    t_new.append(np.nan); s_new.append(np.nan); continue
                if mode == 'visits':
                    lmdt = pd.to_datetime(lm_dt_map.get(r['pid'], pd.NaT))
                    if pd.isna(lmdt):
                        t_new.append(np.nan); s_new.append(np.nan); continue
                    lm_yr = (lmdt - r['base_dt']).days / 365.25
                else:
                    lm_yr = cutoff_val / 365.25
                if to <= lm_yr:
                    # Event or censoring occurred before landmark -> exclude
                    t_new.append(np.nan); s_new.append(np.nan)
                else:
                    t_new.append(to - lm_yr); s_new.append(so)
            pat[f'{lm_key}time_{oc_short}'] = t_new
            pat[f'{lm_key}status_{oc_short}'] = s_new

    surv_csv = os.path.join(OUT_DIR, '_patient_survival_dataset.csv')
    fg_out_csv = os.path.join(OUT_DIR, 'Table_S_Cox_and_FineGray_LongTerm.csv')
    pat.to_csv(surv_csv, index=False)

    r_cmd = ['Rscript', os.path.join(SCRIPT_DIR, 'run_finegray.R'), surv_csv, fg_out_csv]
    proc_r = subprocess.run(r_cmd, capture_output=True, text=True)
    print("Rscript stdout:", proc_r.stdout.strip())
    if proc_r.returncode != 0:
        print("Rscript stderr:", proc_r.stderr)
        raise RuntimeError("R Fine-Gray script failed!")

    # =========================================================================
    # 1C. Clinical Safety, Overuse, Initiation vs Continuation, Shield & XAI
    # =========================================================================
    print("\n[1C] Running clinical safety, overuse, initiation/continuation, 5-fold uncertainty shield & XAI...")
    dqn_safe = compute_safety_metrics(df_tr, 'dqn')
    phy_safe = compute_safety_metrics(df_tr, 'physician')

    # Overuse (non-indicated visits) & Initiation vs Continuation vs Discontinuation
    egfr = pd.to_numeric(df_tr['egfr_use'], errors='coerce')
    dip = pd.to_numeric(df_tr['dip_use'], errors='coerce')
    dm = pd.to_numeric(df_tr['dm'], errors='coerce').fillna(0)
    prior_hf = pd.to_numeric(df_tr['prior_hf'], errors='coerce').fillna(0)
    k_elig = pd.to_numeric(df_tr['k_elig'], errors='coerce')
    hist_rasi = pd.to_numeric(df_tr['history_rasi'], errors='coerce').fillna(0)

    elig_rasi = (egfr >= 15) & (dip >= 1)
    elig_sglt2 = ((dm == 1) & (egfr >= 20)) | ((egfr >= 20) & ((dip >= 2) | (prior_hf == 1))) | ((egfr >= 20) & (egfr <= 45) & (dip <= 1))
    elig_mra = (dm == 1) & (egfr > 25) & (k_elig >= 3.5) & (k_elig <= 5.0) & (dip >= 1) & (hist_rasi == 1)

    safety_rows = []
    for k_name in dqn_safe:
        n_d, v_d, r_d = dqn_safe[k_name]
        n_p, v_p, r_p = phy_safe[k_name]
        safety_rows.append({
            'category': 'Contraindication Violation', 'metric': k_name, 'eligible_n': n_d,
            'dqn_count': v_d, 'dqn_pct': round(r_d, 2) if not pd.isna(r_d) else np.nan,
            'physician_count': v_p, 'physician_pct': round(r_p, 2) if not pd.isna(r_p) else np.nan,
        })

    for drug, elig_mask, d_col, p_col, h_col in [
        ('RASi', elig_rasi, 'dqn_rasi', 'physician_rasi', 'history_rasi'),
        ('SGLT2i', elig_sglt2, 'dqn_sglt2i', 'physician_sglt2i', 'history_sglt2i'),
        ('MRA', elig_mra, 'dqn_mra', 'physician_mra', 'history_mra'),
    ]:
        non_elig = ~elig_mask
        safety_rows.append({
            'category': 'Overuse (Non-Indicated)', 'metric': f'{drug}_non_indicated_use',
            'eligible_n': int(non_elig.sum()),
            'dqn_count': int((df_tr.loc[non_elig, d_col] == 1).sum()),
            'dqn_pct': round(float(df_tr.loc[non_elig, d_col].mean() * 100), 2),
            'physician_count': int((df_tr.loc[non_elig, p_col] == 1).sum()),
            'physician_pct': round(float(df_tr.loc[non_elig, p_col].mean() * 100), 2),
        })
        init_mask = (df_tr[h_col] == 0)
        cont_mask = (df_tr[h_col] == 1)
        for tag, mm in [('Initiation (history==0)', init_mask), ('Continuation (history==1)', cont_mask)]:
            safety_rows.append({
                'category': tag, 'metric': f'{drug}_{tag.split()[0].lower()}',
                'eligible_n': int(mm.sum()),
                'dqn_count': int((df_tr.loc[mm, d_col] == 1).sum()),
                'dqn_pct': round(float(df_tr.loc[mm, d_col].mean() * 100), 2),
                'physician_count': int((df_tr.loc[mm, p_col] == 1).sum()),
                'physician_pct': round(float(df_tr.loc[mm, p_col].mean() * 100), 2),
            })
        safety_rows.append({
            'category': 'Discontinuation (history==1 -> 0)', 'metric': f'{drug}_discontinuation',
            'eligible_n': int(cont_mask.sum()),
            'dqn_count': int((df_tr.loc[cont_mask, d_col] == 0).sum()),
            'dqn_pct': round(float((df_tr.loc[cont_mask, d_col] == 0).mean() * 100), 2),
            'physician_count': int((df_tr.loc[cont_mask, p_col] == 0).sum()),
            'physician_pct': round(float((df_tr.loc[cont_mask, p_col] == 0).mean() * 100), 2),
        })
    pd.DataFrame(safety_rows).to_csv(os.path.join(OUT_DIR, 'Table_S_Safety_Overuse_Initiation.csv'), index=False)

    # 5-fold Ensemble Uncertainty + Hard Safety Shield + Gradient Feature Importance
    with open(DataPaths.get_features_list_path(), 'r') as f:
        features_list = json.load(f)['features']
    bert_emb = np.load(DataPaths.get_bert_embeddings_path())

    # Load all 5 fold models & preprocessors to compute OOF Q-values, ensemble std, and input gradients
    device = Config.DEVICE
    fold_models, fold_procs = {}, {}
    for k in range(1, 6):
        fp = FoldFeatureProcessor.load(ModelPaths.get_fold_preprocessor_path(k))
        ag = DQNAgent(len(features_list), Config.NUM_ACTIONS)
        ag.load(ModelPaths.get_fold_model_path(k))
        ag.q_network.eval()
        fold_procs[k] = fp
        fold_models[k] = ag

    # Build OOF state matrix and compute Q-values from own fold + all 5 folds (for epistemic std)
    # Note: for true OOF safety shield we use ONLY the held-out fold's Q-values;
    # for epistemic uncertainty illustration we compute fold-model Q-dispersion on each patient's transformed state.
    assign_df = pd.read_csv(os.path.join(BasePaths.get_training_dir(), 'fold_assignments.csv'))
    pid_to_fold = dict(zip(assign_df['pid'], assign_df['fold']))

    oof_q_list = []
    grad_accum = np.zeros(len(features_list), dtype=np.float64)
    grad_count = 0

    # Also store per-transition 5-fold ensemble Q std (for abstention simulation)
    ens_q_by_key = {}
    for k in range(1, 6):
        val_pids = set(assign_df[assign_df['fold'] == k]['pid'])
        val_raw = proc[proc['pid'].isin(val_pids)].copy()
        val_trans = fold_procs[k].transform(val_raw, bert_embeddings=bert_emb)
        # Keep only non-last visits (transitions)
        max_v = val_trans.groupby('pid')['visit_idx'].transform('max')
        val_step = val_trans[val_trans['visit_idx'] < max_v].copy()
        X_mat = val_step[features_list].fillna(0.0).values.astype(np.float32)

        # Forward + input gradient wrt chosen action Q-value (on held-out fold k!)
        X_t = torch.tensor(X_mat, dtype=torch.float32, device=device, requires_grad=True)
        q_out = fold_models[k].q_network(X_t)
        max_q, best_a = q_out.max(dim=1)
        max_q.sum().backward()
        grad_accum += np.abs(X_t.grad.detach().cpu().numpy()).sum(axis=0)
        grad_count += len(X_mat)

        q_np = q_out.detach().cpu().numpy()
        # Cross-fold Q dispersion on same state (using each fold's model on its own transformed feature space)
        other_qs = [q_np]
        for j in range(1, 6):
            if j == k:
                continue
            vj = fold_procs[j].transform(val_raw, bert_embeddings=bert_emb)
            vj_step = vj[vj['visit_idx'] < max_v]
            Xj = torch.tensor(vj_step[features_list].fillna(0.0).values.astype(np.float32), device=device)
            with torch.no_grad():
                other_qs.append(fold_models[j].q_network(Xj).cpu().numpy())
        stack_q = np.stack(other_qs, axis=0)  # (5, N, 8)
        best_a_np = q_np.argmax(axis=1)
        q_std_chosen = stack_q.std(axis=0)[np.arange(len(best_a_np)), best_a_np]
        vote_agree = (stack_q.argmax(axis=2) == best_a_np[None, :]).mean(axis=0)

        for idx_i, (pid_v, vidx_v) in enumerate(zip(val_step['pid'].values, val_step['visit_idx'].values)):
            oof_q_list.append({
                'patient_id': pid_v, 'visit_idx': int(vidx_v),
                'q_0': q_np[idx_i, 0], 'q_1': q_np[idx_i, 1], 'q_2': q_np[idx_i, 2], 'q_3': q_np[idx_i, 3],
                'q_4': q_np[idx_i, 4], 'q_5': q_np[idx_i, 5], 'q_6': q_np[idx_i, 6], 'q_7': q_np[idx_i, 7],
                'q_std_chosen': float(q_std_chosen[idx_i]),
                'vote_agree': float(vote_agree[idx_i]),
            })

    df_q = pd.DataFrame(oof_q_list)
    df_tr_q = df_tr.merge(df_q, on=['patient_id', 'visit_idx'], how='left')

    # Apply Hard Safety Shield on held-out OOF Q-values
    shield_actions = []
    abstain_flags = []
    q_cols = [f'q_{a}' for a in range(8)]
    q_thresh = float(np.nanquantile(df_tr_q['q_std_chosen'], 0.80))
    for _, r in df_tr_q.iterrows():
        qv = np.array([r[c] for c in q_cols], dtype=float)
        mask = np.ones(8, dtype=bool)
        kr = r['k_raw']
        sb = r['sbp'] if r['sbp_missing'] == 0 else np.nan
        eg = r['egfr']
        # Hard clinical guardrails:
        # 1) k > 5.5 -> forbid RASi (bit 2) & MRA (bit 0)
        # 2) k > 5.0 -> forbid MRA (bit 0)
        # 3) sbp < 90 -> forbid RASi (bit 2)
        # 4) egfr < 20 -> forbid SGLT2i (bit 1)
        # 5) egfr <= 25 -> forbid MRA (bit 0)
        # 6) egfr < 15 -> forbid RASi (bit 2)
        for a in range(8):
            a_mra, a_sglt2, a_rasi = (a & 1) > 0, (a & 2) > 0, (a & 4) > 0
            if pd.notna(kr) and kr > 5.5 and (a_rasi or a_mra):
                mask[a] = False
            if pd.notna(kr) and kr > 5.0 and a_mra:
                mask[a] = False
            if pd.notna(sb) and sb < 90.0 and a_rasi:
                mask[a] = False
            if pd.notna(eg) and eg < 20.0 and a_sglt2:
                mask[a] = False
            if pd.notna(eg) and eg <= 25.0 and a_mra:
                mask[a] = False
            if pd.notna(eg) and eg < 15.0 and a_rasi:
                mask[a] = False
        qv_masked = np.where(mask, qv, -1e9)
        shield_actions.append(int(np.argmax(qv_masked)))
        abstain_flags.append(int((r['q_std_chosen'] > q_thresh) or (r['vote_agree'] < 0.6)))

    df_tr_q['shield_action'] = shield_actions
    df_tr_q['shield_mra'] = (df_tr_q['shield_action'] & 1 > 0).astype(int)
    df_tr_q['shield_sglt2i'] = (df_tr_q['shield_action'] & 2 > 0).astype(int)
    df_tr_q['shield_rasi'] = (df_tr_q['shield_action'] & 4 > 0).astype(int)
    df_tr_q['abstain'] = abstain_flags

    # Compare Raw CQL-DDQN vs Safety-Shielded vs Shielded+Abstention
    shield_rows = []
    for label, subset, pref in [
        ('Raw CQL-DDQN (100% coverage)', df_tr_q, 'dqn'),
        ('CQL-DDQN + Hard Safety Shield (100% coverage)', df_tr_q, 'shield'),
        ('CQL-DDQN + Shield + Uncertainty Abstention (Confident subset)', df_tr_q[df_tr_q['abstain'] == 0], 'shield'),
        ('Observed Physician (100% coverage)', df_tr_q, 'physician'),
    ]:
        tmp = subset.copy()
        if pref == 'shield':
            tmp['dqn_mra'] = tmp['shield_mra']
            tmp['dqn_sglt2i'] = tmp['shield_sglt2i']
            tmp['dqn_rasi'] = tmp['shield_rasi']
        gm = compute_gdmt_metrics(tmp)
        sm_res = compute_safety_metrics(subset, pref)
        shield_rows.append({
            'policy_variant': label,
            'coverage_pct': round(len(subset) / len(df_tr_q) * 100.0, 2),
            'gdmt_any_pct': round(gm['phys_any_pct'] if pref == 'physician' else gm['dqn_any_pct'], 2),
            'gdmt_full_pct': round(gm['phys_full_pct'] if pref == 'physician' else gm['dqn_full_pct'], 2),
            'k_gt_5.5_rasi_mra_pct': round(sm_res['k_gt_5.5_rasi_or_mra'][2], 2),
            'k_gt_5.0_mra_pct': round(sm_res['k_gt_5.0_mra'][2], 2),
            'sbp_lt_90_rasi_pct': round(sm_res['sbp_lt_90_rasi'][2], 2),
            'egfr_lt_20_sglt2i_pct': round(sm_res['egfr_lt_20_sglt2i'][2], 2),
            'egfr_le_25_mra_pct': round(sm_res['egfr_le_25_mra'][2], 2),
        })
    pd.DataFrame(shield_rows).to_csv(os.path.join(OUT_DIR, 'Table_S_Uncertainty_and_Safety_Shield.csv'), index=False)

    # Feature importance aggregation (clinical domains + top individual features)
    mean_grad = grad_accum / max(grad_count, 1)
    fi_df = pd.DataFrame({'feature': features_list, 'mean_abs_grad': mean_grad})
    fi_df['rel_importance_pct'] = fi_df['mean_abs_grad'] / fi_df['mean_abs_grad'].sum() * 100.0

    def map_group(f):
        if f.startswith('claim_bert_'):
            return 'Chief-complaint BERT (64d)'
        if f.startswith('claim_'):
            return 'Chief-complaint rules & length'
        if f.endswith('_missing'):
            return 'Missingness masks (22d)'
        if f in ('history_rasi', 'history_sglt2i', 'history_mra'):
            return 'Prior medication history'
        if f in ('egfr_z', 'ualb', 'proteinuria_dipstick_grade'):
            return 'Kidney function & proteinuria'
        if f in ('k_z', 'na_z', 'ca_z', 'p_z', 'pth_z'):
            return 'Electrolytes & mineral bone'
        if f in ('sbp_z', 'dbp_z', 'ht'):
            return 'Blood pressure & hypertension'
        if f in ('glu_z', 'hba1c_z', 'dm'):
            return 'Glycemic control & diabetes'
        if f in ('prior_cvd', 'prior_hf', 'prior_stroke', 'prior_kf'):
            return 'Prior CV/renal event history'
        if f in ('ckd_duration_z', 'number_z', 'number_bin', 'days_since_last_z', 'days_since_first_z', 'within_6months'):
            return 'Longitudinal timing & visits'
        if f in ('age_z', 'sex', 'bmi_z', 'smoking', 'alcohol'):
            return 'Demographics & lifestyle'
        return 'Other lab panels (lipids/liver/Hb/Alb)'

    fi_df['domain'] = fi_df['feature'].apply(map_group)
    fi_df = fi_df.sort_values('rel_importance_pct', ascending=False)
    fi_df.to_csv(os.path.join(OUT_DIR, 'Table_S_Feature_Importance.csv'), index=False)

    dom_df = fi_df.groupby('domain')['rel_importance_pct'].sum().sort_values(ascending=True)
    top15 = fi_df[~fi_df['feature'].str.startswith('claim_bert_')].head(15).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    axes[0].barh(dom_df.index, dom_df.values, color='#4c78a8', edgecolor='black', linewidth=0.6)
    axes[0].set_xlabel('Aggregate Gradient Attribution (%)', fontsize=11, fontweight='bold')
    axes[0].set_title('(a) Attribution by Clinical Feature Domain', fontsize=12, fontweight='bold')
    for idx_v, v in enumerate(dom_df.values):
        axes[0].text(v + 0.4, idx_v, f'{v:.1f}%', va='center', fontsize=9)
    axes[0].set_xlim(0, dom_df.max() * 1.18)
    axes[0].grid(axis='x', linestyle='--', alpha=0.35)

    axes[1].barh(top15['feature'], top15['rel_importance_pct'], color='#e45756', edgecolor='black', linewidth=0.6)
    axes[1].set_xlabel('Individual Feature Attribution (%)', fontsize=11, fontweight='bold')
    axes[1].set_title('(b) Top-15 Structured Features (Excl. Individual BERT Dims)', fontsize=12, fontweight='bold')
    for idx_v, v in enumerate(top15['rel_importance_pct'].values):
        axes[1].text(v + 0.05, idx_v, f'{v:.2f}%', va='center', fontsize=9)
    axes[1].set_xlim(0, top15['rel_importance_pct'].max() * 1.2)
    axes[1].grid(axis='x', linestyle='--', alpha=0.35)

    plt.tight_layout()
    for ext in ('.png', '.pdf'):
        plt.savefig(os.path.join(OUT_DIR, f'Figure_S_Feature_Importance_Interpretability{ext}'), dpi=300, bbox_inches='tight')
    plt.close()

    # =========================================================================
    # 1D. Subgroup Fairness Audit (R2.17)
    # =========================================================================
    print("\n[1D] Computing subgroup fairness audit...")
    df_tr['age_grp'] = np.where(df_tr['age'] < 60, 'Age < 60', 'Age >= 60')
    df_tr['sex_grp'] = np.where(df_tr['sex'] == 0, 'Male', 'Female')
    df_tr['urban_grp'] = np.where(df_tr['urban'] == 1, 'Urban', 'Rural')
    df_tr['dm_grp'] = np.where(df_tr['dm'] == 1, 'Diabetes', 'No Diabetes')
    # Match unspecified/other insurance label ('\u5176\u4ed6')
    df_tr['ins_grp'] = np.where(df_tr['insurance'] == '\u5176\u4ed6', 'Others/Unspecified', 'Named Public/Basic Insurance')
    df_tr['stage_grp'] = df_tr['baseline_stage_num'].apply(lambda s: f'Stage {int(s)}' if pd.notna(s) else 'Unknown')

    fair_rows = []
    for dim, col in [
        ('Age', 'age_grp'), ('Sex', 'sex_grp'), ('Baseline CKD Stage', 'stage_grp'),
        ('Diabetes', 'dm_grp'), ('Residence (Non-state)', 'urban_grp'), ('Insurance (Non-state)', 'ins_grp'),
    ]:
        for val, sub in df_tr.groupby(col):
            gm = compute_gdmt_metrics(sub)
            sm_d = compute_safety_metrics(sub, 'dqn')
            fair_rows.append({
                'dimension': dim, 'subgroup': val,
                'n_patients': int(sub['patient_id'].nunique()),
                'n_transitions': int(len(sub)),
                'dqn_gdmt_any_pct': round(gm['dqn_any_pct'], 2),
                'phys_gdmt_any_pct': round(gm['phys_any_pct'], 2),
                'gdmt_gain_pct': round(gm['dqn_any_pct'] - gm['phys_any_pct'], 2),
                'dqn_gdmt_full_pct': round(gm['dqn_full_pct'], 2),
                'policy_concordance_pct': round(float(sub['concordant'].mean() * 100), 2),
                'k_gt_5.5_viol_pct': round(sm_d['k_gt_5.5_rasi_or_mra'][2], 2) if not pd.isna(sm_d['k_gt_5.5_rasi_or_mra'][2]) else np.nan,
                'egfr_lt_20_sglt2_viol_pct': round(sm_d['egfr_lt_20_sglt2i'][2], 2) if not pd.isna(sm_d['egfr_lt_20_sglt2i'][2]) else np.nan,
            })
    pd.DataFrame(fair_rows).to_csv(os.path.join(OUT_DIR, 'Table_S_Subgroup_Fairness.csv'), index=False)

    # =========================================================================
    # 1E. Non-Retraining Sensitivity Analyses S5-S9 (S10 already in Fine-Gray CSV)
    # =========================================================================
    print("\n[1E] Running non-retraining sensitivity analyses S5-S8a...")
    sens_rows = []

    def add_sens(code, desc, sub_df, egfr_col='egfr'):
        tmp = sub_df.copy()
        tmp['egfr_use'] = tmp[egfr_col]
        tmp['dip_use'] = tmp['proteinuria_dipstick_grade']
        gm = compute_gdmt_metrics(tmp)
        sm_d = compute_safety_metrics(tmp, 'dqn')
        sens_rows.append({
            'sensitivity': code, 'subset_description': desc,
            'n_patients': int(tmp['patient_id'].nunique()),
            'n_transitions': int(len(tmp)),
            'dqn_rasi_pct': round(gm['dqn_rasi_pct'], 2), 'phys_rasi_pct': round(gm['phys_rasi_pct'], 2),
            'dqn_sglt2i_pct': round(gm['dqn_sglt2i_pct'], 2), 'phys_sglt2i_pct': round(gm['phys_sglt2i_pct'], 2),
            'dqn_mra_pct': round(gm['dqn_mra_pct'], 2), 'phys_mra_pct': round(gm['phys_mra_pct'], 2),
            'dqn_any_pct': round(gm['dqn_any_pct'], 2), 'phys_any_pct': round(gm['phys_any_pct'], 2),
            'dqn_full_pct': round(gm['dqn_full_pct'], 2), 'phys_full_pct': round(gm['phys_full_pct'], 2),
            'k_gt_5.5_viol_pct': round(sm_d['k_gt_5.5_rasi_or_mra'][2], 2) if not pd.isna(sm_d['k_gt_5.5_rasi_or_mra'][2]) else np.nan,
        })

    # Primary reference
    add_sens('Primary', 'Full 5-fold OOF cohort (CKD-EPI 2009)', df_tr)

    # S5: Measured K & SBP
    add_sens('S5a', 'Measured K visits only (k_missing==0)', df_tr[df_tr['k_missing'] == 0])
    add_sens('S5b', 'Measured K & SBP visits (k_missing==0 & sbp_missing==0)', df_tr[(df_tr['k_missing'] == 0) & (df_tr['sbp_missing'] == 0)])

    # S6: Persistent CKD (>=90d span; post-ckd_date visits)
    pids_90d = set(pat[pat['fu_days'] >= 90]['pid'])
    add_sens('S6a', 'Persistent CKD (first-to-last Scr span >= 90 days)', df_tr[df_tr['patient_id'].isin(pids_90d)])
    df_tr['ckd_dt'] = pd.to_datetime(df_tr['ckd_date'], errors='coerce')
    add_sens('S6b', 'Post-diagnosis visits only (cre_date >= ckd_date)', df_tr[df_tr['cre_dt'] >= df_tr['ckd_dt']])

    # S7: 2021 Race-Free CKD-EPI
    df_tr['egfr_2021'] = ckd_epi_2021(df_tr['cre_mgdl'], df_tr['age'], df_tr['sex'])
    add_sens('S7', '2021 Race-Free CKD-EPI equation', df_tr, egfr_col='egfr_2021')

    # S8a: Calendar period stratification
    df_tr['vis_year'] = df_tr['cre_dt'].dt.year
    add_sens('S8a_early', 'Calendar period 2020-2023 (pre-KDIGO 2024)', df_tr[df_tr['vis_year'] <= 2023])
    add_sens('S8a_late', 'Calendar period 2024-2025 (contemporary)', df_tr[df_tr['vis_year'] >= 2024])

    pd.DataFrame(sens_rows).to_csv(os.path.join(OUT_DIR, 'Table_S_Sensitivity_S5_to_S8a.csv'), index=False)

    # Also save 2021 CKD-EPI stage migration & Plan B comparison
    pat['base_egfr_2021'] = ckd_epi_2021(first_vis.set_index('pid').loc[pat['pid'], 'cre_mgdl'].values, pat['age'].values, pat['sex'].values)
    pat['final_egfr_2021'] = ckd_epi_2021(last_vis.set_index('pid').loc[pat['pid'], 'cre_mgdl'].values, last_vis.set_index('pid').loc[pat['pid'], 'age'].values, pat['sex'].values)
    pat['base_stage_2021'] = pat['base_egfr_2021'].apply(egfr_to_stage)
    mig = pd.crosstab(pat['baseline_stage_num'], pat['base_stage_2021'], margins=True)
    mig.to_csv(os.path.join(OUT_DIR, 'Table_S7_CKDEPI2021_Stage_Migration.csv'))

    print("\nStage 1 finished successfully! Outputs saved to:", OUT_DIR)


if __name__ == '__main__':
    main()
