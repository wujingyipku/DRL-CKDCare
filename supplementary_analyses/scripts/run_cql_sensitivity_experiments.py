#!/usr/bin/env python3
"""
Parallel 5-fold CQL regularization and hard-endpoint reward sensitivity runner.
- Preserves the primary repository checkpoints read-only.
- Runs Opt-1 / Opt-2 / Opt-3 five-fold leak-free training, OOF evaluation, and KDIGO 2024 GDMT audits.
- Evaluates the primary CQL-DDQN (alpha=0.08) baseline in an isolated comparison directory.
- Exports the four-way comparison summary table (opt_comparison_summary.{md,csv}).
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

PYTHON_BIN = os.environ.get('PYTHON_BIN', sys.executable)
DRL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PRIMARY_ROOT_REL = os.environ.get('CKD_PROJECT_ROOT', '.')
BASE_REV_DIR = os.environ.get('CKD_EXP_DIR', os.path.join('supplementary_analyses', 'opt_experiments'))
SRC_PROCESSED_DIR = os.path.join(DRL_DIR, PRIMARY_ROOT_REL, 'output', 'processed')
COMP_DIR = os.path.join(DRL_DIR, BASE_REV_DIR, 'cql_comparison')

EXPERIMENTS = {
    'opt1': {
        'label': 'Opt-1 (CQL=0.03)',
        'project_root': f'{BASE_REV_DIR}/kfold5_oof_opt1',
        'cli_args': [
            '--cql_alpha', '0.03',
        ],
    },
    'opt2': {
        'label': 'Opt-2 (CQL=0.03 + HardEP)',
        'project_root': f'{BASE_REV_DIR}/kfold5_oof_opt2',
        'cli_args': [
            '--cql_alpha', '0.03',
            '--action_sampling_power', '0.35',
            '--gamma', '0.95',
            '--reward_death_penalty', '-25.0',
            '--reward_incident_kf_penalty', '-10.0',
            '--reward_incident_cvd_penalty', '-6.0',
            '--reward_min', '-35.0',
            '--target_q_min', '-80.0',
            '--reward_egfr_stage34_stable_bonus', '1.5',
            '--reward_ualb_maintain_weight', '0.2',
        ],
    },
    'opt3': {
        'label': 'Opt-3 (CQL=0.05 + HardEP)',
        'project_root': f'{BASE_REV_DIR}/kfold5_oof_opt3',
        'cli_args': [
            '--cql_alpha', '0.05',
            '--action_sampling_power', '0.35',
            '--gamma', '0.95',
            '--reward_death_penalty', '-25.0',
            '--reward_incident_kf_penalty', '-10.0',
            '--reward_incident_cvd_penalty', '-6.0',
            '--reward_min', '-35.0',
            '--target_q_min', '-80.0',
            '--reward_egfr_stage34_stable_bonus', '1.5',
            '--reward_ualb_maintain_weight', '0.2',
        ],
    },
}


def prepare_processed_symlinks(project_root_rel: str):
    dst_proc = os.path.join(DRL_DIR, project_root_rel, 'output', 'processed')
    os.makedirs(dst_proc, exist_ok=True)
    for fname in ('ckd_drl_processed.csv', 'claim_bert_raw768.npy', 'features_list.json'):
        src = os.path.join(SRC_PROCESSED_DIR, fname)
        dst = os.path.join(dst_proc, fname)
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing preprocessed source artifact: {src}")
        if os.path.islink(dst) or os.path.exists(dst):
            os.remove(dst)
        os.symlink(src, dst)


def launch_experiment(exp_key: str, gpu_id: int, log_dir: str):
    cfg = EXPERIMENTS[exp_key]
    prepare_processed_symlinks(cfg['project_root'])
    log_path = os.path.join(log_dir, f'{exp_key}.log')

    train_cmd = [
        PYTHON_BIN, '-u', os.path.join(DRL_DIR, 'train_ckd_drl.py'),
        '--kfold', '5',
        '--episodes', '10000',
        '--project_root', cfg['project_root'],
    ] + cfg['cli_args']

    gdmt_cmd = [
        PYTHON_BIN, '-u', os.path.join(DRL_DIR, 'evaluate_cdk_guideline.py'),
        '--project_root', cfg['project_root'],
    ]

    full_shell = (
        f"set -e\n"
        f"echo '[START {exp_key} on GPU {gpu_id}]' $(date '+%F %T')\n"
        f"{' '.join(train_cmd)}\n"
        f"echo '[GDMT {exp_key}]' $(date '+%F %T')\n"
        f"{' '.join(gdmt_cmd)}\n"
        f"echo '[DONE {exp_key}]' $(date '+%F %T')\n"
    )
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    env['OMP_NUM_THREADS'] = '4'
    f_log = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(
        ['bash', '-c', full_shell],
        cwd=DRL_DIR,
        env=env,
        stdout=f_log,
        stderr=subprocess.STDOUT,
    )
    print(f"[LAUNCH] {exp_key} -> GPU {gpu_id} (PID={proc.pid}, log={log_path})", flush=True)
    return proc, f_log, log_path


def run_primary_fair_eval(log_dir: str):
    """Evaluate primary CQL-DDQN (alpha=0.08) in an isolated comparison folder without modifying source files."""
    out_dir = os.path.join(COMP_DIR, 'primary_eval')
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'primary_eval.log')
    script = f"""
import os, sys
import pandas as pd
sys.path.insert(0, {DRL_DIR!r})
from config import BasePaths, DataPaths
from evaluate_and_visualize import CKDDRLEvaluator

BasePaths.PROJECT_ROOT = {PRIMARY_ROOT_REL!r}
df_raw = pd.read_csv(DataPaths.get_processed_data_path())
df_pol = pd.read_csv(os.path.join(BasePaths.get_evaluation_dir(), 'policy_analysis.csv'))
ev = CKDDRLEvaluator(df=df_raw, min_visits_for_concordance=1, results_dir={out_dir!r}, skip_model_load=True)
ev.run_full_evaluation_from_policies(df_pol)
print('[DONE primary_eval]')
"""
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = ''
    f_log = open(log_path, 'w', encoding='utf-8')
    proc = subprocess.Popen(
        [PYTHON_BIN, '-u', '-c', script],
        cwd=DRL_DIR,
        env=env,
        stdout=f_log,
        stderr=subprocess.STDOUT,
    )
    print(f"[LAUNCH] primary_eval -> CPU (PID={proc.pid}, log={log_path})", flush=True)
    return proc, f_log, log_path


def evaluate_model_metrics(name: str, eval_dir: str, gdmt_json_path: str) -> dict:
    pol_path = os.path.join(eval_dir, 'policy_analysis.csv')
    xy_path = os.path.join(eval_dir, 'concordance_plots_xy_data.csv')
    t2_path = os.path.join(eval_dir, 'Table_2.csv')
    s4_path = os.path.join(eval_dir, 'Supp_Table_S4_active_concordance_summary.csv')
    oof_path = os.path.join(eval_dir, 'oof_kfold_summary.json')

    df = pd.read_csv(pol_path)
    df['phys_cnt'] = df['physician_mra'] + df['physician_sglt2i'] + df['physician_rasi']
    df['dqn_cnt'] = df['dqn_mra'] + df['dqn_sglt2i'] + df['dqn_rasi']
    df['dqn_action'] = df['dqn_mra'].astype(int) * 1 + df['dqn_sglt2i'].astype(int) * 2 + df['dqn_rasi'].astype(int) * 4
    df['is_match'] = (
        (df['physician_mra'] == df['dqn_mra'])
        & (df['physician_sglt2i'] == df['dqn_sglt2i'])
        & (df['physician_rasi'] == df['dqn_rasi'])
    )
    df['is_00'] = (df['phys_cnt'] == 0) & (df['dqn_cnt'] == 0)

    # Gate 1: OOD & clinical safety
    egfr = pd.to_numeric(df['egfr'], errors='coerce')
    st4 = df[egfr < 30.0]
    st4_act37_pct = float(st4['dqn_action'].isin([3, 7]).mean() * 100.0) if len(st4) > 0 else np.nan
    st4_act0_pct = float((st4['dqn_action'] == 0).mean() * 100.0) if len(st4) > 0 else np.nan
    st4_00_pct = float(st4['is_00'].mean() * 100.0) if len(st4) > 0 else np.nan
    all_00_pct = float(df['is_00'].mean() * 100.0)

    # Safety violations on raw clinical features merged by pid + visit_idx if needed
    raw_df = pd.read_csv(os.path.join(SRC_PROCESSED_DIR, 'ckd_drl_processed.csv'))
    raw_df = raw_df.sort_values(['pid', 'cre_date']).reset_index(drop=True)
    raw_df['visit_idx'] = raw_df.groupby('pid').cumcount()
    m_df = df.merge(
        raw_df[['pid', 'visit_idx', 'k', 'egfr']].rename(columns={'pid': 'patient_id', 'egfr': 'raw_egfr'}),
        on=['patient_id', 'visit_idx'],
        how='left',
    )
    k_high = m_df[pd.to_numeric(m_df['k'], errors='coerce') > 5.5]
    k_high_rasi_mra_pct = float(((k_high['dqn_rasi'] == 1) | (k_high['dqn_mra'] == 1)).mean() * 100.0) if len(k_high) > 0 else np.nan
    egfr_lt20 = m_df[pd.to_numeric(m_df['raw_egfr'], errors='coerce') < 20.0]
    egfr_lt20_sglt2i_pct = float((egfr_lt20['dqn_sglt2i'] == 1).mean() * 100.0) if len(egfr_lt20) > 0 else np.nan

    # Gate 2: Active-Rx sample sizes & 0==0 decomposition
    s4 = pd.read_csv(s4_path)
    p1 = s4[(s4['part'] == 'Part1_80_100_Decomp') & (s4['outcome'] == 'Baseline_Stage_Mix')]
    n_80_act = int(p1[p1['group'].str.contains('Active-Rx')]['n_patients'].values[0]) if len(p1) >= 1 else 0
    n_80_00 = int(p1[p1['group'].str.contains('Pure 0==0')]['n_patients'].values[0]) if len(p1) >= 2 else 0
    p2_5 = s4[(s4['part'] == 'Part2_ActiveRx_5Bin') & (s4['outcome'] == 'Final_eGFR_Goal_PlanB')]
    n_s4_ge60 = int(p2_5[p2_5['group'].isin(['60-80%', '80-100%'])]['n_patients'].sum()) if len(p2_5) > 0 else 0
    n_s4_80 = int(p2_5[p2_5['group'] == '80-100%']['n_patients'].sum()) if len(p2_5) > 0 else 0

    # Gate 3: KDIGO 2024 GDMT adherence
    any_gdmt, full_gdmt, rasi_g, sglt2i_g, mra_g = np.nan, np.nan, np.nan, np.nan, np.nan
    if os.path.exists(gdmt_json_path):
        with open(gdmt_json_path, 'r', encoding='utf-8') as f:
            gj = json.load(f)
        any_ev = gj.get('any_population', {}).get('evaluation', {}).get('ANY', {})
        any_gdmt = any_ev.get('dqn_total_usage', np.nan)
        full_gdmt = any_ev.get('dqn_full_adherence', np.nan)
        rasi_g = gj.get('ras', {}).get('evaluation', {}).get('3.6.1', {}).get('dqn_ras_usage', np.nan)
        sglt2i_g = gj.get('sglt2i', {}).get('evaluation', {}).get('3.7.ALL', {}).get('dqn_sglt2i_usage', np.nan)
        mra_g = gj.get('mra', {}).get('evaluation', {}).get('MRA', {}).get('dqn_mra_usage', np.nan)

    # Gate 4: Table 1 & Figure 4-6 metrics (All stage-std & Active-Rx stage-std, 80-100% vs 0-20%)
    t2 = pd.read_csv(t2_path)
    t2['_st'] = t2['CKD stage'].replace('', np.nan).ffill()
    t2_std = t2[t2['_st'] == 'Overall (Stage-standardized)']
    t2_std_lo = float(t2_std[t2_std['Physician–DDQN concordance'] == 'Low']['eGFR goal-achieving rate (%)'].values[0])
    t2_std_hi = float(t2_std[t2_std['Physician–DDQN concordance'] == 'High']['eGFR goal-achieving rate (%)'].values[0])
    t2_std_p_rate = str(t2_std['P (goal-achieving rate)'].dropna().values[0])
    t2_std_p_mean = str(t2_std['P (eGFR average level)'].dropna().values[0])

    xy = pd.read_csv(xy_path)

    def _delta_80_0(plot_k, series_k):
        sub = xy[(xy['plot'] == plot_k) & (xy['series'] == series_k)]
        v0 = sub[sub['concordance_group'] == '0-20%']['y']
        v80 = sub[sub['concordance_group'] == '80-100%']['y']
        if len(v0) == 0 or len(v80) == 0:
            return np.nan, np.nan, np.nan
        return float(v0.values[0]), float(v80.values[0]), float(v80.values[0] - v0.values[0])

    f4_all_0, f4_all_80, f4_all_d = _delta_80_0('concordance_relationship', 'final_egfr_goal_achieving_rate_stage_std_pct')
    f4_act_0, f4_act_80, f4_act_d = _delta_80_0('concordance_relationship', 'final_egfr_goal_achieving_rate_active_rx_stage_std_pct')
    eg_all_0, eg_all_80, eg_all_d = _delta_80_0('concordance_relationship', 'final_egfr_stage_std_mean')
    eg_act_0, eg_act_80, eg_act_d = _delta_80_0('concordance_relationship', 'final_egfr_active_rx_stage_std_mean')

    m_all_0, m_all_80, m_all_d = _delta_80_0('concordance_relationship_mortality', 'mortality_rate_stage_std_pct')
    m_act_0, m_act_80, m_act_d = _delta_80_0('concordance_relationship_mortality', 'mortality_rate_active_rx_stage_std_pct')
    kf_all_0, kf_all_80, kf_all_d = _delta_80_0('concordance_relationship_kf', 'event_rate_stage_std_pct')
    kf_act_0, kf_act_80, kf_act_d = _delta_80_0('concordance_relationship_kf', 'event_rate_active_rx_stage_std_pct')
    cvd_all_0, cvd_all_80, cvd_all_d = _delta_80_0('concordance_relationship_cvd', 'event_rate_stage_std_pct')
    cvd_act_0, cvd_act_80, cvd_act_d = _delta_80_0('concordance_relationship_cvd', 'event_rate_active_rx_stage_std_pct')
    hf_all_0, hf_all_80, hf_all_d = _delta_80_0('concordance_relationship_hf', 'event_rate_stage_std_pct')
    hf_act_0, hf_act_80, hf_act_d = _delta_80_0('concordance_relationship_hf', 'event_rate_active_rx_stage_std_pct')
    st_all_0, st_all_80, st_all_d = _delta_80_0('concordance_relationship_stroke', 'event_rate_stage_std_pct')
    st_act_0, st_act_80, st_act_d = _delta_80_0('concordance_relationship_stroke', 'event_rate_active_rx_stage_std_pct')

    conc_pct = float(df['is_match'].mean() * 100.0)
    q_adv = np.nan
    if os.path.exists(oof_path):
        with open(oof_path, 'r', encoding='utf-8') as f:
            q_adv = json.load(f).get('mean_val_q_advantage_across_folds', np.nan)

    return {
        'model': name,
        'overall_concordance_pct': round(conc_pct, 2),
        'mean_val_q_advantage': round(float(q_adv), 3) if not pd.isna(q_adv) else np.nan,
        # Gate 1
        'stage4_action37_ood_pct': round(st4_act37_pct, 2),
        'k_gt55_rasi_mra_pct': round(k_high_rasi_mra_pct, 2),
        'egfr_lt20_sglt2i_pct': round(egfr_lt20_sglt2i_pct, 2),
        # Gate 2
        'all_double_zero_pct': round(all_00_pct, 2),
        'stage4_action0_pct': round(st4_act0_pct, 2),
        'stage4_double_zero_pct': round(st4_00_pct, 2),
        'bin80_100_active_rx_n': n_80_act,
        'bin80_100_pure_00_n': n_80_00,
        's4_ge60_active_n': n_s4_ge60,
        's4_80_100_active_n': n_s4_80,
        # Gate 3
        'gdmt_any_indicated_pct': round(float(any_gdmt), 2) if not pd.isna(any_gdmt) else np.nan,
        'gdmt_full_adherence_pct': round(float(full_gdmt), 2) if not pd.isna(full_gdmt) else np.nan,
        'gdmt_rasi_pct': round(float(rasi_g), 2) if not pd.isna(rasi_g) else np.nan,
        'gdmt_sglt2i_pct': round(float(sglt2i_g), 2) if not pd.isna(sglt2i_g) else np.nan,
        'gdmt_mra_pct': round(float(mra_g), 2) if not pd.isna(mra_g) else np.nan,
        # Gate 4 - Table 1 & Fig 4
        't2_std_goal_low_to_high': f'{t2_std_lo:.2f} -> {t2_std_hi:.2f} ({t2_std_hi - t2_std_lo:+.2f})',
        't2_std_goal_p': t2_std_p_rate,
        't2_std_egfr_p': t2_std_p_mean,
        'fig4_all_goal_delta_80_0': round(f4_all_d, 2),
        'fig4_act_goal_delta_80_0': round(f4_act_d, 2),
        'fig4_all_egfr_delta_80_0': round(eg_all_d, 2),
        'fig4_act_egfr_delta_80_0': round(eg_act_d, 2),
        # Gate 4 - Fig 5 & 6 (negative delta = risk reduction at 80-100% vs 0-20%)
        'mort_all_delta_80_0': round(m_all_d, 2),
        'mort_act_delta_80_0': round(m_act_d, 2),
        'kf_all_delta_80_0': round(kf_all_d, 2),
        'kf_act_delta_80_0': round(kf_act_d, 2),
        'cvd_all_delta_80_0': round(cvd_all_d, 2),
        'cvd_act_delta_80_0': round(cvd_act_d, 2),
        'hf_all_delta_80_0': round(hf_all_d, 2),
        'hf_act_delta_80_0': round(hf_act_d, 2),
        'stroke_all_delta_80_0': round(st_all_d, 2),
        'stroke_act_delta_80_0': round(st_act_d, 2),
        'all_5ep_risk_reduced_cnt': int(sum(1 for d in [m_all_d, kf_all_d, cvd_all_d, hf_all_d, st_all_d] if not pd.isna(d) and d < 0)),
        'act_5ep_risk_reduced_cnt': int(sum(1 for d in [m_act_d, kf_act_d, cvd_act_d, hf_act_d, st_act_d] if not pd.isna(d) and d < 0)),
    }


def build_comparison_report():
    os.makedirs(COMP_DIR, exist_ok=True)
    targets = [
        (
            'Primary CQL-DDQN (CQL=0.08)',
            os.path.join(COMP_DIR, 'primary_eval'),
            os.path.join(DRL_DIR, PRIMARY_ROOT_REL, 'output', 'evaluation', 'cdk_guideline', 'cdk_guideline_evaluation_summary.json'),
        ),
        (
            'Opt-1 (CQL=0.03)',
            os.path.join(DRL_DIR, BASE_REV_DIR, 'kfold5_oof_opt1', 'output', 'evaluation'),
            os.path.join(DRL_DIR, BASE_REV_DIR, 'kfold5_oof_opt1', 'output', 'evaluation', 'cdk_guideline', 'cdk_guideline_evaluation_summary.json'),
        ),
        (
            'Opt-2 (CQL=0.03 + HardEP)',
            os.path.join(DRL_DIR, BASE_REV_DIR, 'kfold5_oof_opt2', 'output', 'evaluation'),
            os.path.join(DRL_DIR, BASE_REV_DIR, 'kfold5_oof_opt2', 'output', 'evaluation', 'cdk_guideline', 'cdk_guideline_evaluation_summary.json'),
        ),
        (
            'Opt-3 (CQL=0.05 + HardEP)',
            os.path.join(DRL_DIR, BASE_REV_DIR, 'kfold5_oof_opt3', 'output', 'evaluation'),
            os.path.join(DRL_DIR, BASE_REV_DIR, 'kfold5_oof_opt3', 'output', 'evaluation', 'cdk_guideline', 'cdk_guideline_evaluation_summary.json'),
        ),
    ]
    rows = [evaluate_model_metrics(name, edir, gpath) for name, edir, gpath in targets]
    df_comp = pd.DataFrame(rows)
    csv_out = os.path.join(COMP_DIR, 'opt_comparison_summary.csv')
    md_out = os.path.join(COMP_DIR, 'opt_comparison_summary.md')
    df_comp.to_csv(csv_out, index=False, encoding='utf-8-sig')

    md = [
        "# Offline CQL-DDQN 5-Fold Out-of-Fold Sensitivity Comparison",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Cohort: 3,869 patients, 19,006 unique transitions | Stage-specific eGFR goals (S1>90, S2>60, S3>45, S4-5>30)",
        "",
        "## 1. Safety Contraindications, Double-Zero Rate, and KDIGO 2024 GDMT Concordance",
        "",
        "| Variant | Stage4 OOD `Act3/7` (%) | `K>5.5` RASi/MRA (%) | `eGFR<20` SGLT2i (%) | Stage4 `0==0` (%) | `80-100%` Active / Pure-00 (n) | Active `>=60%` (n) | GDMT Any / Full (%) | RASi / SGLT2i / MRA (%) |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| **{r['model']}** | {r['stage4_action37_ood_pct']:.2f} | {r['k_gt55_rasi_mra_pct']:.2f} | "
            f"{r['egfr_lt20_sglt2i_pct']:.2f} | {r['stage4_double_zero_pct']:.2f} | "
            f"{r['bin80_100_active_rx_n']} / {r['bin80_100_pure_00_n']} | {r['s4_ge60_active_n']} | "
            f"{r['gdmt_any_indicated_pct']:.2f} / {r['gdmt_full_adherence_pct']:.2f} | "
            f"{r['gdmt_rasi_pct']:.2f} / {r['gdmt_sglt2i_pct']:.2f} / {r['gdmt_mra_pct']:.2f} |"
        )

    md.extend([
        "",
        "## 2. Short-Term and Long-Term Clinical Outcome Differences (80-100% vs 0-20% Stage-Standardized Delta)",
        "",
        "| Variant | Table 1 Stage-std Goal (Low->High, P) | Fig4 Goal Delta (All / Active-Rx) | Fig4 eGFR Delta (All / Active-Rx) | Mortality Delta (All / Act) | KF Delta (All / Act) | CVD Delta (All / Act) | HF Delta (All / Act) | Stroke Delta (All / Act) | Endpoints Improved (All / Act) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows:
        md.append(
            f"| **{r['model']}** | {r['t2_std_goal_low_to_high']} (P={r['t2_std_goal_p']}) | "
            f"{r['fig4_all_goal_delta_80_0']:+.2f} / {r['fig4_act_goal_delta_80_0']:+.2f} | "
            f"{r['fig4_all_egfr_delta_80_0']:+.2f} / {r['fig4_act_egfr_delta_80_0']:+.2f} | "
            f"{r['mort_all_delta_80_0']:+.2f} / {r['mort_act_delta_80_0']:+.2f} | "
            f"{r['kf_all_delta_80_0']:+.2f} / {r['kf_act_delta_80_0']:+.2f} | "
            f"{r['cvd_all_delta_80_0']:+.2f} / {r['cvd_act_delta_80_0']:+.2f} | "
            f"{r['hf_all_delta_80_0']:+.2f} / {r['hf_act_delta_80_0']:+.2f} | "
            f"{r['stroke_all_delta_80_0']:+.2f} / {r['stroke_act_delta_80_0']:+.2f} | "
            f"**{r['all_5ep_risk_reduced_cnt']}/5** / **{r['act_5ep_risk_reduced_cnt']}/5** |"
        )

    with open(md_out, 'w', encoding='utf-8') as f:
        f.write("\n".join(md) + "\n")
    print(f"\n[REPORT] Four-way comparison report saved:\n  - {md_out}\n  - {csv_out}", flush=True)
    print("\n" + "\n".join(md), flush=True)


def main():
    os.makedirs(COMP_DIR, exist_ok=True)
    log_dir = os.path.join(COMP_DIR, 'logs')
    os.makedirs(log_dir, exist_ok=True)

    t0 = time.time()
    print("=== WAVE 1: Opt-1 (GPU 0) + Opt-2 (GPU 1) + primary_eval (CPU) ===", flush=True)
    p1, f1, l1 = launch_experiment('opt1', gpu_id=0, log_dir=log_dir)
    p2, f2, l2 = launch_experiment('opt2', gpu_id=1, log_dir=log_dir)
    p_base, f_base, l_base = run_primary_fair_eval(log_dir=log_dir)

    rc_base = p_base.wait()
    f_base.close()
    print(f"[FINISHED] primary_eval rc={rc_base} ({time.time() - t0:.1f}s)", flush=True)
    if rc_base != 0:
        raise RuntimeError(f"primary_eval failed (rc={rc_base}), see {l_base}")

    # Wait until either GPU 0 (opt1) or GPU 1 (opt2) finishes, then immediately start Opt-3 on the freed GPU!
    p3, f3, l3 = None, None, None
    done_1, done_2 = False, False
    while not (done_1 and done_2):
        if not done_1 and p1.poll() is not None:
            done_1 = True
            f1.close()
            print(f"[FINISHED] opt1 rc={p1.returncode} ({time.time() - t0:.1f}s)", flush=True)
            if p1.returncode != 0:
                raise RuntimeError(f"opt1 failed (rc={p1.returncode}), see {l1}")
            if p3 is None:
                p3, f3, l3 = launch_experiment('opt3', gpu_id=0, log_dir=log_dir)
        if not done_2 and p2.poll() is not None:
            done_2 = True
            f2.close()
            print(f"[FINISHED] opt2 rc={p2.returncode} ({time.time() - t0:.1f}s)", flush=True)
            if p2.returncode != 0:
                raise RuntimeError(f"opt2 failed (rc={p2.returncode}), see {l2}")
            if p3 is None:
                p3, f3, l3 = launch_experiment('opt3', gpu_id=1, log_dir=log_dir)
        time.sleep(5)

    rc3 = p3.wait()
    f3.close()
    print(f"[FINISHED] opt3 rc={rc3} ({time.time() - t0:.1f}s)", flush=True)
    if rc3 != 0:
        raise RuntimeError(f"opt3 failed (rc={rc3}), see {l3}")

    print(f"\n=== ALL EXPERIMENTS COMPLETE ({time.time() - t0:.1f}s) — BUILDING 4-WAY COMPARISON ===", flush=True)
    build_comparison_report()


if __name__ == '__main__':
    main()
