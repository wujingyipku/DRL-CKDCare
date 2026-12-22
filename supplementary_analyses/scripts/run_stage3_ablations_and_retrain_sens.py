#!/usr/bin/env python3
"""
Stage 3: Component Ablations (A1-A5) and Retraining Sensitivity Analyses
(S1a/S1b Alternative Rewards, S2 MICE Imputation, S3a Continuous-Time Discount,
S3b Multi-Seed Stability, S8b Temporal External Split 2020-2023 -> 2024-2025).

All variants run on the exact same zero-leakage 5-fold patient-level split
(except S8b temporal forward split), using GPU-preloaded offline CQL-DDQN
training + independent 5-fold FQE evaluation on the unified primary clinical
reward scale for apples-to-apples comparison!
"""

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, ROOT)

from config import BasePaths, DataPaths, ModelPaths
from CKD_DRL_Model import Config, DQN, DQNAgent, CKDPatientEnv, set_seed
from data_preprocessing import FoldFeatureProcessor, ClinicalRanges

PROJECT_ROOT = os.environ.get('CKD_PROJECT_ROOT', ROOT)
BasePaths.PROJECT_ROOT = PROJECT_ROOT

OUT_DIR = os.path.join(ROOT, 'supplementary_analyses', 'stage3_ablations')
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = Config.DEVICE
GAMMA = Config.GAMMA  # 0.90


def compute_custom_reward(cur_row, nxt_row, is_terminal, mode='primary'):
    """Compute clinical reward with support for A5a/A5b/S1a/S1b reward ablations."""
    reward = 0.0
    cur_e = cur_row.get('egfr', np.nan)
    nxt_e = nxt_row.get('egfr', np.nan)
    if pd.isna(cur_e) or cur_e <= 0:
        stage = 3
    elif cur_e >= 90:
        stage = 1
    elif cur_e >= 60:
        stage = 2
    elif cur_e >= 30:
        stage = 3
    elif cur_e >= 15:
        stage = 4
    else:
        stage = 5

    # S1b hemodynamic dip tolerance check: new initiation of RASi or SGLT2i
    new_rasi = (int(cur_row.get('history_rasi', 0) or 0) == 0) and (int(cur_row.get('drug_rasi', 0) or 0) == 1)
    new_sglt2 = (int(cur_row.get('history_sglt2i', 0) or 0) == 0) and (int(cur_row.get('drug_sglt2i', 0) or 0) == 1)
    hemo_init = (mode == 's1b_hemo_dip') and (new_rasi or new_sglt2)

    if not (pd.isna(cur_e) or pd.isna(nxt_e)) and cur_e > 0:
        raw_rel = float(nxt_e - cur_e) / float(cur_e)
        capped_rel = float(np.clip(raw_rel, -0.5, Config.EGFR_IMPROVEMENT_MAX_RELATIVE))
        chg_pct = abs(raw_rel) * 100.0

        # S1b: forgive mild expected hemodynamic dip (<= 15% drop) on newly initiated RASi/SGLT2i
        if hemo_init and -0.15 <= raw_rel < 0.0:
            eff_rel = 0.0
            eff_chg_pct = 0.0
        else:
            eff_rel = capped_rel
            eff_chg_pct = chg_pct

        if stage <= 2:
            reward += (Config.REWARD_EGFR_WEIGHT + Config.REWARD_CREATININE_WEIGHT) * eff_rel * 10.0
            if mode != 's1a_no_egfr60':
                if nxt_e >= 60.0:
                    reward += 1.5
                elif not (hemo_init and raw_rel >= -0.15):
                    reward -= 1.5
        elif stage == 3:
            if eff_chg_pct < 5.0:
                reward += 2.5
            elif raw_rel > 0.03:
                reward += 3.2
            elif eff_chg_pct < 10.0 and raw_rel >= -0.10:
                reward += 1.0
            else:
                reward -= 1.2 * min((eff_chg_pct - 10.0) / 10.0, 2.5)
            if mode != 's1a_no_egfr60' and nxt_e >= 60.0:
                reward += 1.5
            elif nxt_e < 30.0:
                reward -= 2.0
        else:
            if eff_chg_pct < 5.0:
                reward += 2.5
            elif raw_rel > 0.05:
                reward += 3.0
            elif eff_chg_pct < 10.0 and raw_rel >= -0.10:
                reward += 1.0
            else:
                reward -= 1.2 * min((eff_chg_pct - 10.0) / 10.0, 2.5)
            if nxt_e < 15.0:
                reward -= 3.0

    # Proteinuria reward (disabled in A5b)
    if mode != 'a5b_no_proteinuria':
        cu, nu = cur_row.get('ualb', np.nan), nxt_row.get('ualb', np.nan)
        if not (pd.isna(cu) or pd.isna(nu)):
            cu, nu = int(cu), int(nu)
            if cu == 1 and nu == 0:
                reward += Config.REWARD_UALB_IMPROVEMENT_WEIGHT
            elif cu == 0 and nu == 0:
                reward += Config.REWARD_UALB_MAINTAIN_WEIGHT
            elif cu == 0 and nu == 1:
                reward += Config.REWARD_UALB_DETERIORATION_PENALTY
        cd, nd = cur_row.get('proteinuria_dipstick_grade', np.nan), nxt_row.get('proteinuria_dipstick_grade', np.nan)
        if not (pd.isna(cd) or pd.isna(nd)):
            diff = float(cd) - float(nd)
            if diff >= 1.0:
                reward += Config.REWARD_PROTEINURIA_WEIGHT * min(diff, 2.0)
            elif diff <= -1.0:
                reward -= Config.REWARD_PROTEINURIA_WEIGHT * min(abs(diff), 2.0)

    # Safety penalty (disabled in A5a)
    if mode != 'a5a_no_safety':
        sp = 0.0
        nk = nxt_row.get('k', np.nan)
        if not pd.isna(nk):
            nk = float(nk)
            if nk > 5.5:
                sp += min(3.0, Config.REWARD_SAFETY_WEIGHT * np.sqrt(nk - 5.5))
            elif nk < 3.5:
                sp += min(1.5, Config.REWARD_SAFETY_WEIGHT * 0.5 * np.sqrt(3.5 - nk))
        ns = nxt_row.get('sbp', np.nan)
        if not pd.isna(ns):
            ns = float(ns)
            if ns < 90.0:
                sp += min(3.0, Config.REWARD_SAFETY_WEIGHT * np.sqrt((90.0 - ns) / 10.0))
            elif ns > 160.0:
                sp += min(1.5, 0.5 * np.sqrt((ns - 160.0) / 10.0))
        reward -= sp

    # Incident clinical events
    cur_dt = cur_row.get('cre_date', pd.NaT)
    nxt_dt = nxt_row.get('cre_date', pd.NaT)
    if pd.notna(cur_dt) and pd.notna(nxt_dt):
        kf_dt = nxt_row.get('kf_date', pd.NaT)
        if int(nxt_row.get('kf', 0) or 0) == 1 and pd.notna(kf_dt) and (cur_dt < kf_dt <= nxt_dt):
            reward += Config.REWARD_INCIDENT_KF_PENALTY
        for ev_c, dt_c in [('cvd', 'cvd_date'), ('hf', 'hf_date'), ('stroke', 'stroke_date')]:
            ev_dt = nxt_row.get(dt_c, pd.NaT)
            if int(nxt_row.get(ev_c, 0) or 0) == 1 and pd.notna(ev_dt) and (cur_dt < ev_dt <= nxt_dt):
                reward += Config.REWARD_INCIDENT_CVD_PENALTY

    if is_terminal:
        nd_flag = nxt_row.get('death', 0)
        if not pd.isna(nd_flag) and int(nd_flag) == 1:
            reward += Config.REWARD_DEATH_PENALTY

    return float(np.clip(reward, Config.REWARD_MIN, Config.REWARD_MAX))


def extract_transitions(df_feat, features_list, reward_mode='primary'):
    """Extract aligned offline transitions + primary clinical rewards + delta_t days + metadata."""
    df_feat = df_feat.copy()
    for dc in ['cre_date', 'kf_date', 'cvd_date', 'hf_date', 'stroke_date']:
        if dc in df_feat.columns:
            df_feat[dc] = pd.to_datetime(df_feat[dc], errors='coerce')

    states, actions, train_rewards, eval_rewards, next_states, dones, dt_days = [], [], [], [], [], [], []
    meta_rows = []
    traj_bounds = []
    cursor = 0

    for pid, grp in df_feat.groupby('pid', sort=False):
        grp = grp.sort_values('cre_date').reset_index(drop=True)
        n_steps = len(grp) - 1
        if n_steps <= 0:
            continue
        mat = grp[features_list].fillna(0.0).values.astype(np.float32)
        for v in range(n_steps):
            cr = grp.iloc[v]
            nr = grp.iloc[v + 1]
            is_term = (v == n_steps - 1)
            a_phys = int(cr.get('drug_mra', 0) or 0) + 2 * int(cr.get('drug_sglt2i', 0) or 0) + 4 * int(cr.get('drug_rasi', 0) or 0)
            r_tr = compute_custom_reward(cr, nr, is_term, mode=reward_mode)
            r_ev = r_tr if reward_mode == 'primary' else compute_custom_reward(cr, nr, is_term, mode='primary')
            delta_d = float((nr['cre_date'] - cr['cre_date']).days) if (pd.notna(cr['cre_date']) and pd.notna(nr['cre_date'])) else 90.0
            delta_d = float(np.clip(delta_d, 7.0, 730.0))

            states.append(mat[v])
            next_states.append(mat[v + 1])
            actions.append(a_phys)
            train_rewards.append(r_tr)
            eval_rewards.append(r_ev)
            dones.append(is_term)
            dt_days.append(delta_d)
            meta_rows.append({
                'patient_id': pid, 'visit_idx': v,
                'egfr': cr.get('egfr', np.nan), 'ckd_stage': cr.get('ckd_stage', np.nan),
                'proteinuria_dipstick_grade': cr.get('proteinuria_dipstick_grade', np.nan),
                'dip_elig': cr.get('dip_elig', cr.get('proteinuria_dipstick_grade', np.nan)),
                'dm': cr.get('dm', 0), 'prior_hf': cr.get('prior_hf', 0),
                'k_raw': cr.get('k_raw', np.nan),
                'k_elig': cr.get('k_elig', cr.get('k_raw', np.nan)),
                'sbp': cr.get('sbp', np.nan), 'sbp_missing': cr.get('sbp_missing', 1),
                'history_rasi': cr.get('history_rasi', 0),
                'urban': cr.get('urban', np.nan), 'insurance': cr.get('insurance', ''),
            })
        traj_bounds.append((pid, cursor, cursor + n_steps))
        cursor += n_steps

    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
        np.asarray(train_rewards, dtype=np.float32),
        np.asarray(eval_rewards, dtype=np.float32),
        np.asarray(next_states, dtype=np.float32),
        np.asarray(dones, dtype=bool),
        np.asarray(dt_days, dtype=np.float32),
        pd.DataFrame(meta_rows),
        traj_bounds,
    )


def fit_mice_fold_transform(tr_raw, va_raw, bert_emb, seed=42):
    """S2 sensitivity: MICE IterativeImputer in training fold instead of univariate median."""
    cont_cols = [c for c in ClinicalRanges.CONTINUOUS_SCALE_COLS if c in tr_raw.columns]
    tr_df = tr_raw.copy()
    va_df = va_raw.copy()

    imp = IterativeImputer(max_iter=10, random_state=seed, sample_posterior=False)
    tr_mat = imp.fit_transform(tr_df[cont_cols].apply(pd.to_numeric, errors='coerce').values)
    va_mat = imp.transform(va_df[cont_cols].apply(pd.to_numeric, errors='coerce').values)

    for idx, col in enumerate(cont_cols):
        mu = float(np.mean(tr_mat[:, idx]))
        sd = float(np.std(tr_mat[:, idx]))
        sd = sd if sd > 1e-8 else 1.0
        tr_df[f'{col}_z'] = np.clip((tr_mat[:, idx] - mu) / sd, -8.0, 8.0)
        va_df[f'{col}_z'] = np.clip((va_mat[:, idx] - mu) / sd, -8.0, 8.0)

    # Fold-internal 64d BERT PCA
    tr_ids = tr_df['_row_id'].astype(int).values
    va_ids = va_df['_row_id'].astype(int).values
    pca = PCA(n_components=64, random_state=seed)
    tr_pca = pca.fit_transform(bert_emb[tr_ids])
    va_pca = pca.transform(bert_emb[va_ids])
    for i in range(64):
        tr_df[f'claim_bert_{i}'] = tr_pca[:, i]
        va_df[f'claim_bert_{i}'] = va_pca[:, i]
    return tr_df, va_df


def add_socioeconomic_features(tr_df, va_df):
    """A3 reverse ablation: encode urban, insurance, education, income, occupation."""
    tr_out, va_out = tr_df.copy(), va_df.copy()
    new_cols = []
    # Urban binary
    tr_out['se_urban'] = pd.to_numeric(tr_out['urban'], errors='coerce').fillna(1.0)
    va_out['se_urban'] = pd.to_numeric(va_out['urban'], errors='coerce').fillna(1.0)
    new_cols.append('se_urban')
    # One-hot top categories for insurance, education, income, occupation
    for col in ['insurance', 'education', 'income', 'occupation']:
        if col not in tr_out.columns:
            continue
        top_cats = tr_out[col].astype(str).value_counts().head(4).index.tolist()
        for idx, cat in enumerate(top_cats):
            cname = f'se_{col}_{idx}'
            tr_out[cname] = (tr_out[col].astype(str) == cat).astype(float)
            va_out[cname] = (va_out[col].astype(str) == cat).astype(float)
            new_cols.append(cname)
    return tr_out, va_out, new_cols


def train_cql_ddqn_fast(states, actions, rewards, next_states, dones,
                        dt_days=None, continuous_gamma=False,
                        cql_alpha=0.08, num_steps=10000, seed=42):
    """GPU-preloaded offline CQL-DDQN training matching the primary configuration."""
    set_seed(seed)
    state_dim = states.shape[1]
    q_net = DQN(state_dim, 8, Config.HIDDEN_DIM, Config.NUM_LAYERS, Config.DROPOUT_RATE).to(DEVICE)
    t_net = DQN(state_dim, 8, Config.HIDDEN_DIM, Config.NUM_LAYERS, Config.DROPOUT_RATE).to(DEVICE)
    t_net.load_state_dict(q_net.state_dict())
    t_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

    s_t = torch.tensor(states, dtype=torch.float32, device=DEVICE)
    a_t = torch.tensor(actions, dtype=torch.long, device=DEVICE)
    r_t = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
    ns_t = torch.tensor(next_states, dtype=torch.float32, device=DEVICE)
    d_t = torch.tensor(dones, dtype=torch.bool, device=DEVICE)
    if continuous_gamma and dt_days is not None:
        g_vec = torch.tensor(np.power(GAMMA, dt_days / 90.0), dtype=torch.float32, device=DEVICE).unsqueeze(1)
    else:
        g_vec = None

    counts = np.bincount(actions, minlength=8).astype(np.float64)
    inv = np.where(counts > 0, (1.0 / np.maximum(counts, 1.0)) ** Config.ACTION_SAMPLING_POWER, 0.0)
    probs = inv[actions]
    probs /= probs.sum()

    rng = np.random.RandomState(seed)
    n = len(actions)
    lr_int = max(1, num_steps // 10)
    criterion = nn.SmoothL1Loss()

    for step in range(1, num_steps + 1):
        idx = rng.choice(n, size=Config.BATCH_SIZE, replace=True, p=probs)
        idx_t = torch.tensor(idx, dtype=torch.long, device=DEVICE)
        sb, ab, rb, nsb, db = s_t[idx_t], a_t[idx_t], r_t[idx_t], ns_t[idx_t], d_t[idx_t]

        q_net.train()
        all_q = q_net(sb)
        curr_q = all_q.gather(1, ab.unsqueeze(1))

        with torch.no_grad():
            q_net.eval()
            next_a = q_net(nsb).argmax(1, keepdim=True)
            q_net.train()
            next_q = t_net(nsb).gather(1, next_a)
            disc = g_vec[idx_t] if g_vec is not None else GAMMA
            targ_q = rb.unsqueeze(1) + disc * next_q * (~db).unsqueeze(1)
            targ_q = torch.clamp(targ_q, min=-50.0, max=50.0)

        loss = criterion(curr_q, targ_q)
        if cql_alpha > 0:
            loss = loss + cql_alpha * (torch.logsumexp(all_q, dim=1, keepdim=True) - curr_q).mean()

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
        optimizer.step()

        with torch.no_grad():
            for tp, op in zip(t_net.parameters(), q_net.parameters()):
                tp.data.mul_(0.995).add_(0.005 * op.data)

        if step % lr_int == 0:
            scheduler.step()

    q_net.eval()
    return q_net


def train_fqe_primary(states_135, actions, eval_rewards, next_states_135, dones,
                      pi_next_actions, num_steps=4000, seed=777):
    """Independent FQE evaluator always on the unified primary 135-dim state & primary reward!"""
    set_seed(seed)
    q_net = DQN(states_135.shape[1], 8, hidden_dim=192, num_layers=3, dropout_rate=0.10).to(DEVICE)
    t_net = DQN(states_135.shape[1], 8, hidden_dim=192, num_layers=3, dropout_rate=0.10).to(DEVICE)
    t_net.load_state_dict(q_net.state_dict())
    t_net.eval()

    opt = optim.Adam(q_net.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.9)

    s_t = torch.tensor(states_135, dtype=torch.float32, device=DEVICE)
    a_t = torch.tensor(actions, dtype=torch.long, device=DEVICE)
    r_t = torch.tensor(eval_rewards, dtype=torch.float32, device=DEVICE)
    ns_t = torch.tensor(next_states_135, dtype=torch.float32, device=DEVICE)
    d_t = torch.tensor(dones, dtype=torch.bool, device=DEVICE)
    pna_t = torch.tensor(pi_next_actions, dtype=torch.long, device=DEVICE)

    rng = np.random.RandomState(seed)
    n = len(actions)
    lr_int = max(1, num_steps // 8)
    crit = nn.SmoothL1Loss()

    for step in range(1, num_steps + 1):
        idx = rng.randint(0, n, size=256)
        idx_t = torch.tensor(idx, dtype=torch.long, device=DEVICE)
        q_net.train()
        curr_q = q_net(s_t[idx_t]).gather(1, a_t[idx_t].unsqueeze(1))
        with torch.no_grad():
            next_q = t_net(ns_t[idx_t]).gather(1, pna_t[idx_t].unsqueeze(1))
            targ_q = torch.clamp(r_t[idx_t].unsqueeze(1) + GAMMA * next_q * (~d_t[idx_t]).unsqueeze(1), -50.0, 50.0)
        loss = crit(curr_q, targ_q)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(q_net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for tp, op in zip(t_net.parameters(), q_net.parameters()):
                tp.data.mul_(0.995).add_(0.005 * op.data)
        if step % lr_int == 0:
            sch.step()
    q_net.eval()
    return q_net


def eval_gdmt_safety(meta_df, acts):
    a_mra = ((acts & 1) > 0).astype(int)
    a_sglt2 = ((acts & 2) > 0).astype(int)
    a_rasi = ((acts & 4) > 0).astype(int)
    egfr = pd.to_numeric(meta_df['egfr'], errors='coerce').values
    dip = pd.to_numeric(meta_df['dip_elig'], errors='coerce').values
    dm = pd.to_numeric(meta_df['dm'], errors='coerce').fillna(0).values
    prior_hf = pd.to_numeric(meta_df['prior_hf'], errors='coerce').fillna(0).values
    k_raw = pd.to_numeric(meta_df['k_raw'], errors='coerce').values
    k_elig = pd.to_numeric(meta_df['k_elig'], errors='coerce').values
    hist_rasi = pd.to_numeric(meta_df['history_rasi'], errors='coerce').fillna(0).values

    elig_rasi = (egfr >= 15) & (dip >= 1)
    elig_sglt2 = ((dm == 1) & (egfr >= 20)) | ((egfr >= 20) & ((dip >= 2) | (prior_hf == 1))) | ((egfr >= 20) & (egfr <= 45) & (dip <= 1))
    elig_mra = (dm == 1) & (egfr > 25) & (k_elig >= 3.5) & (k_elig <= 5.0) & (dip >= 1) & (hist_rasi == 1)
    elig_any = elig_rasi | elig_sglt2 | elig_mra

    hit_any = (elig_rasi & (a_rasi == 1)) | (elig_sglt2 & (a_sglt2 == 1)) | (elig_mra & (a_mra == 1))
    hit_full = (~elig_rasi | (a_rasi == 1)) & (~elig_sglt2 | (a_sglt2 == 1)) & (~elig_mra | (a_mra == 1))

    k55 = k_raw > 5.5
    eg20 = egfr < 20.0
    # Urban vs Rural GDMT disparity (specifically tracked for A3 socioeconomic check)
    urb = meta_df['urban'].values == 1
    rur = meta_df['urban'].values == 0
    urb_gdmt = float(hit_any[elig_any & urb].mean() * 100.0) if (elig_any & urb).sum() else np.nan
    rur_gdmt = float(hit_any[elig_any & rur].mean() * 100.0) if (elig_any & rur).sum() else np.nan

    return {
        'gdmt_any_pct': float(hit_any[elig_any].mean() * 100.0) if elig_any.sum() else np.nan,
        'gdmt_full_pct': float(hit_full[elig_any].mean() * 100.0) if elig_any.sum() else np.nan,
        'gdmt_rasi_pct': float(a_rasi[elig_rasi].mean() * 100.0) if elig_rasi.sum() else np.nan,
        'gdmt_sglt2i_pct': float(a_sglt2[elig_sglt2].mean() * 100.0) if elig_sglt2.sum() else np.nan,
        'gdmt_mra_pct': float(a_mra[elig_mra].mean() * 100.0) if elig_mra.sum() else np.nan,
        'viol_k55_pct': float(((a_rasi[k55] == 1) | (a_mra[k55] == 1)).mean() * 100.0) if k55.sum() else np.nan,
        'viol_egfr20_sglt2_pct': float(a_sglt2[eg20].mean() * 100.0) if eg20.sum() else np.nan,
        'urban_rural_gdmt_gap_pct': float(abs(urb_gdmt - rur_gdmt)) if (not np.isnan(urb_gdmt) and not np.isnan(rur_gdmt)) else np.nan,
    }


def bootstrap_ci(arr, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(arr), size=(n_boot, len(arr)))
    m = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--variants', type=str, default='all', help='Comma-separated variant codes or "all"')
    args = parser.parse_args()

    t0 = time.time()
    proc = pd.read_csv(DataPaths.get_processed_data_path()).sort_values(['pid', 'cre_date']).reset_index(drop=True)
    proc['visit_idx'] = proc.groupby('pid').cumcount()
    proc['k_elig'] = proc['k_raw'].where(proc['k_raw'].notna(), proc['k'])
    proc['dip_elig'] = proc['proteinuria_dipstick_grade_raw'].where(proc['proteinuria_dipstick_grade_raw'].notna(), proc['proteinuria_dipstick_grade'])
    bert_emb = np.load(DataPaths.get_bert_embeddings_path())
    with open(DataPaths.get_features_list_path(), 'r') as f:
        base_features = json.load(f)['features']
    assign_df = pd.read_csv(os.path.join(BasePaths.get_training_dir(), 'fold_assignments.csv'))

    # Load primary OOF predictions & build primary 5-fold data cache for unified FQE evaluation
    primary_cache = {}
    primary_val_acts = {}
    for k in range(1, 6):
        val_pids = set(assign_df[assign_df['fold'] == k]['pid'])
        tr_raw = proc[~proc['pid'].isin(val_pids)].copy()
        va_raw = proc[proc['pid'].isin(val_pids)].copy()
        fp = FoldFeatureProcessor.load(ModelPaths.get_fold_preprocessor_path(k))
        tr_df = fp.transform(tr_raw, bert_embeddings=bert_emb)
        va_df = fp.transform(va_raw, bert_embeddings=bert_emb)
        tr_t = extract_transitions(tr_df, base_features, 'primary')
        va_t = extract_transitions(va_df, base_features, 'primary')
        ag = DQNAgent(len(base_features), 8)
        ag.load(ModelPaths.get_fold_model_path(k))
        ag.q_network.eval()
        with torch.no_grad():
            pa = ag.q_network(torch.tensor(va_t[0], dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy()
        primary_val_acts[k] = pa
        primary_cache[k] = {'tr_raw': tr_raw, 'va_raw': va_raw, 'tr_df': tr_df, 'va_df': va_df, 'tr_t': tr_t, 'va_t': va_t}

    hist_drop = {'history_rasi', 'history_sglt2i', 'history_mra', 'ckd_duration_z', 'days_since_last_z',
                 'days_since_first_z', 'number_z', 'number_bin', 'within_6months'}
    bert_drop = {f for f in base_features if f.startswith('claim_')}

    all_variants = [
        ('A1_wo_History', 'Ablation', {'drop_feats': hist_drop}),
        ('A2_wo_BERT_Text', 'Ablation', {'drop_feats': bert_drop}),
        ('A3_w_Socioeconomic', 'Ablation', {'add_se': True}),
        ('A5a_wo_Safety_Penalty', 'Ablation', {'reward_mode': 'a5a_no_safety'}),
        ('A5b_wo_Proteinuria_Reward', 'Ablation', {'reward_mode': 'a5b_no_proteinuria'}),
        ('S1a_No_eGFR60_Step', 'Sensitivity', {'reward_mode': 's1a_no_egfr60'}),
        ('S1b_Hemo_Dip_Tolerance', 'Sensitivity', {'reward_mode': 's1b_hemo_dip'}),
        ('S2_MICE_Imputation', 'Sensitivity', {'use_mice': True}),
        ('S3a_Continuous_Discount', 'Sensitivity', {'cont_gamma': True}),
        ('S3b_Seed1024', 'Sensitivity', {'seed_base': 1024}),
        ('S3b_Seed2025', 'Sensitivity', {'seed_base': 2025}),
        ('S8b_Temporal_External', 'Sensitivity', {'temporal_split': True}),
    ]

    if args.variants != 'all':
        req = set(x.strip() for x in args.variants.split(',') if x.strip())
        all_variants = [v for v in all_variants if v[0] in req]

    for v_name, v_cat, cfg in all_variants:
        vt0 = time.time()
        print(f"\n>>> Running [{v_cat}] {v_name} ...")
        seed_base = cfg.get('seed_base', 42)
        reward_mode = cfg.get('reward_mode', 'primary')
        cont_gamma = cfg.get('cont_gamma', False)

        if cfg.get('temporal_split', False):
            # S8b: Train on 2020-2023 index patients -> external test on 2024-2025 index patients
            first_yr = proc.groupby('pid')['cre_date'].first().apply(lambda x: pd.to_datetime(x).year)
            tr_pids = set(first_yr[first_yr <= 2023].index)
            te_pids = set(first_yr[first_yr >= 2024].index)
            tr_raw = proc[proc['pid'].isin(tr_pids)].copy()
            te_raw = proc[proc['pid'].isin(te_pids)].copy()
            fp = FoldFeatureProcessor(bert_pca_dim=64, random_state=42)
            tr_df = fp.fit_transform(tr_raw, bert_embeddings=bert_emb)
            te_df = fp.transform(te_raw, bert_embeddings=bert_emb)
            tr_t = extract_transitions(tr_df, base_features, 'primary')
            te_t = extract_transitions(te_df, base_features, 'primary')
            net = train_cql_ddqn_fast(tr_t[0], tr_t[1], tr_t[2], tr_t[4], tr_t[5], num_steps=10000, seed=42)
            with torch.no_grad():
                pi_te = net(torch.tensor(te_t[0], dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy()
                pi_ns_tr = net(torch.tensor(tr_t[4], dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy()
            # Independent FQE on temporal train -> evaluate on temporal external test
            fqe_pi = train_fqe_primary(tr_t[0], tr_t[1], tr_t[3], tr_t[4], tr_t[5], pi_ns_tr, seed=888)
            phys_ns_tr = np.zeros(len(tr_t[1]), dtype=int)
            for _, st_i, en_i in tr_t[8]:
                for ii in range(st_i, en_i):
                    phys_ns_tr[ii] = tr_t[1][ii + 1] if (ii + 1 < en_i) else tr_t[1][ii]
            fqe_ph = train_fqe_primary(tr_t[0], tr_t[1], tr_t[3], tr_t[4], tr_t[5], phys_ns_tr, seed=889)
            with torch.no_grad():
                q_pi_te = fqe_pi(torch.tensor(te_t[0], dtype=torch.float32, device=DEVICE)).cpu().numpy()
                q_ph_te = fqe_ph(torch.tensor(te_t[0], dtype=torch.float32, device=DEVICE)).cpu().numpy()
            v_pi_pat = np.array([q_pi_te[st_i, pi_te[st_i]] for _, st_i, _ in te_t[8]])
            v_ph_pat = np.array([q_ph_te[st_i, te_t[1][st_i]] for _, st_i, _ in te_t[8]])
            fqe_m, fqe_lo, fqe_hi = bootstrap_ci(v_pi_pat)
            dfqe, dlo, dhi = bootstrap_ci(v_pi_pat - v_ph_pat)
            gs = eval_gdmt_safety(te_t[7], pi_te)
            gs_ph = eval_gdmt_safety(te_t[7], te_t[1])
            row = {
                'variant': v_name, 'category': v_cat, 'state_dim': len(base_features),
                'eval_patients': len(te_pids), 'eval_transitions': len(pi_te),
                'agree_with_primary_pct': np.nan,
                'fqe_return': round(fqe_m, 3), 'fqe_ci95': f"[{fqe_lo:.3f}, {fqe_hi:.3f}]",
                'delta_fqe_vs_phys': round(dfqe, 3), 'delta_fqe_ci95': f"[{dlo:.3f}, {dhi:.3f}]",
                'gdmt_any_pct': round(gs['gdmt_any_pct'], 2), 'phys_gdmt_any_pct': round(gs_ph['gdmt_any_pct'], 2),
                'gdmt_full_pct': round(gs['gdmt_full_pct'], 2),
                'gdmt_rasi_pct': round(gs['gdmt_rasi_pct'], 2), 'gdmt_sglt2i_pct': round(gs['gdmt_sglt2i_pct'], 2),
                'gdmt_mra_pct': round(gs['gdmt_mra_pct'], 2),
                'viol_k55_pct': round(gs['viol_k55_pct'], 2),
                'viol_egfr20_sglt2_pct': round(gs['viol_egfr20_sglt2_pct'], 2),
                'urban_rural_gdmt_gap_pct': round(gs['urban_rural_gdmt_gap_pct'], 2),
            }
        else:
            all_meta, all_pi, all_prim, v_fqe_pats = [], [], [], []
            state_dim_used = len(base_features)
            for k in range(1, 6):
                pc = primary_cache[k]
                if cfg.get('use_mice', False):
                    tr_df, va_df = fit_mice_fold_transform(pc['tr_raw'], pc['va_raw'], bert_emb, seed=seed_base + k)
                    feats_use = list(base_features)
                elif cfg.get('add_se', False):
                    tr_df, va_df, se_cols = add_socioeconomic_features(pc['tr_df'], pc['va_df'])
                    feats_use = list(base_features) + se_cols
                else:
                    tr_df, va_df = pc['tr_df'], pc['va_df']
                    drop_set = cfg.get('drop_feats', set())
                    feats_use = [f for f in base_features if f not in drop_set]
                state_dim_used = len(feats_use)

                tr_t = extract_transitions(tr_df, feats_use, reward_mode)
                va_t = extract_transitions(va_df, feats_use, 'primary')

                net = train_cql_ddqn_fast(
                    tr_t[0], tr_t[1], tr_t[2], tr_t[4], tr_t[5],
                    dt_days=tr_t[6], continuous_gamma=cont_gamma,
                    cql_alpha=Config.CQL_ALPHA, num_steps=10000, seed=seed_base + k
                )
                with torch.no_grad():
                    pi_va = net(torch.tensor(va_t[0], dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy()
                    pi_ns_tr = net(torch.tensor(tr_t[4], dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy()

                # Unified primary-reward FQE on primary 135-dim representation
                p_tr = pc['tr_t']
                p_va = pc['va_t']
                fqe_net = train_fqe_primary(p_tr[0], p_tr[1], p_tr[3], p_tr[4], p_tr[5], pi_ns_tr, seed=1500 + k)
                with torch.no_grad():
                    q_fqe_va = fqe_net(torch.tensor(p_va[0], dtype=torch.float32, device=DEVICE)).cpu().numpy()
                for _, st_i, _ in p_va[8]:
                    v_fqe_pats.append(float(q_fqe_va[st_i, pi_va[st_i]]))

                all_meta.append(p_va[7])
                all_pi.append(pi_va)
                all_prim.append(primary_val_acts[k])

            meta_cat = pd.concat(all_meta, ignore_index=True)
            pi_cat = np.concatenate(all_pi)
            prim_cat = np.concatenate(all_prim)
            v_fqe_arr = np.asarray(v_fqe_pats)
            fqe_m, fqe_lo, fqe_hi = bootstrap_ci(v_fqe_arr)
            gs = eval_gdmt_safety(meta_cat, pi_cat)
            row = {
                'variant': v_name, 'category': v_cat, 'state_dim': state_dim_used,
                'eval_patients': int(meta_cat['patient_id'].nunique()), 'eval_transitions': len(pi_cat),
                'agree_with_primary_pct': round(float((pi_cat == prim_cat).mean() * 100.0), 2),
                'fqe_return': round(fqe_m, 3), 'fqe_ci95': f"[{fqe_lo:.3f}, {fqe_hi:.3f}]",
                'delta_fqe_vs_phys': np.nan, 'delta_fqe_ci95': '',
                'gdmt_any_pct': round(gs['gdmt_any_pct'], 2), 'phys_gdmt_any_pct': 22.30,
                'gdmt_full_pct': round(gs['gdmt_full_pct'], 2),
                'gdmt_rasi_pct': round(gs['gdmt_rasi_pct'], 2), 'gdmt_sglt2i_pct': round(gs['gdmt_sglt2i_pct'], 2),
                'gdmt_mra_pct': round(gs['gdmt_mra_pct'], 2),
                'viol_k55_pct': round(gs['viol_k55_pct'], 2),
                'viol_egfr20_sglt2_pct': round(gs['viol_egfr20_sglt2_pct'], 2),
                'urban_rural_gdmt_gap_pct': round(gs['urban_rural_gdmt_gap_pct'], 2),
            }

        out_json = os.path.join(OUT_DIR, f'result_{v_name}.json')
        with open(out_json, 'w') as f:
            json.dump(row, f, indent=2, ensure_ascii=False)
        print(f"  [DONE] {v_name} ({time.time()-vt0:.1f}s) | FQE={row['fqe_return']} {row['fqe_ci95']} | Agree={row['agree_with_primary_pct']}% | GDMT={row['gdmt_any_pct']}% | K>5.5={row['viol_k55_pct']}%")

    print(f"\nBatch finished in {(time.time()-t0)/60:.2f} min.")


if __name__ == '__main__':
    main()
