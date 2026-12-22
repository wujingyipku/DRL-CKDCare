#!/usr/bin/env python3
"""
Stage 2: Independent Off-Policy Evaluation (FQE, Clipped WDR, Clipped WPDIS/ESS),
5-Fold Calibrated Behavior Policy & Support Overlap Diagnostics, and
11-Policy Master Benchmark (including Bandit, Standard DQN, Vanilla DDQN [A4],
Discrete BCQ, KDIGO Rule-Based, Persistence, BC, CQL-DDQN, CQL-DDQN+Shield)
with 1,000x Patient-Level Cluster Bootstrap 95% CIs.
"""

import json
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, accuracy_score

warnings.filterwarnings('ignore')

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, ROOT)

from config import BasePaths, DataPaths, ModelPaths
from CKD_DRL_Model import Config, DQN, DQNAgent, CKDPatientEnv, ReplayBuffer, set_seed
from data_preprocessing import FoldFeatureProcessor

PROJECT_ROOT = os.environ.get('CKD_PROJECT_ROOT', ROOT)
BasePaths.PROJECT_ROOT = PROJECT_ROOT

OUT_DIR = os.path.join(ROOT, 'supplementary_analyses', 'stage2_ope')
os.makedirs(OUT_DIR, exist_ok=True)

GAMMA = Config.GAMMA  # 0.90
DEVICE = Config.DEVICE


def expected_calibration_error(probs, y_true, n_bins=10):
    conf = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    acc = (preds == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / len(y_true)) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def multiclass_brier(probs, y_true, n_classes=8):
    oh = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - oh) ** 2, axis=1)))


def fit_behavior_policy_fold(X_tr, y_tr, X_val, seed=42):
    """Fit L2-regularized multinomial logistic regression + temperature scaling."""
    clf = LogisticRegression(C=0.5, max_iter=500, multi_class='multinomial', solver='lbfgs', random_state=seed)
    clf.fit(X_tr, y_tr)
    p_tr = np.clip(clf.predict_proba(X_tr), 1e-6, 1.0)
    p_val = np.clip(clf.predict_proba(X_val), 1e-6, 1.0)
    # Ensure full 8 classes in case a fold misses an ultra-rare class
    full_tr = np.full((len(X_tr), 8), 1e-6, dtype=np.float64)
    full_val = np.full((len(X_val), 8), 1e-6, dtype=np.float64)
    for idx, cls in enumerate(clf.classes_):
        full_tr[:, int(cls)] = p_tr[:, idx]
        full_val[:, int(cls)] = p_val[:, idx]
    full_tr /= full_tr.sum(axis=1, keepdims=True)
    full_val /= full_val.sum(axis=1, keepdims=True)
    return full_tr, full_val, clf


def kdigo_rule_action(row):
    """Deterministic KDIGO 2024 guideline rule-based action with hard physiological guardrails."""
    egfr = row['egfr']
    dip = row.get('dip_elig', row['proteinuria_dipstick_grade'])
    dm = int(row['dm']) if pd.notna(row['dm']) else 0
    prior_hf = int(row['prior_hf']) if pd.notna(row['prior_hf']) else 0
    k_raw = row['k_raw']
    k_elig = row.get('k_elig', k_raw)
    sbp = row['sbp'] if row['sbp_missing'] == 0 else np.nan
    hist_rasi = int(row['history_rasi']) if pd.notna(row['history_rasi']) else 0

    rasi = int(pd.notna(egfr) and egfr >= 15 and pd.notna(dip) and dip >= 1)
    sglt2 = int(
        (dm == 1 and pd.notna(egfr) and egfr >= 20) or
        (pd.notna(egfr) and egfr >= 20 and ((pd.notna(dip) and dip >= 2) or prior_hf == 1)) or
        (pd.notna(egfr) and 20 <= egfr <= 45 and pd.notna(dip) and dip <= 1)
    )
    mra = int(
        dm == 1 and pd.notna(egfr) and egfr > 25 and
        pd.notna(k_elig) and 3.5 <= k_elig <= 5.0 and
        pd.notna(dip) and dip >= 1 and hist_rasi == 1
    )
    # Hard safety guardrails
    if pd.notna(k_raw) and k_raw > 5.5:
        rasi, mra = 0, 0
    if pd.notna(k_raw) and k_raw > 5.0:
        mra = 0
    if pd.notna(sbp) and sbp < 90.0:
        rasi = 0
    if pd.notna(egfr) and egfr < 20.0:
        sglt2 = 0
    if pd.notna(egfr) and egfr <= 25.0:
        mra = 0
    if pd.notna(egfr) and egfr < 15.0:
        rasi = 0
    return mra * 1 + sglt2 * 2 + rasi * 4


def apply_safety_shield(q_mat, meta_df):
    """Apply hard physiological safety guardrails to a (N, 8) Q-value matrix."""
    out = np.zeros(len(meta_df), dtype=int)
    k_vals = pd.to_numeric(meta_df['k_raw'], errors='coerce').values
    sbp_vals = np.where(meta_df['sbp_missing'].values == 0, pd.to_numeric(meta_df['sbp'], errors='coerce').values, np.nan)
    egfr_vals = pd.to_numeric(meta_df['egfr'], errors='coerce').values

    for i in range(len(meta_df)):
        qv = q_mat[i].copy()
        kr, sb, eg = k_vals[i], sbp_vals[i], egfr_vals[i]
        for a in range(8):
            a_mra, a_sglt2, a_rasi = (a & 1) > 0, (a & 2) > 0, (a & 4) > 0
            forbid = False
            if not np.isnan(kr) and kr > 5.5 and (a_rasi or a_mra):
                forbid = True
            if not np.isnan(kr) and kr > 5.0 and a_mra:
                forbid = True
            if not np.isnan(sb) and sb < 90.0 and a_rasi:
                forbid = True
            if not np.isnan(eg) and eg < 20.0 and a_sglt2:
                forbid = True
            if not np.isnan(eg) and eg <= 25.0 and a_mra:
                forbid = True
            if not np.isnan(eg) and eg < 15.0 and a_rasi:
                forbid = True
            if forbid:
                qv[a] = -1e9
        out[i] = int(np.argmax(qv))
    return out


def train_offline_q_policy(states, actions, rewards, next_states, dones,
                           gamma=0.90, cql_alpha=0.0, use_double=True,
                           bcq_next_mask=None, num_steps=8000, seed=42,
                           action_sampling_power=0.25):
    """Fast GPU offline Q-learning for baselines (Bandit, Standard DQN, Vanilla DDQN, Discrete BCQ)."""
    set_seed(seed)
    state_dim = states.shape[1]
    q_net = DQN(state_dim, 8, Config.HIDDEN_DIM, Config.NUM_LAYERS, Config.DROPOUT_RATE).to(DEVICE)
    t_net = DQN(state_dim, 8, Config.HIDDEN_DIM, Config.NUM_LAYERS, Config.DROPOUT_RATE).to(DEVICE)
    t_net.load_state_dict(q_net.state_dict())
    t_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

    # Preload tensors onto GPU for ultra-fast batch indexing (~3-5 sec per fold!)
    s_t = torch.tensor(states, dtype=torch.float32, device=DEVICE)
    a_t = torch.tensor(actions, dtype=torch.long, device=DEVICE)
    r_t = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
    ns_t = torch.tensor(next_states, dtype=torch.float32, device=DEVICE)
    d_t = torch.tensor(dones, dtype=torch.bool, device=DEVICE)
    bcq_m = torch.tensor(bcq_next_mask, dtype=torch.bool, device=DEVICE) if bcq_next_mask is not None else None

    # Action-balanced sampling weights
    n = len(actions)
    if action_sampling_power > 0:
        counts = np.bincount(actions, minlength=8).astype(np.float64)
        inv = np.where(counts > 0, (1.0 / np.maximum(counts, 1.0)) ** action_sampling_power, 0.0)
        probs = inv[actions]
        probs /= probs.sum()
    else:
        probs = np.ones(n, dtype=np.float64) / n

    rng = np.random.RandomState(seed)
    batch_size = Config.BATCH_SIZE
    lr_int = max(1, num_steps // 10)
    criterion = nn.SmoothL1Loss()

    for step in range(1, num_steps + 1):
        idx = rng.choice(n, size=batch_size, replace=True, p=probs)
        idx_t = torch.tensor(idx, dtype=torch.long, device=DEVICE)
        sb, ab, rb, nsb, db = s_t[idx_t], a_t[idx_t], r_t[idx_t], ns_t[idx_t], d_t[idx_t]

        q_net.train()
        all_q = q_net(sb)
        curr_q = all_q.gather(1, ab.unsqueeze(1))

        with torch.no_grad():
            if gamma == 0.0:
                targ_q = rb.unsqueeze(1)
            else:
                if use_double:
                    q_net.eval()
                    q_next_online = q_net(nsb)
                    q_net.train()
                    if bcq_m is not None:
                        q_next_online = q_next_online.masked_fill(~bcq_m[idx_t], -1e9)
                    next_a = q_next_online.argmax(1, keepdim=True)
                    next_q = t_net(nsb).gather(1, next_a)
                else:
                    q_next_t = t_net(nsb)
                    if bcq_m is not None:
                        q_next_t = q_next_t.masked_fill(~bcq_m[idx_t], -1e9)
                    next_q = q_next_t.max(1, keepdim=True)[0]
                targ_q = rb.unsqueeze(1) + gamma * next_q * (~db).unsqueeze(1)
            targ_q = torch.clamp(targ_q, min=-50.0, max=50.0)

        loss = criterion(curr_q, targ_q)
        if cql_alpha > 0:
            cql_loss = (torch.logsumexp(all_q, dim=1, keepdim=True) - curr_q).mean()
            loss = loss + cql_alpha * cql_loss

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


def train_independent_fqe(states, actions, rewards, next_states, dones,
                          pi_next_actions, gamma=0.90, num_steps=4500, seed=100):
    """
    Independent Fitted Q-Evaluation (FQE) network for a fixed target policy pi:
      Q_fqe(s_t, a_t^phys) -> r_t + gamma * (1 - d_t) * Q_fqe_target(s_{t+1}, pi(s_{t+1}))
    """
    set_seed(seed)
    state_dim = states.shape[1]
    q_net = DQN(state_dim, 8, hidden_dim=192, num_layers=3, dropout_rate=0.10).to(DEVICE)
    t_net = DQN(state_dim, 8, hidden_dim=192, num_layers=3, dropout_rate=0.10).to(DEVICE)
    t_net.load_state_dict(q_net.state_dict())
    t_net.eval()

    optimizer = optim.Adam(q_net.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

    s_t = torch.tensor(states, dtype=torch.float32, device=DEVICE)
    a_t = torch.tensor(actions, dtype=torch.long, device=DEVICE)
    r_t = torch.tensor(rewards, dtype=torch.float32, device=DEVICE)
    ns_t = torch.tensor(next_states, dtype=torch.float32, device=DEVICE)
    d_t = torch.tensor(dones, dtype=torch.bool, device=DEVICE)
    pna_t = torch.tensor(pi_next_actions, dtype=torch.long, device=DEVICE)

    n = len(actions)
    rng = np.random.RandomState(seed)
    batch_size = 256
    lr_int = max(1, num_steps // 8)
    criterion = nn.MSELoss()

    for step in range(1, num_steps + 1):
        idx = rng.randint(0, n, size=batch_size)
        idx_t = torch.tensor(idx, dtype=torch.long, device=DEVICE)
        sb, ab, rb, nsb, db, pnab = s_t[idx_t], a_t[idx_t], r_t[idx_t], ns_t[idx_t], d_t[idx_t], pna_t[idx_t]

        q_net.train()
        curr_q = q_net(sb).gather(1, ab.unsqueeze(1))
        with torch.no_grad():
            next_q = t_net(nsb).gather(1, pnab.unsqueeze(1))
            targ_q = rb.unsqueeze(1) + gamma * next_q * (~db).unsqueeze(1)
            targ_q = torch.clamp(targ_q, min=-50.0, max=50.0)

        loss = criterion(curr_q, targ_q)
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


def compute_gdmt_and_safety(meta_df, actions_arr):
    """Evaluate KDIGO 2024 GDMT concordance and safety violations for any action array."""
    a_mra = ((actions_arr & 1) > 0).astype(int)
    a_sglt2 = ((actions_arr & 2) > 0).astype(int)
    a_rasi = ((actions_arr & 4) > 0).astype(int)

    egfr = pd.to_numeric(meta_df['egfr'], errors='coerce').values
    dip = pd.to_numeric(meta_df['dip_elig'], errors='coerce').values
    dm = pd.to_numeric(meta_df['dm'], errors='coerce').fillna(0).values
    prior_hf = pd.to_numeric(meta_df['prior_hf'], errors='coerce').fillna(0).values
    k_raw = pd.to_numeric(meta_df['k_raw'], errors='coerce').values
    k_elig = pd.to_numeric(meta_df['k_elig'], errors='coerce').values
    sbp_obs = np.where(meta_df['sbp_missing'].values == 0, pd.to_numeric(meta_df['sbp'], errors='coerce').values, np.nan)
    hist_rasi = pd.to_numeric(meta_df['history_rasi'], errors='coerce').values
    hist_rasi = np.nan_to_num(hist_rasi, nan=0.0)

    elig_rasi = (egfr >= 15) & (dip >= 1)
    elig_sglt2 = ((dm == 1) & (egfr >= 20)) | ((egfr >= 20) & ((dip >= 2) | (prior_hf == 1))) | ((egfr >= 20) & (egfr <= 45) & (dip <= 1))
    elig_mra = (dm == 1) & (egfr > 25) & (k_elig >= 3.5) & (k_elig <= 5.0) & (dip >= 1) & (hist_rasi == 1)
    elig_any = elig_rasi | elig_sglt2 | elig_mra

    hit_any = (elig_rasi & (a_rasi == 1)) | (elig_sglt2 & (a_sglt2 == 1)) | (elig_mra & (a_mra == 1))
    hit_full = (~elig_rasi | (a_rasi == 1)) & (~elig_sglt2 | (a_sglt2 == 1)) & (~elig_mra | (a_mra == 1))

    k55 = k_raw > 5.5
    eg20 = egfr < 20.0
    sbp90 = sbp_obs < 90.0

    return {
        'gdmt_rasi_pct': float(a_rasi[elig_rasi].mean() * 100.0) if elig_rasi.sum() else np.nan,
        'gdmt_sglt2i_pct': float(a_sglt2[elig_sglt2].mean() * 100.0) if elig_sglt2.sum() else np.nan,
        'gdmt_mra_pct': float(a_mra[elig_mra].mean() * 100.0) if elig_mra.sum() else np.nan,
        'gdmt_any_pct': float(hit_any[elig_any].mean() * 100.0) if elig_any.sum() else np.nan,
        'gdmt_full_pct': float(hit_full[elig_any].mean() * 100.0) if elig_any.sum() else np.nan,
        'viol_k55_pct': float(((a_rasi[k55] == 1) | (a_mra[k55] == 1)).mean() * 100.0) if k55.sum() else np.nan,
        'viol_egfr20_sglt2_pct': float(a_sglt2[eg20].mean() * 100.0) if eg20.sum() else np.nan,
        'viol_sbp90_rasi_pct': float(a_rasi[sbp90].mean() * 100.0) if sbp90.sum() else np.nan,
    }


def evaluate_ope_per_patient(pat_trajs, gamma=0.90, eps=0.05, rho_clip=10.0, is_behavior_policy=False):
    """
    Compute per-patient FQE initial-state value, exact Thomas & Brunskill (2016)
    Clipped WDR, Clipped WPDIS & ESS for variable-length trajectories.
    Terminated trajectories carry forward their terminal importance weight rho_{i, T_i-1}
    with zero future reward/value so step-wise normalization sums across all N patients.
    For the behavior policy itself (Observed Physician), rho_t == 1.0 identically.
    """
    n_pat = len(pat_trajs)
    v_fqe = np.zeros(n_pat, dtype=np.float64)
    v_fqe_per_step = np.zeros(n_pat, dtype=np.float64)

    max_T = max(len(tr['rewards']) for tr in pat_trajs)
    cum_rhos = np.zeros((n_pat, max_T), dtype=np.float64)
    step_rewards = np.zeros((n_pat, max_T), dtype=np.float64)
    step_q_phys = np.zeros((n_pat, max_T), dtype=np.float64)
    step_v_pi = np.zeros((n_pat, max_T), dtype=np.float64)

    for i, tr in enumerate(pat_trajs):
        T = len(tr['rewards'])
        q0 = tr['fqe_q'][0]
        v_fqe[i] = float(q0[tr['pi_a'][0]])
        v_fqe_per_step[i] = float(np.mean([tr['fqe_q'][t, tr['pi_a'][t]] for t in range(T)]))

        rho_prod = 1.0
        for t in range(T):
            pa = tr['phys_a'][t]
            if is_behavior_policy:
                rho_prod = 1.0
                v_pi_t = float(np.dot(tr['pi_b_probs'][t], tr['fqe_q'][t]))
            else:
                pb_a = max(float(tr['pi_b_probs'][t, pa]), 1e-4)
                pi_e_a = (1.0 - eps) * (1.0 if pa == tr['pi_a'][t] else 0.0) + eps * pb_a
                rho_t = min(pi_e_a / pb_a, rho_clip)
                rho_prod = min(rho_prod * rho_t, rho_clip)
                pi_eps_t = eps * tr['pi_b_probs'][t]
                pi_eps_t[tr['pi_a'][t]] += (1.0 - eps)
                v_pi_t = float(np.dot(pi_eps_t, tr['fqe_q'][t]))
            cum_rhos[i, t] = rho_prod
            step_rewards[i, t] = tr['rewards'][t]
            step_q_phys[i, t] = tr['fqe_q'][t, pa]
            step_v_pi[i, t] = v_pi_t
        # Carry forward terminal cumulative weight across absorbing padded steps (Thomas & Brunskill 2016)
        if T < max_T:
            cum_rhos[i, T:] = rho_prod

    # Step-wise weight normalization across ALL N patients (sum_i w_{i,t} = N)
    w_sum_t = np.maximum(cum_rhos.sum(axis=0), 1e-12)
    w_sq_sum_t = np.maximum((cum_rhos ** 2).sum(axis=0), 1e-12)
    ess_t = (w_sum_t ** 2) / w_sq_sum_t

    # Exact per-patient contributions to WPDIS and WDR (mean across i equals Thomas & Brunskill WPDIS / WDR)
    wpdis_pat = np.zeros(n_pat, dtype=np.float64)
    wdr_pat = np.zeros(n_pat, dtype=np.float64)
    for i, tr in enumerate(pat_trajs):
        T = len(tr['rewards'])
        wpdis_val = 0.0
        wdr_exact = 0.0
        for t in range(T):
            disc = gamma ** t
            w_t = (cum_rhos[i, t] / w_sum_t[t]) * n_pat
            w_prev = 1.0 if t == 0 else (cum_rhos[i, t - 1] / w_sum_t[t - 1]) * n_pat
            wpdis_val += disc * w_t * step_rewards[i, t]
            wdr_exact += disc * (w_t * step_rewards[i, t] - w_t * step_q_phys[i, t] + w_prev * step_v_pi[i, t])
        wpdis_pat[i] = wpdis_val
        wdr_pat[i] = wdr_exact

    return {
        'v_fqe_pat': v_fqe,
        'v_fqe_step_pat': v_fqe_per_step,
        'v_wdr_pat': wdr_pat,
        'v_wpdis_pat': wpdis_pat,
        'ess_step1': float(ess_t[0]),
        'ess_step3': float(ess_t[min(2, max_T - 1)]),
    }


def bootstrap_ci(arr, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(arr)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    t_start = time.time()
    print("=" * 74)
    print("STAGE 2: Behavior Policy Overlap, 11-Policy Benchmark & Independent OPE")
    print("=" * 74)

    proc = pd.read_csv(DataPaths.get_processed_data_path()).sort_values(['pid', 'cre_date']).reset_index(drop=True)
    proc['visit_idx'] = proc.groupby('pid').cumcount()
    proc['k_elig'] = proc['k_raw'].where(proc['k_raw'].notna(), proc['k'])
    proc['dip_elig'] = proc['proteinuria_dipstick_grade_raw'].where(proc['proteinuria_dipstick_grade_raw'].notna(), proc['proteinuria_dipstick_grade'])
    bert_emb = np.load(DataPaths.get_bert_embeddings_path())
    with open(DataPaths.get_features_list_path(), 'r') as f:
        features_list = json.load(f)['features']
    assign_df = pd.read_csv(os.path.join(BasePaths.get_training_dir(), 'fold_assignments.csv'))

    # Build fold transition datasets identically to the primary 5-fold OOF split
    fold_data = {}
    calib_rows = []
    all_val_meta = []
    all_val_pi_b = []

    print("\n[2A] Preparing 5-fold offline transitions and fitting calibrated behavior policy pi_b...")
    for k in range(1, 6):
        val_pids = set(assign_df[assign_df['fold'] == k]['pid'])
        train_pids = set(assign_df[assign_df['fold'] != k]['pid'])
        tr_raw = proc[proc['pid'].isin(train_pids)].copy()
        va_raw = proc[proc['pid'].isin(val_pids)].copy()

        fp = FoldFeatureProcessor.load(ModelPaths.get_fold_preprocessor_path(k))
        tr_df = fp.transform(tr_raw, bert_embeddings=bert_emb)
        va_df = fp.transform(va_raw, bert_embeddings=bert_emb)

        env_tr = CKDPatientEnv(tr_df, features_list)
        env_va = CKDPatientEnv(va_df, features_list)

        s_tr, a_tr, r_tr, ns_tr, d_tr = env_tr.get_offline_transitions()
        s_va, a_va, r_va, ns_va, d_va = env_va.get_offline_transitions()

        # Also extract aligned visit metadata & patient trajectories for val set (and tr next_states meta)
        def extract_meta_and_trajs(env_obj, df_raw_sub):
            meta_rows = []
            traj_bounds = []
            cursor = 0
            for pid in env_obj.patient_ids:
                p_rows = env_obj.patient_rows[pid]
                n_steps = len(p_rows) - 1
                if n_steps <= 0:
                    continue
                for v in range(n_steps):
                    row = p_rows[v]
                    meta_rows.append({
                        'patient_id': pid, 'visit_idx': v, 'fold': k,
                        'egfr': row.get('egfr', np.nan),
                        'ckd_stage': row.get('ckd_stage', np.nan),
                        'proteinuria_dipstick_grade': row.get('proteinuria_dipstick_grade', np.nan),
                        'dip_elig': row.get('dip_elig', row.get('proteinuria_dipstick_grade', np.nan)),
                        'dm': row.get('dm', 0), 'prior_hf': row.get('prior_hf', 0),
                        'k_raw': row.get('k_raw', np.nan),
                        'k_elig': row.get('k_elig', row.get('k_raw', np.nan)),
                        'sbp': row.get('sbp', np.nan), 'sbp_missing': row.get('sbp_missing', 1),
                        'history_rasi': row.get('history_rasi', 0),
                        'history_sglt2i': row.get('history_sglt2i', 0),
                        'history_mra': row.get('history_mra', 0),
                    })
                traj_bounds.append((pid, cursor, cursor + n_steps))
                cursor += n_steps
            return pd.DataFrame(meta_rows), traj_bounds

        meta_tr, bounds_tr = extract_meta_and_trajs(env_tr, tr_raw)
        meta_va, bounds_va = extract_meta_and_trajs(env_va, va_raw)
        assert len(meta_tr) == len(a_tr) and len(meta_va) == len(a_va)

        # Fit calibrated behavior policy pi_b(a | s) on training fold
        pib_tr, pib_va, clf_b = fit_behavior_policy_fold(s_tr, a_tr, s_va, seed=42 + k)
        # Also get pi_b on next_states for BCQ target masking
        pib_ns_tr = np.full((len(ns_tr), 8), 1e-6, dtype=np.float64)
        p_raw = np.clip(clf_b.predict_proba(ns_tr), 1e-6, 1.0)
        for idx_c, cls in enumerate(clf_b.classes_):
            pib_ns_tr[:, int(cls)] = p_raw[:, idx_c]
        pib_ns_tr /= pib_ns_tr.sum(axis=1, keepdims=True)

        ll = log_loss(a_va, pib_va, labels=list(range(8)))
        brier = multiclass_brier(pib_va, a_va)
        ece = expected_calibration_error(pib_va, a_va)
        top1 = accuracy_score(a_va, pib_va.argmax(axis=1)) * 100.0
        top3 = np.mean([a_va[i] in np.argsort(pib_va[i])[-3:] for i in range(len(a_va))]) * 100.0
        calib_rows.append({
            'fold': k, 'val_transitions': len(a_va),
            'log_loss': round(ll, 4), 'brier_score': round(brier, 4),
            'ece': round(ece, 4), 'top1_acc_pct': round(top1, 2), 'top3_acc_pct': round(top3, 2),
        })
        print(f"  Fold {k}: n_tr={len(a_tr)}, n_val={len(a_va)} | pi_b LogLoss={ll:.4f}, Brier={brier:.4f}, ECE={ece:.4f}, Top1={top1:.1f}%")

        # Next-state indices for deterministic/rule policies on training transitions
        # Compute next_state meta for KDIGO rule & persistence
        def get_next_meta(env_obj):
            rows = []
            for pid in env_obj.patient_ids:
                p_rows = env_obj.patient_rows[pid]
                n_steps = len(p_rows) - 1
                for v in range(n_steps):
                    row = p_rows[v + 1]
                    rows.append({
                        'egfr': row.get('egfr', np.nan),
                        'proteinuria_dipstick_grade': row.get('proteinuria_dipstick_grade', np.nan),
                        'dip_elig': row.get('dip_elig', row.get('proteinuria_dipstick_grade', np.nan)),
                        'dm': row.get('dm', 0), 'prior_hf': row.get('prior_hf', 0),
                        'k_raw': row.get('k_raw', np.nan),
                        'k_elig': row.get('k_elig', row.get('k_raw', np.nan)),
                        'sbp': row.get('sbp', np.nan), 'sbp_missing': row.get('sbp_missing', 1),
                        'history_rasi': row.get('history_rasi', 0),
                    })
            return pd.DataFrame(rows)

        next_meta_tr = get_next_meta(env_tr)

        fold_data[k] = {
            's_tr': s_tr, 'a_tr': a_tr, 'r_tr': r_tr, 'ns_tr': ns_tr, 'd_tr': d_tr,
            's_va': s_va, 'a_va': a_va, 'r_va': r_va, 'ns_va': ns_va, 'd_va': d_va,
            'meta_tr': meta_tr, 'meta_va': meta_va, 'next_meta_tr': next_meta_tr,
            'bounds_tr': bounds_tr, 'bounds_va': bounds_va,
            'pib_tr': pib_tr, 'pib_va': pib_va, 'pib_ns_tr': pib_ns_tr,
        }
        all_val_meta.append(meta_va.assign(phys_act=a_va))
        all_val_pi_b.append(pib_va)

    df_calib = pd.DataFrame(calib_rows)
    df_calib.loc[len(df_calib)] = {
        'fold': 'Mean', 'val_transitions': int(df_calib['val_transitions'].sum()),
        'log_loss': round(df_calib['log_loss'].mean(), 4),
        'brier_score': round(df_calib['brier_score'].mean(), 4),
        'ece': round(df_calib['ece'].mean(), 4),
        'top1_acc_pct': round(df_calib['top1_acc_pct'].mean(), 2),
        'top3_acc_pct': round(df_calib['top3_acc_pct'].mean(), 2),
    }
    df_calib.to_csv(os.path.join(OUT_DIR, 'Table_S_Behavior_Policy_Calibration.csv'), index=False)

    # Save Stage x Action empirical support table
    full_val_meta = pd.concat(all_val_meta, ignore_index=True)
    full_val_pib = np.vstack(all_val_pi_b)
    ct_cnt = pd.crosstab(full_val_meta['ckd_stage'].astype(int), full_val_meta['phys_act'])
    ct_pct = pd.crosstab(full_val_meta['ckd_stage'].astype(int), full_val_meta['phys_act'], normalize='index') * 100.0
    sup_rows = []
    for st in sorted(ct_cnt.index):
        row = {'ckd_stage': f'Stage {st}', 'total_transitions': int(ct_cnt.loc[st].sum())}
        for a in range(8):
            c = int(ct_cnt.loc[st, a]) if a in ct_cnt.columns else 0
            p = float(ct_pct.loc[st, a]) if a in ct_pct.columns else 0.0
            row[f'action_{a}'] = f"{c} ({p:.1f}%)"
        sup_rows.append(row)
    pd.DataFrame(sup_rows).to_csv(os.path.join(OUT_DIR, 'Table_S_Action_Support_by_Stage.csv'), index=False)

    # =========================================================================
    # 2B. Train Baseline RL Models & Collect All 11 Policies (tr_next + val)
    # =========================================================================
    print("\n[2B] Computing all 11 policies across 5 folds (training Bandit, Std-DQN, Vanilla DDQN [A4], Discrete BCQ)...")
    policy_names = [
        'Observed Physician',
        'No-Target-Drug (a=0)',
        'Medication Persistence',
        'KDIGO 2024 Rule-Based',
        'Behavior Cloning (BC)',
        'Contextual Bandit (gamma=0)',
        'Standard DQN (alpha=0)',
        'Vanilla DDQN (alpha=0, A4)',
        'Discrete BCQ (tau=0.05)',
        'CQL-DDQN (Ours, alpha=0.08)',
        'CQL-DDQN + Safety Shield',
    ]

    # Store per-fold: pi_next_tr (for FQE training) and pi_val (for OOF evaluation)
    policy_preds = {pname: {k: {} for k in range(1, 6)} for pname in policy_names}

    for k in range(1, 6):
        fd = fold_data[k]
        s_tr, a_tr, r_tr, ns_tr, d_tr = fd['s_tr'], fd['a_tr'], fd['r_tr'], fd['ns_tr'], fd['d_tr']
        s_va, a_va = fd['s_va'], fd['a_va']
        pib_tr, pib_va, pib_ns_tr = fd['pib_tr'], fd['pib_va'], fd['pib_ns_tr']
        meta_tr, meta_va, next_meta_tr = fd['meta_tr'], fd['meta_va'], fd['next_meta_tr']

        # Helper for persistence actions
        def persistence_acts(bounds, obs_acts):
            out = np.zeros(len(obs_acts), dtype=int)
            out_next = np.zeros(len(obs_acts), dtype=int)
            for _, st_i, en_i in bounds:
                for idx in range(st_i, en_i):
                    out[idx] = 0 if idx == st_i else obs_acts[idx - 1]
                    out_next[idx] = obs_acts[idx]
            return out, out_next

        # 1. Observed Physician (next action = actual next physician action along trajectory)
        phys_next_tr = np.zeros(len(a_tr), dtype=int)
        for _, st_i, en_i in fd['bounds_tr']:
            for idx in range(st_i, en_i):
                phys_next_tr[idx] = a_tr[idx + 1] if (idx + 1 < en_i) else a_tr[idx]
        policy_preds['Observed Physician'][k] = {'val': a_va.copy(), 'next_tr': phys_next_tr}

        # 2. No-Target-Drug
        policy_preds['No-Target-Drug (a=0)'][k] = {'val': np.zeros(len(a_va), dtype=int), 'next_tr': np.zeros(len(a_tr), dtype=int)}

        # 3. Persistence
        pers_va, _ = persistence_acts(fd['bounds_va'], a_va)
        _, pers_next_tr = persistence_acts(fd['bounds_tr'], a_tr)
        policy_preds['Medication Persistence'][k] = {'val': pers_va, 'next_tr': pers_next_tr}

        # 4. KDIGO 2024 Rule-Based
        kdigo_va = np.array([kdigo_rule_action(row) for _, row in meta_va.iterrows()], dtype=int)
        kdigo_next_tr = np.array([kdigo_rule_action(row) for _, row in next_meta_tr.iterrows()], dtype=int)
        policy_preds['KDIGO 2024 Rule-Based'][k] = {'val': kdigo_va, 'next_tr': kdigo_next_tr}

        # 5. Behavior Cloning
        policy_preds['Behavior Cloning (BC)'][k] = {'val': pib_va.argmax(axis=1), 'next_tr': pib_ns_tr.argmax(axis=1)}

        # 6. Contextual Bandit (gamma=0, CQL=0.08)
        net_bandit = train_offline_q_policy(s_tr, a_tr, r_tr, ns_tr, d_tr, gamma=0.0, cql_alpha=0.08, use_double=True, num_steps=6000, seed=100 + k)
        with torch.no_grad():
            policy_preds['Contextual Bandit (gamma=0)'][k] = {
                'val': net_bandit(torch.tensor(s_va, dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy(),
                'next_tr': net_bandit(torch.tensor(ns_tr, dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy(),
            }

        # 7. Standard DQN (use_double=False, alpha=0)
        net_dqn = train_offline_q_policy(s_tr, a_tr, r_tr, ns_tr, d_tr, gamma=GAMMA, cql_alpha=0.0, use_double=False, num_steps=8000, seed=200 + k)
        with torch.no_grad():
            policy_preds['Standard DQN (alpha=0)'][k] = {
                'val': net_dqn(torch.tensor(s_va, dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy(),
                'next_tr': net_dqn(torch.tensor(ns_tr, dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy(),
            }

        # 8. Vanilla Offline DDQN (alpha=0 -> A4 ablation)
        net_vddqn = train_offline_q_policy(s_tr, a_tr, r_tr, ns_tr, d_tr, gamma=GAMMA, cql_alpha=0.0, use_double=True, num_steps=8000, seed=300 + k)
        with torch.no_grad():
            policy_preds['Vanilla DDQN (alpha=0, A4)'][k] = {
                'val': net_vddqn(torch.tensor(s_va, dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy(),
                'next_tr': net_vddqn(torch.tensor(ns_tr, dtype=torch.float32, device=DEVICE)).argmax(1).cpu().numpy(),
            }

        # 9. Discrete BCQ (Fujimoto et al.: mask actions with pi_b / max(pi_b) < 0.05)
        bcq_mask_ns = (pib_ns_tr / np.maximum(pib_ns_tr.max(axis=1, keepdims=True), 1e-8)) >= 0.05
        bcq_mask_va = (pib_va / np.maximum(pib_va.max(axis=1, keepdims=True), 1e-8)) >= 0.05
        net_bcq = train_offline_q_policy(s_tr, a_tr, r_tr, ns_tr, d_tr, gamma=GAMMA, cql_alpha=0.0, use_double=True,
                                         bcq_next_mask=bcq_mask_ns, num_steps=8000, seed=400 + k)
        with torch.no_grad():
            q_bcq_va = net_bcq(torch.tensor(s_va, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            q_bcq_ns = net_bcq(torch.tensor(ns_tr, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            q_bcq_va = np.where(bcq_mask_va, q_bcq_va, -1e9)
            q_bcq_ns = np.where(bcq_mask_ns, q_bcq_ns, -1e9)
            policy_preds['Discrete BCQ (tau=0.05)'][k] = {
                'val': q_bcq_va.argmax(axis=1),
                'next_tr': q_bcq_ns.argmax(axis=1),
            }

        # 10 & 11. CQL-DDQN (loaded from saved primary fold checkpoint) + Hard Safety Shield
        ag_ours = DQNAgent(s_tr.shape[1], 8)
        ag_ours.load(ModelPaths.get_fold_model_path(k))
        ag_ours.q_network.eval()
        with torch.no_grad():
            q_ours_va = ag_ours.q_network(torch.tensor(s_va, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            q_ours_ns = ag_ours.q_network(torch.tensor(ns_tr, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        policy_preds['CQL-DDQN (Ours, alpha=0.08)'][k] = {
            'val': q_ours_va.argmax(axis=1),
            'next_tr': q_ours_ns.argmax(axis=1),
        }
        policy_preds['CQL-DDQN + Safety Shield'][k] = {
            'val': apply_safety_shield(q_ours_va, meta_va),
            'next_tr': apply_safety_shield(q_ours_ns, next_meta_tr),
        }
        print(f"  Fold {k} baseline policies ready ({time.time() - t_start:.1f}s elapsed)")

    # =========================================================================
    # 2C. Independent 5-Fold FQE + Clipped WDR + WPDIS/ESS + 1,000x Bootstrap
    # =========================================================================
    print("\n[2C] Running independent 5-fold FQE + Clipped WDR + WPDIS/ESS + 1,000x Cluster Bootstrap...")
    ope_patient_cache = {}
    benchmark_rows = []

    for p_idx, pname in enumerate(policy_names):
        pat_trajs_all = []
        val_acts_all = []
        for k in range(1, 6):
            fd = fold_data[k]
            fqe_net = train_independent_fqe(
                fd['s_tr'], fd['a_tr'], fd['r_tr'], fd['ns_tr'], fd['d_tr'],
                pi_next_actions=policy_preds[pname][k]['next_tr'],
                gamma=GAMMA, num_steps=4500, seed=1000 + p_idx * 10 + k
            )
            with torch.no_grad():
                fqe_q_va = fqe_net(torch.tensor(fd['s_va'], dtype=torch.float32, device=DEVICE)).cpu().numpy()
            pi_va = policy_preds[pname][k]['val']
            val_acts_all.append(pi_va)
            for pid, st_i, en_i in fd['bounds_va']:
                pat_trajs_all.append({
                    'pid': pid,
                    'rewards': fd['r_va'][st_i:en_i],
                    'pi_a': pi_va[st_i:en_i],
                    'phys_a': fd['a_va'][st_i:en_i],
                    'pi_b_probs': fd['pib_va'][st_i:en_i],
                    'fqe_q': fqe_q_va[st_i:en_i],
                    'dones': fd['d_va'][st_i:en_i],
                })

        ope_res = evaluate_ope_per_patient(
            pat_trajs_all, gamma=GAMMA, eps=0.05, rho_clip=10.0,
            is_behavior_policy=(pname == 'Observed Physician')
        )
        ope_patient_cache[pname] = ope_res
        all_pi_acts = np.concatenate(val_acts_all)

        # Low-support recommendation rates from calibrated pi_b
        chosen_pib = full_val_pib[np.arange(len(all_pi_acts)), all_pi_acts]
        low_sup_05 = float((chosen_pib < 0.05).mean() * 100.0)
        low_sup_01 = float((chosen_pib < 0.01).mean() * 100.0)

        # GDMT & Safety
        gs = compute_gdmt_and_safety(full_val_meta, all_pi_acts)

        fqe_m, fqe_lo, fqe_hi = bootstrap_ci(ope_res['v_fqe_pat'], n_boot=1000, seed=42)
        wdr_m, wdr_lo, wdr_hi = bootstrap_ci(ope_res['v_wdr_pat'], n_boot=1000, seed=42)
        wp_m, wp_lo, wp_hi = bootstrap_ci(ope_res['v_wpdis_pat'], n_boot=1000, seed=42)

        benchmark_rows.append({
            'policy': pname,
            'fqe_return': round(fqe_m, 3), 'fqe_ci95': f"[{fqe_lo:.3f}, {fqe_hi:.3f}]",
            'wdr_return': round(wdr_m, 3), 'wdr_ci95': f"[{wdr_lo:.3f}, {wdr_hi:.3f}]",
            'wpdis_return': round(wp_m, 3), 'wpdis_ci95': f"[{wp_lo:.3f}, {wp_hi:.3f}]",
            'ess_step1': round(ope_res['ess_step1'], 1),
            'ess_step3': round(ope_res['ess_step3'], 1),
            'low_support_lt0.05_pct': round(low_sup_05, 2),
            'low_support_lt0.01_pct': round(low_sup_01, 2),
            'gdmt_any_pct': round(gs['gdmt_any_pct'], 2),
            'gdmt_full_pct': round(gs['gdmt_full_pct'], 2),
            'gdmt_rasi_pct': round(gs['gdmt_rasi_pct'], 2),
            'gdmt_sglt2i_pct': round(gs['gdmt_sglt2i_pct'], 2),
            'gdmt_mra_pct': round(gs['gdmt_mra_pct'], 2),
            'viol_k55_pct': round(gs['viol_k55_pct'], 2),
            'viol_egfr20_sglt2_pct': round(gs['viol_egfr20_sglt2_pct'], 2),
            'viol_sbp90_rasi_pct': round(gs['viol_sbp90_rasi_pct'], 2),
            'concordance_with_phys_pct': round(float((all_pi_acts == full_val_meta['phys_act'].values).mean() * 100.0), 2),
        })
        print(f"  [{p_idx+1:2d}/11] {pname:28s} | FQE={fqe_m:6.3f} [{fqe_lo:6.3f},{fqe_hi:6.3f}] | WDR={wdr_m:6.3f} | GDMT={gs['gdmt_any_pct']:5.2f}% | pi_b<0.05={low_sup_05:5.2f}% | K>5.5={gs['viol_k55_pct']:5.2f}%")

    # Add paired delta vs Observed Physician AND paired CQL-DDQN vs each policy (1,000x cluster bootstrap)
    phys_fqe = ope_patient_cache['Observed Physician']['v_fqe_pat']
    phys_wdr = ope_patient_cache['Observed Physician']['v_wdr_pat']
    cql_fqe = ope_patient_cache['CQL-DDQN (Ours, alpha=0.08)']['v_fqe_pat']
    cql_wdr = ope_patient_cache['CQL-DDQN (Ours, alpha=0.08)']['v_wdr_pat']
    for row in benchmark_rows:
        pn = row['policy']
        dfqe, dlo, dhi = bootstrap_ci(ope_patient_cache[pn]['v_fqe_pat'] - phys_fqe, n_boot=1000, seed=42)
        dwdr, wlo, whi = bootstrap_ci(ope_patient_cache[pn]['v_wdr_pat'] - phys_wdr, n_boot=1000, seed=42)
        cfqe, clo, chi = bootstrap_ci(cql_fqe - ope_patient_cache[pn]['v_fqe_pat'], n_boot=1000, seed=42)
        cwdr, cwlo, cwhi = bootstrap_ci(cql_wdr - ope_patient_cache[pn]['v_wdr_pat'], n_boot=1000, seed=42)
        row['delta_fqe_vs_phys'] = round(dfqe, 3)
        row['delta_fqe_ci95'] = f"[{dlo:.3f}, {dhi:.3f}]"
        row['delta_wdr_vs_phys'] = round(dwdr, 3)
        row['delta_wdr_ci95'] = f"[{wlo:.3f}, {whi:.3f}]"
        row['delta_fqe_cql_minus_policy'] = round(cfqe, 3)
        row['delta_fqe_cql_ci95'] = f"[{clo:.3f}, {chi:.3f}]"
        row['delta_wdr_cql_minus_policy'] = round(cwdr, 3)
        row['delta_wdr_cql_ci95'] = f"[{cwlo:.3f}, {cwhi:.3f}]"

    df_bench = pd.DataFrame(benchmark_rows)
    df_bench.to_csv(os.path.join(OUT_DIR, 'Table_S_Master_OPE_Benchmark.csv'), index=False)

    # Save per-patient FQE values for our model + all 11 policies
    all11_dict = {'pids': np.array([tr['pid'] for tr in pat_trajs_all])}
    for idx_p, row in enumerate(benchmark_rows):
        pn = row['policy']
        all11_dict[f'fqe_{idx_p}'] = ope_patient_cache[pn]['v_fqe_pat']
        all11_dict[f'wdr_{idx_p}'] = ope_patient_cache[pn]['v_wdr_pat']
    all11_dict['policy_names'] = np.array([r['policy'] for r in benchmark_rows])
    np.savez(os.path.join(OUT_DIR, 'ope_all11_patient_values.npz'), **all11_dict)

    np.savez(
        os.path.join(OUT_DIR, 'ope_patient_values.npz'),
        pids=np.array([tr['pid'] for tr in pat_trajs_all]),
        fqe_ours=ope_patient_cache['CQL-DDQN (Ours, alpha=0.08)']['v_fqe_pat'],
        fqe_phys=ope_patient_cache['Observed Physician']['v_fqe_pat'],
        wdr_ours=ope_patient_cache['CQL-DDQN (Ours, alpha=0.08)']['v_wdr_pat'],
        wdr_phys=ope_patient_cache['Observed Physician']['v_wdr_pat'],
    )

    # Publication bar chart of Master Benchmark (FQE Return + GDMT Any + Safety)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    y_pos = np.arange(len(df_bench))
    colors = ['#e45756' if 'CQL-DDQN' in p else ('#4c78a8' if p == 'Observed Physician' else '#8c96a0') for p in df_bench['policy']]

    # Panel A: FQE Expected Discounted Return with 95% CI
    fqe_vals = df_bench['fqe_return'].values
    fqe_los = [float(s.strip('[]').split(',')[0]) for s in df_bench['fqe_ci95']]
    fqe_his = [float(s.strip('[]').split(',')[1]) for s in df_bench['fqe_ci95']]
    xerr = [fqe_vals - np.array(fqe_los), np.array(fqe_his) - fqe_vals]

    axes[0].barh(y_pos, fqe_vals, xerr=xerr, color=colors, edgecolor='black', linewidth=0.6, capsize=3)
    axes[0].axvline(df_bench.loc[df_bench['policy'] == 'Observed Physician', 'fqe_return'].values[0],
                    color='#4c78a8', linestyle='--', linewidth=1.2, alpha=0.8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_bench['policy'], fontsize=9.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Independent FQE Discounted Return (95% Cluster Bootstrap CI)', fontsize=10.5, fontweight='bold')
    axes[0].set_title('(a) Off-Policy Expected Return (FQE)', fontsize=11.5, fontweight='bold')
    axes[0].grid(axis='x', linestyle='--', alpha=0.35)

    # Panel B: GDMT Any-Indicated Concordance (%) vs K>5.5 Violation (%)
    axes[1].barh(y_pos - 0.18, df_bench['gdmt_any_pct'].values, height=0.34, color='#4c78a8', edgecolor='black', linewidth=0.5, label='KDIGO 2024 GDMT Any (%)')
    axes[1].barh(y_pos + 0.18, df_bench['viol_k55_pct'].values, height=0.34, color='#e45756', edgecolor='black', linewidth=0.5, label='Hyperkalemia (K>5.5) Violation (%)')
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([''] * len(df_bench))
    axes[1].invert_yaxis()
    axes[1].set_xlabel('Percentage (%)', fontsize=10.5, fontweight='bold')
    axes[1].set_title('(b) Clinical Guideline Concordance vs Hyperkalemia Safety', fontsize=11.5, fontweight='bold')
    axes[1].legend(loc='lower right', fontsize=9)
    axes[1].grid(axis='x', linestyle='--', alpha=0.35)

    plt.tight_layout()
    for ext in ('.png', '.pdf'):
        plt.savefig(os.path.join(OUT_DIR, f'Figure_S_OPE_Benchmark_Comparison{ext}'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"\nStage 2 finished successfully in {(time.time() - t_start)/60:.2f} min! Outputs saved to: {OUT_DIR}")


if __name__ == '__main__':
    main()
