"""
Offline Conservative Double Deep Q-Network (CQL-DDQN) for dynamic CKD treatment recommendation.
Trains directly on observed longitudinal physician transitions (s_t, a_t^phys, r_t^clinical, s_{t+1}, done)
with a pure clinical outcome reward function and conservative Q-regularization.
"""

import json
import os
import random
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class Config:
    """Hyperparameters and clinical reward weights for offline CQL-DDQN."""
    STATE_DIM = None
    NUM_ACTIONS = 8  # Bitmask combinations: MRA(bit0), SGLT2i(bit1), RASi(bit2)

    HIDDEN_DIM = 256
    NUM_LAYERS = 3
    DROPOUT_RATE = 0.15

    BATCH_SIZE = 128
    LEARNING_RATE = 3e-4
    WEIGHT_DECAY = 1e-4
    GAMMA = 0.90
    TARGET_UPDATE_FREQ = 200
    TARGET_UPDATE_TAU = 0.005
    REPLAY_BUFFER_SIZE = 100000
    MIN_REPLAY_SIZE = 1000

    CQL_ALPHA = 0.08
    ACTION_SAMPLING_POWER = 0.25

    EPSILON_START = 1.0
    EPSILON_END = 0.05
    EPSILON_DECAY = 0.9995

    NUM_EPISODES = 10000

    REWARD_EGFR_WEIGHT = 0.5
    REWARD_CREATININE_WEIGHT = 0.3
    REWARD_PROTEINURIA_WEIGHT = 0.6
    REWARD_UALB_IMPROVEMENT_WEIGHT = 2.0
    REWARD_UALB_MAINTAIN_WEIGHT = 0.5
    REWARD_UALB_DETERIORATION_PENALTY = -1.5
    REWARD_SAFETY_WEIGHT = 1.5
    REWARD_STABILITY_WEIGHT = 0.2
    REWARD_COMPLIANCE_WEIGHT = 0.0
    REWARD_BASELINE = 0.0
    REWARD_DEATH_PENALTY = -16.0
    REWARD_INCIDENT_KF_PENALTY = -4.0
    REWARD_INCIDENT_CVD_PENALTY = -2.5
    REWARD_EGFR_STAGE34_STABLE_BONUS = 2.5
    REWARD_MAX = 10.0
    REWARD_MIN = -20.0
    TARGET_Q_MIN = -50.0
    TARGET_Q_MAX = 50.0

    EGFR_IMPROVEMENT_MAX_RELATIVE = 0.25
    EGFR_IMPROVEMENT_MAX_ABSOLUTE = 15.0

    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    SEED = 42


class DQN(nn.Module):
    """LayerNorm multilayer perceptron Q-network for tabular longitudinal EHR states."""
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256,
                 num_layers: int = 3, dropout_rate: float = 0.15):
        super().__init__()
        layers = []
        input_dim = state_dim
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate if i == 0 else dropout_rate * 0.5))
            input_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, action_dim))
        self.network = nn.Sequential(*layers)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.network(state)


class ReplayBuffer:
    """Offline transition replay buffer supporting uniform or action-frequency-smoothed sampling."""
    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)
        self._cached_arrays = None
        self._sample_probs = None

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
        self._cached_arrays = None

    def load_offline_dataset(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        next_states: np.ndarray,
        dones: np.ndarray,
        action_sampling_power: float = 0.0,
    ):
        """Preload full offline transition arrays for vectorized mini-batch sampling."""
        self.buffer.clear()
        self._cached_arrays = (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.bool_),
        )
        n = len(actions)
        if action_sampling_power > 0 and n > 0:
            counts = np.bincount(actions, minlength=Config.NUM_ACTIONS).astype(np.float64)
            counts = np.maximum(counts, 1.0)
            weights = np.power(1.0 / counts[actions], float(action_sampling_power))
            self._sample_probs = weights / weights.sum()
        else:
            self._sample_probs = None

    def sample(self, batch_size: int):
        if self._cached_arrays is not None:
            states, actions, rewards, next_states, dones = self._cached_arrays
            n = len(actions)
            if self._sample_probs is not None:
                idx = np.random.choice(n, size=batch_size, replace=True, p=self._sample_probs)
            else:
                idx = np.random.randint(0, n, size=batch_size)
            return (
                torch.from_numpy(states[idx]),
                torch.from_numpy(actions[idx]),
                torch.from_numpy(rewards[idx]),
                torch.from_numpy(next_states[idx]),
                torch.from_numpy(dones[idx]),
            )

        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.BoolTensor(dones),
        )

    def __len__(self):
        if self._cached_arrays is not None:
            return len(self._cached_arrays[1])
        return len(self.buffer)


class CKDPatientEnv:
    """Offline longitudinal CKD environment pre-grouped by patient trajectory."""

    def __init__(self, data_df: pd.DataFrame, features_list: List[str] = None):
        self.data_df = data_df.copy()
        if 'cre_date' in self.data_df.columns:
            self.data_df['cre_date'] = pd.to_datetime(self.data_df['cre_date'], errors='coerce')
        for dcol in ['death_date', 'kf_date', 'cvd_date', 'hf_date', 'stroke_date']:
            if dcol in self.data_df.columns:
                self.data_df[dcol] = pd.to_datetime(self.data_df[dcol], errors='coerce')

        self.data_df = self.data_df.sort_values(['pid', 'cre_date']).reset_index(drop=True)

        # Strictly exclude action, future-outcome, identifier, and date columns from state space
        exclude_cols = {
            'pid', 'cre_date', 'ckd_date', 'death_date', 'birthdate',
            'kf_date', 'kf_date_kf1', 'cvd_date', 'hf_date', 'stroke_date',
            'address', 'addressid', 'name', 'claim', '_row_id',
            'drug_mra', 'drug_sglt2i', 'drug_rasi', 'drug_glp1ra',
            'drug_mra_0', 'drug_mra_1', 'drug_sglt2i_0', 'drug_sglt2i_1', 'drug_rasi_0', 'drug_rasi_1',
            'death', 'after_death', 'cvd', 'kf', 'hf', 'stroke',
            'cvd_0', 'cvd_1', 'kf_0', 'kf_1', 'hf_0', 'hf_1', 'stroke_0', 'stroke_1',
            'bun', 'bun_z', 'bun_norm', 'k_raw', 'proteinuria_dipstick_grade_raw',
        }
        if features_list is not None:
            self.state_features = [f for f in features_list if f in self.data_df.columns and f not in exclude_cols]
        else:
            numeric_cols = self.data_df.select_dtypes(include=[np.number]).columns.tolist()
            self.state_features = [f for f in numeric_cols if f not in exclude_cols]

        self.state_dim = len(self.state_features)

        # Pre-extract vectorized state matrix and observed physician actions
        state_mat = self.data_df[self.state_features].apply(pd.to_numeric, errors='coerce').fillna(0.0).to_numpy(dtype=np.float32)
        state_mat = np.nan_to_num(state_mat, nan=0.0, posinf=0.0, neginf=0.0)

        mra_arr = pd.to_numeric(self.data_df.get('drug_mra', 0), errors='coerce').fillna(0).clip(0, 1).to_numpy(dtype=np.int64)
        sglt2i_arr = pd.to_numeric(self.data_df.get('drug_sglt2i', 0), errors='coerce').fillna(0).clip(0, 1).to_numpy(dtype=np.int64)
        rasi_arr = pd.to_numeric(self.data_df.get('drug_rasi', 0), errors='coerce').fillna(0).clip(0, 1).to_numpy(dtype=np.int64)
        phys_action_arr = mra_arr + 2 * sglt2i_arr + 4 * rasi_arr

        # Pre-group trajectories for patients with >= 2 visits
        self.patient_ids: List = []
        self.patient_id_to_idx: Dict = {}
        self.patient_states: Dict = {}
        self.patient_phys_actions: Dict = {}
        self.patient_rows: Dict = {}
        self.patient_rewards: Dict = {}

        for pid, grp in self.data_df.groupby('pid', sort=False):
            if len(grp) < 2:
                continue
            idxs = grp.index.to_numpy()
            rows_list = grp.to_dict('records')
            T = len(rows_list)
            rewards = np.zeros(T - 1, dtype=np.float32)
            for t in range(T - 1):
                is_terminal = (t == T - 2)
                rewards[t] = self._calculate_clinical_reward(rows_list[t], rows_list[t + 1], is_terminal=is_terminal)

            self.patient_id_to_idx[pid] = len(self.patient_ids)
            self.patient_ids.append(pid)
            self.patient_states[pid] = state_mat[idxs]
            self.patient_phys_actions[pid] = phys_action_arr[idxs]
            self.patient_rows[pid] = rows_list
            self.patient_rewards[pid] = rewards

        self.patient_ids = np.array(self.patient_ids, dtype=object)
        self.current_patient_idx = 0
        self.current_patient_id = None
        self.current_visit_idx = 0

    def get_offline_transitions(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Export observed transitions (s_t, a_t^phys, r_t^clinical, s_{t+1}, done)."""
        s_list, a_list, r_list, ns_list, d_list = [], [], [], [], []
        for pid in self.patient_ids:
            states = self.patient_states[pid]
            actions = self.patient_phys_actions[pid]
            rewards = self.patient_rewards[pid]
            T = len(states)
            if T < 2:
                continue
            s_list.append(states[:-1])
            a_list.append(actions[:-1])
            r_list.append(rewards)
            ns_list.append(states[1:])
            dones = np.zeros(T - 1, dtype=np.bool_)
            dones[-1] = True
            d_list.append(dones)
        return (
            np.vstack(s_list),
            np.concatenate(a_list),
            np.concatenate(r_list),
            np.vstack(ns_list),
            np.concatenate(d_list),
        )

    def reset(self) -> Tuple[np.ndarray, Dict]:
        self.current_patient_idx = random.randint(0, len(self.patient_ids) - 1)
        pid = self.patient_ids[self.current_patient_idx]
        return self.reset_with_patient(pid)

    def reset_with_patient(self, patient_id) -> Tuple[np.ndarray, Dict]:
        if patient_id not in self.patient_id_to_idx:
            raise ValueError(f"Patient {patient_id} not found in environment (requires >= 2 visits)")
        self.current_patient_idx = self.patient_id_to_idx[patient_id]
        self.current_patient_id = patient_id
        self.current_visit_idx = 0
        state = self.patient_states[patient_id][0]
        row0 = self.patient_rows[patient_id][0]
        info = {
            'patient_id': patient_id,
            'visit_number': 1,
            'total_visits': len(self.patient_rows[patient_id]),
            'egfr': row0.get('egfr', np.nan),
            'cre_date': row0.get('cre_date', None),
            'death': row0.get('death', 0),
        }
        return state, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, Dict]:
        pid = self.current_patient_id
        states = self.patient_states[pid]
        rows = self.patient_rows[pid]
        rewards = self.patient_rewards[pid]
        T = len(rows)

        if self.current_visit_idx >= T - 1:
            return np.zeros(self.state_dim, dtype=np.float32), 0.0, True, {
                'patient_id': pid,
                'visit_number': T,
                'action': action,
                'death': rows[-1].get('death', 0),
            }

        reward = float(rewards[self.current_visit_idx])
        next_state = states[self.current_visit_idx + 1]
        self.current_visit_idx += 1
        done = self.current_visit_idx >= (T - 1)

        info = {
            'patient_id': pid,
            'visit_number': self.current_visit_idx + 1,
            'action': action,
            'death': rows[self.current_visit_idx].get('death', 0),
        }
        return next_state, reward, done, info

    def _calculate_clinical_reward(self, current_row: Dict, next_row: Dict, is_terminal: bool = False) -> float:
        """
        Pure clinical outcome reward function (zero hardcoded KDIGO rules or physician-concordance terms):
        stage-specific eGFR trajectory, proteinuria change, physiological safety penalties,
        post-decision interval incident endpoints (KF / CVD / HF / stroke), and terminal mortality.
        """
        reward = Config.REWARD_BASELINE

        current_egfr = current_row.get('egfr', np.nan)
        next_egfr = next_row.get('egfr', np.nan)

        if pd.isna(current_egfr) or current_egfr <= 0:
            stage = 3
        elif current_egfr >= 90:
            stage = 1
        elif current_egfr >= 60:
            stage = 2
        elif current_egfr >= 30:
            stage = 3
        elif current_egfr >= 15:
            stage = 4
        else:
            stage = 5

        if not (pd.isna(current_egfr) or pd.isna(next_egfr)) and current_egfr > 0:
            raw_abs_change = float(next_egfr - current_egfr)
            raw_rel_change = raw_abs_change / float(current_egfr)
            capped_rel_change = float(np.clip(raw_rel_change, -0.5, Config.EGFR_IMPROVEMENT_MAX_RELATIVE))
            egfr_change_pct = abs(raw_rel_change) * 100.0

            if stage <= 2:
                combined_weight = Config.REWARD_EGFR_WEIGHT + Config.REWARD_CREATININE_WEIGHT
                reward += combined_weight * capped_rel_change * 10.0
                if next_egfr >= 60.0:
                    reward += 1.5
                else:
                    reward -= 1.5
            elif stage == 3:
                if egfr_change_pct < 5.0:
                    reward += Config.REWARD_EGFR_STAGE34_STABLE_BONUS
                elif raw_rel_change > 0.03:
                    reward += 3.2
                elif egfr_change_pct < 10.0 and raw_rel_change >= -0.10:
                    reward += 1.0
                else:
                    reward -= 1.2 * min((egfr_change_pct - 10.0) / 10.0, 2.5)
                if next_egfr >= 60.0:
                    reward += 1.5
                elif next_egfr < 30.0:
                    reward -= 2.0
            else:
                if egfr_change_pct < 5.0:
                    reward += Config.REWARD_EGFR_STAGE34_STABLE_BONUS
                elif raw_rel_change > 0.05:
                    reward += 3.0
                elif egfr_change_pct < 10.0 and raw_rel_change >= -0.10:
                    reward += 1.0
                else:
                    reward -= 1.2 * min((egfr_change_pct - 10.0) / 10.0, 2.5)
                if next_egfr < 15.0:
                    reward -= 3.0

        # Proteinuria trajectory reward
        cur_ualb = current_row.get('ualb', np.nan)
        nxt_ualb = next_row.get('ualb', np.nan)
        if not (pd.isna(cur_ualb) or pd.isna(nxt_ualb)):
            cur_u, nxt_u = int(cur_ualb), int(nxt_ualb)
            if cur_u == 1 and nxt_u == 0:
                reward += Config.REWARD_UALB_IMPROVEMENT_WEIGHT
            elif cur_u == 0 and nxt_u == 0:
                reward += Config.REWARD_UALB_MAINTAIN_WEIGHT
            elif cur_u == 0 and nxt_u == 1:
                reward += Config.REWARD_UALB_DETERIORATION_PENALTY

        cur_dip = current_row.get('proteinuria_dipstick_grade', np.nan)
        nxt_dip = next_row.get('proteinuria_dipstick_grade', np.nan)
        if not (pd.isna(cur_dip) or pd.isna(nxt_dip)):
            diff_dip = float(cur_dip) - float(nxt_dip)
            if diff_dip >= 1.0:
                reward += Config.REWARD_PROTEINURIA_WEIGHT * min(diff_dip, 2.0)
            elif diff_dip <= -1.0:
                reward -= Config.REWARD_PROTEINURIA_WEIGHT * min(abs(diff_dip), 2.0)

        # Physiological safety penalties (hyper/hypokalemia, hypo/hypertension)
        safety_penalty = 0.0
        next_k = next_row.get('k', np.nan)
        if not pd.isna(next_k):
            nk = float(next_k)
            if nk > 5.5:
                safety_penalty += min(3.0, Config.REWARD_SAFETY_WEIGHT * np.sqrt(nk - 5.5))
            elif nk < 3.5:
                safety_penalty += min(1.5, Config.REWARD_SAFETY_WEIGHT * 0.5 * np.sqrt(3.5 - nk))

        next_sbp = next_row.get('sbp', np.nan)
        if not pd.isna(next_sbp):
            ns = float(next_sbp)
            if ns < 90.0:
                safety_penalty += min(3.0, Config.REWARD_SAFETY_WEIGHT * np.sqrt((90.0 - ns) / 10.0))
            elif ns > 160.0:
                safety_penalty += min(1.5, 0.5 * np.sqrt((ns - 160.0) / 10.0))
        reward -= safety_penalty

        # Post-decision interval incident clinical endpoint penalties in (current_cre_date, next_cre_date]
        cur_dt = current_row.get('cre_date', pd.NaT)
        nxt_dt = next_row.get('cre_date', pd.NaT)
        if pd.notna(cur_dt) and pd.notna(nxt_dt):
            kf_dt = next_row.get('kf_date', pd.NaT)
            if int(next_row.get('kf', 0) or 0) == 1 and pd.notna(kf_dt) and (cur_dt < kf_dt <= nxt_dt):
                reward += Config.REWARD_INCIDENT_KF_PENALTY
            for ev_col, dt_col in [('cvd', 'cvd_date'), ('hf', 'hf_date'), ('stroke', 'stroke_date')]:
                ev_dt = next_row.get(dt_col, pd.NaT)
                if int(next_row.get(ev_col, 0) or 0) == 1 and pd.notna(ev_dt) and (cur_dt < ev_dt <= nxt_dt):
                    reward += Config.REWARD_INCIDENT_CVD_PENALTY

        # Terminal mortality penalty triggered strictly at the final transition
        if is_terminal:
            next_death = next_row.get('death', 0)
            if not pd.isna(next_death) and int(next_death) == 1:
                reward += Config.REWARD_DEATH_PENALTY

        reward = float(np.clip(reward, Config.REWARD_MIN, Config.REWARD_MAX))
        return reward


class DQNAgent:
    """Offline Conservative Double DQN agent."""

    def __init__(self, state_dim: int, action_dim: int):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.device = Config.DEVICE

        self.q_network = DQN(
            state_dim, action_dim,
            Config.HIDDEN_DIM, Config.NUM_LAYERS, Config.DROPOUT_RATE
        ).to(self.device)
        self.target_network = DQN(
            state_dim, action_dim,
            Config.HIDDEN_DIM, Config.NUM_LAYERS, Config.DROPOUT_RATE
        ).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.AdamW(
            self.q_network.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY,
        )
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.9)

        self.replay_buffer = ReplayBuffer(Config.REPLAY_BUFFER_SIZE)
        self.epsilon = Config.EPSILON_START
        self.epsilon_decay = Config.EPSILON_DECAY
        self.epsilon_min = Config.EPSILON_END
        self.step_count = 0

    def select_action(self, state: np.ndarray, training: bool = False) -> int:
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        was_training = self.q_network.training
        self.q_network.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            action = int(q_values.argmax().item())
        if was_training:
            self.q_network.train()
        return action

    def update_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def _soft_update_target_network(self, tau: float):
        if tau <= 0:
            return
        if tau >= 1:
            self.target_network.load_state_dict(self.q_network.state_dict())
            return
        with torch.no_grad():
            for target_param, online_param in zip(self.target_network.parameters(), self.q_network.parameters()):
                target_param.data.mul_(1.0 - tau)
                target_param.data.add_(tau * online_param.data)

    def train_step(self) -> Optional[Tuple[float, float]]:
        if len(self.replay_buffer) < min(Config.MIN_REPLAY_SIZE, Config.BATCH_SIZE):
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(Config.BATCH_SIZE)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # Online Q-values with Dropout active during training
        self.q_network.train()
        all_q = self.q_network(states)
        current_q = all_q.gather(1, actions.unsqueeze(1))

        # Double DQN target Q-values with Dropout disabled during greedy action selection
        with torch.no_grad():
            self.q_network.eval()
            next_actions = self.q_network(next_states).argmax(1, keepdim=True)
            self.q_network.train()
            next_q = self.target_network(next_states).gather(1, next_actions)
            target_q = rewards.unsqueeze(1) + Config.GAMMA * next_q * (~dones).unsqueeze(1)
            target_q = torch.clamp(target_q, min=Config.TARGET_Q_MIN, max=Config.TARGET_Q_MAX)

        td_loss = nn.SmoothL1Loss()(current_q, target_q)

        # Conservative Q-Learning (CQL) regularization penalty
        cql_alpha = float(getattr(Config, 'CQL_ALPHA', 0.08))
        if cql_alpha > 0:
            logsumexp_q = torch.logsumexp(all_q, dim=1, keepdim=True)
            cql_loss = (logsumexp_q - current_q).mean()
            loss = td_loss + cql_alpha * cql_loss
        else:
            loss = td_loss

        if torch.isnan(loss) or loss.item() > 1000.0:
            return None

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.step_count += 1
        tau = float(getattr(Config, 'TARGET_UPDATE_TAU', 0.005) or 0.0)
        if tau > 0:
            self._soft_update_target_network(tau)
        elif self.step_count % Config.TARGET_UPDATE_FREQ == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        mean_max_q = float(all_q.detach().max(dim=1).values.mean().item())
        return float(loss.item()), mean_max_q

    def save(self, filepath: str):
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'step_count': self.step_count,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'cql_alpha': Config.CQL_ALPHA,
        }, filepath)

    def load(self, filepath: str):
        checkpoint = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        if 'optimizer' in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint['optimizer'])
            except Exception:
                pass
        self.epsilon = checkpoint.get('epsilon', Config.EPSILON_END)
        self.step_count = checkpoint.get('step_count', 0)


def train_dqn(env: CKDPatientEnv, agent: DQNAgent, num_episodes: int = Config.NUM_EPISODES):
    """Run offline Conservative Double DQN gradient updates over observed clinical transitions."""
    states, actions, rewards, next_states, dones = env.get_offline_transitions()
    agent.replay_buffer.load_offline_dataset(
        states, actions, rewards, next_states, dones,
        action_sampling_power=Config.ACTION_SAMPLING_POWER,
    )

    print("Starting offline Conservative Double DQN training...")
    print(f"Device: {Config.DEVICE} | State dim: {env.state_dim} | Actions: {Config.NUM_ACTIONS}")
    print(f"Observed transitions: {len(actions)} (patients: {len(env.patient_ids)}) | CQL_ALPHA: {Config.CQL_ALPHA}")

    episode_q_values = []
    episode_losses = []
    episode_epsilons = []
    episode_steps_list = []

    lr_decay_interval = max(1, num_episodes // 10)
    for step_idx in range(1, num_episodes + 1):
        res = agent.train_step()
        if res is None:
            episode_losses.append(np.nan)
            episode_q_values.append(np.nan)
        else:
            loss_val, mean_max_q = res
            episode_losses.append(loss_val)
            episode_q_values.append(mean_max_q)

        agent.update_epsilon()
        episode_epsilons.append(agent.epsilon)
        episode_steps_list.append(1)

        if step_idx % lr_decay_interval == 0:
            agent.scheduler.step()

        if step_idx % 1000 == 0 or step_idx == num_episodes:
            avg_q = float(np.nanmean(episode_q_values[-200:]))
            avg_l = float(np.nanmean(episode_losses[-200:]))
            cur_lr = agent.optimizer.param_groups[0]['lr']
            print(f"Step {step_idx}/{num_episodes} | Mean Max-Q: {avg_q:.4f} | Loss: {avg_l:.5f} | LR: {cur_lr:.2e}")

    return episode_q_values, episode_losses, episode_epsilons, episode_steps_list


def evaluate_agent(
    env: CKDPatientEnv,
    agent: DQNAgent,
    num_episodes: int = None,
    normalize_by_steps: bool = True,
    once_per_patient: bool = True,
) -> Dict:
    """Evaluate policy once per patient without resampling, returning reward and Q-advantage metrics."""
    agent.q_network.eval()
    total_rewards = []
    episode_lengths = []
    pred_max_qs = []
    phys_qs = []
    concordant_hits = 0
    total_transitions = 0

    if once_per_patient or num_episodes is None:
        eval_pids = list(env.patient_ids)
    else:
        eval_pids = [env.patient_ids[random.randint(0, len(env.patient_ids) - 1)] for _ in range(int(num_episodes))]

    with torch.no_grad():
        for pid in eval_pids:
            states = env.patient_states[pid]
            phys_actions = env.patient_phys_actions[pid]
            rewards = env.patient_rewards[pid]
            T = len(states)
            if T < 2:
                continue

            s_tensor = torch.from_numpy(states[:-1]).to(agent.device)
            q_mat = agent.q_network(s_tensor).cpu().numpy()
            dqn_actions = np.argmax(q_mat, axis=1)

            pred_max_qs.append(q_mat.max(axis=1))
            phys_qs.append(q_mat[np.arange(T - 1), phys_actions[:-1]])
            concordant_hits += int(np.sum(dqn_actions == phys_actions[:-1]))
            total_transitions += (T - 1)

            ep_r = float(np.sum(rewards))
            ep_steps = T - 1
            total_rewards.append(ep_r / ep_steps if normalize_by_steps else ep_r)
            episode_lengths.append(ep_steps)

    agent.q_network.train()

    all_pred_q = np.concatenate(pred_max_qs) if pred_max_qs else np.array([0.0])
    all_phys_q = np.concatenate(phys_qs) if phys_qs else np.array([0.0])

    return {
        'n_patients_evaluated': int(len(total_rewards)),
        'n_transitions_evaluated': int(total_transitions),
        'mean_reward': float(np.mean(total_rewards)) if total_rewards else 0.0,
        'std_reward': float(np.std(total_rewards)) if total_rewards else 0.0,
        'min_reward': float(np.min(total_rewards)) if total_rewards else 0.0,
        'max_reward': float(np.max(total_rewards)) if total_rewards else 0.0,
        'mean_episode_length': float(np.mean(episode_lengths)) if episode_lengths else 0.0,
        'mean_predicted_q': float(np.mean(all_pred_q)),
        'mean_physician_q': float(np.mean(all_phys_q)),
        'q_advantage': float(np.mean(all_pred_q - all_phys_q)),
        'policy_concordance_pct': float(concordant_hits / total_transitions * 100.0) if total_transitions > 0 else 0.0,
    }


if __name__ == "__main__":
    from config import DataPaths, ModelPaths, ensure_dir, init_directories
    from data_preprocessing import FoldFeatureProcessor

    set_seed(Config.SEED)
    init_directories()

    processed_data_path = DataPaths.get_processed_data_path()
    data_df = pd.read_csv(processed_data_path)
    with open(DataPaths.get_features_list_path(), 'r', encoding='utf-8') as f:
        features_list = json.load(f).get('features', [])
    bert_path = DataPaths.get_bert_embeddings_path()
    bert_emb = np.load(bert_path) if os.path.exists(bert_path) else None

    proc = FoldFeatureProcessor()
    data_df = proc.fit_transform(data_df, bert_embeddings=bert_emb)

    env = CKDPatientEnv(data_df, features_list)
    Config.STATE_DIM = env.state_dim
    agent = DQNAgent(Config.STATE_DIM, Config.NUM_ACTIONS)

    episode_rewards, episode_losses, episode_epsilons, episode_steps_list = train_dqn(env, agent, Config.NUM_EPISODES)

    model_path = ensure_dir(ModelPaths.get_trained_model_path())
    agent.save(model_path)
    eval_results = evaluate_agent(env, agent, once_per_patient=True)
    print(f"Evaluation results: {eval_results}")
