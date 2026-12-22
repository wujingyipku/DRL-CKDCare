"""Five-fold out-of-fold policy evaluation and manuscript visualization pipeline."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
try:
    import seaborn as sns
except ModuleNotFoundError:
    sns = None
from typing import Dict, List, Tuple
import json
import os
from scipy import stats
import torch
try:
    from sklearn.model_selection import GroupKFold
    from sklearn.compose import ColumnTransformer
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
except Exception:
    ColumnTransformer = None
    LogisticRegression = None
    LinearRegression = None
    roc_auc_score = None
    Pipeline = None
    OneHotEncoder = None
    StandardScaler = None

    class GroupKFold:
        def __init__(self, n_splits: int = 5):
            self.n_splits = int(n_splits)

        def split(self, X, y=None, groups=None):
            if groups is None:
                raise ValueError('groups is required for GroupKFold')
            groups = np.asarray(groups)
            unique_groups = np.unique(groups)
            folds = [set() for _ in range(self.n_splits)]
            for i, g in enumerate(unique_groups):
                folds[i % self.n_splits].add(g)
            all_idx = np.arange(len(groups))
            for i in range(self.n_splits):
                test_mask = np.isin(groups, list(folds[i]))
                test_idx = all_idx[test_mask]
                train_idx = all_idx[~test_mask]
                yield train_idx, test_idx

from CKD_DRL_Model import (
    Config, CKDPatientEnv, DQNAgent, set_seed, train_dqn, evaluate_agent
)
from data_preprocessing import CKDDataPreprocessor, FoldFeatureProcessor
from config import (
    DataPaths, ModelPaths, EvaluationOutputPaths, TrainingOutputPaths, ensure_dir, init_directories, BasePaths
)

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
if sns is not None:
    sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300


def save_plot(save_path: str, *, dpi: int = 300, bbox_inches: str = 'tight', **kwargs):
    save_path = ensure_dir(save_path)
    plt.savefig(save_path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
    root, ext = os.path.splitext(save_path)
    if ext.lower() == '.png':
        plt.savefig(root + '.pdf', dpi=dpi, bbox_inches=bbox_inches, **kwargs)


class CKDDRLEvaluator:
    """Evaluator for offline CQL-DDQN treatment policies and clinical outcome figures."""
    
    def __init__(self, model_path: str = None, data_path: str = None, 
                 min_visits_for_concordance: int = 1, 
                 agent: DQNAgent = None, df: pd.DataFrame = None, 
                 results_dir: str = None, skip_model_load: bool = False):
        init_directories()
        
        if model_path is None and agent is None and not skip_model_load:
            model_path = ModelPaths.get_trained_model_path()
        if data_path is None and df is None:
            data_path = DataPaths.get_processed_data_path()
        
        self.model_path = model_path
        self.data_path = data_path
        self.min_visits_for_concordance = min_visits_for_concordance
        self.results_dir = results_dir
        self._concordance_xy_rows: List[Dict[str, object]] = []
        
        if df is not None:
            self.df = df.copy()
            print(f"Using provided DataFrame, shape: {self.df.shape}")
        else:
            print(f"Loading data: {data_path}")
            self.df = pd.read_csv(data_path)
            print(f"Data shape: {self.df.shape}")
        
        features_file = DataPaths.get_features_list_path()
        self.features_list = None
        if os.path.exists(features_file):
            print(f"Loading feature list: {features_file}")
            with open(features_file, 'r', encoding='utf-8') as f:
                features_data = json.load(f)
                self.features_list = features_data.get('features', [])
        else:
            print(f"Warning: feature list file not found: {features_file}")
        
        if skip_model_load:
            self.env = None
            self.agent = None
        else:
            print("Initializing environment...")
            self.env = CKDPatientEnv(self.df, self.features_list)
            Config.STATE_DIM = self.env.state_dim
            
            if agent is not None:
                self.agent = agent
                print("Using provided agent object.")
            else:
                print(f"Loading checkpoint: {model_path}")
                self.agent = DQNAgent(Config.STATE_DIM, Config.NUM_ACTIONS)
                if os.path.exists(model_path):
                    self.agent.load(model_path)
                    print(f"Loaded checkpoint: {model_path}")
                else:
                    print(f"Warning: checkpoint not found: {model_path}")

    def _get_save_path(self, default_path: str) -> str:
        """Execute get save path."""
        if self.results_dir is None:
            return ensure_dir(default_path)
        filename = os.path.basename(default_path)
        return ensure_dir(os.path.join(self.results_dir, filename))

    def _get_concordance_xy_csv_path(self, save_path: str = None) -> str:
        if save_path is not None:
            return ensure_dir(save_path)
        base_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_path()))
        return ensure_dir(os.path.join(base_dir, 'concordance_plots_xy_data.csv'))

    def _append_concordance_xy(self, *, plot_key: str, series_key: str, x, y, **extra_cols):
        x_list = list(pd.Series(x).tolist()) if not isinstance(x, list) else x
        y_list = list(pd.Series(y).tolist()) if not isinstance(y, list) else y
        if len(x_list) != len(y_list):
            raise ValueError(f'x/y length mismatch for {plot_key}/{series_key}: {len(x_list)} vs {len(y_list)}')
        n = len(x_list)

        normalized_extra = {}
        for k, v in extra_cols.items():
            if isinstance(v, (list, tuple, np.ndarray, pd.Series)):
                v_list = list(pd.Series(v).tolist())
                if len(v_list) != n:
                    raise ValueError(f'Extra col length mismatch for {plot_key}/{series_key}:{k}: {len(v_list)} vs {n}')
                normalized_extra[k] = v_list
            else:
                normalized_extra[k] = [v] * n

        for i in range(n):
            row = {
                'plot': plot_key,
                'series': series_key,
                'point_index': i,
                'x': x_list[i],
                'y': y_list[i],
            }
            for k, v_list in normalized_extra.items():
                row[k] = v_list[i]
            self._concordance_xy_rows.append(row)

    def export_concordance_plots_xy_csv(self, save_path: str = None) -> str:
        if len(self._concordance_xy_rows) == 0:
            return self._get_concordance_xy_csv_path(save_path)
        out_path = self._get_concordance_xy_csv_path(save_path)
        df_out = pd.DataFrame(self._concordance_xy_rows)
        sort_cols = [c for c in ['plot', 'series', 'point_index'] if c in df_out.columns]
        if len(sort_cols) > 0:
            df_out = df_out.sort_values(sort_cols).reset_index(drop=True)
        df_out.to_csv(out_path, index=False, encoding='utf-8-sig')
        return out_path
    
    def decode_action(self, action: int) -> Dict[str, int]:
        """Execute decode action."""
        return {
            'mra': (action & 1) > 0,
            'sglt2i': (action & 2) > 0,
            'rasi': (action & 4) > 0,
            'drug_count': sum([(action & 1) > 0, (action & 2) > 0, (action & 4) > 0])
        }
    
    def get_egfr_level(self, egfr: float) -> str:
        """Execute get egfr level."""
        if pd.isna(egfr):
            return 'Unknown'
        if egfr >= 90:
            return 'Stage 1'
        elif egfr >= 60:
            return 'Stage 2'
        elif egfr >= 30:
            return 'Stage 3'
        elif egfr >= 15:
            return 'Stage 4'
        else:
            return 'Stage 5'
    
    @staticmethod
    def _egfr_goal_threshold_for_stage(stage_val) -> float:
        """Execute egfr goal threshold for stage."""
        if pd.isna(stage_val):
            return 60.0
        if isinstance(stage_val, str):
            s = stage_val.strip().lower()
            if s in ('1', 'stage 1'):
                return 90.0
            if s in ('2', 'stage 2'):
                return 60.0
            if s in ('3', 'stage 3'):
                return 45.0
            if s in ('4', '5', '4-5', 'stage 4', 'stage 5', 'stage 4-5'):
                return 30.0
        try:
            st = int(float(stage_val))
            if st == 1:
                return 90.0
            elif st == 2:
                return 60.0
            elif st == 3:
                return 45.0
            elif st >= 4:
                return 30.0
        except Exception:
            pass
        return 60.0

    @classmethod
    def _is_egfr_goal_achieved(cls, egfr_series: pd.Series, stage_series: pd.Series) -> pd.Series:
        """Execute is egfr goal achieved."""
        egfr_num = pd.to_numeric(egfr_series, errors='coerce')
        thresholds = pd.Series(stage_series).map(cls._egfr_goal_threshold_for_stage).values
        return pd.Series(egfr_num.values > thresholds, index=egfr_series.index)

    def calculate_stage_specific_goal_achieving(self, initial_egfr: pd.Series, final_egfr: pd.Series) -> float:
        """Execute calculate stage specific goal achieving."""
        if isinstance(initial_egfr, pd.Series) and isinstance(final_egfr, pd.Series) and len(initial_egfr) == len(final_egfr):
            matched_data = pd.DataFrame({
                'initial': pd.to_numeric(initial_egfr, errors='coerce').values,
                'final': pd.to_numeric(final_egfr, errors='coerce').values,
            })
        else:
            s_init = pd.to_numeric(pd.Series(initial_egfr), errors='coerce')
            s_fin = pd.to_numeric(pd.Series(final_egfr), errors='coerce')
            matched_data = pd.concat([s_init.rename('initial'), s_fin.rename('final')], axis=1)
        matched_data = matched_data.dropna()
        matched_data = matched_data[matched_data['initial'] > 0]
        
        if len(matched_data) == 0:
            return 0.0
        
        init_vals = matched_data['initial'].values
        thresholds = np.where(
            init_vals >= 90.0, 90.0,
            np.where(init_vals >= 60.0, 60.0,
                     np.where(init_vals >= 30.0, 45.0, 30.0))
        )
        goal_achieved = (matched_data['final'].values > thresholds)
        goal_rate = (goal_achieved.sum() / len(matched_data)) * 100.0
        return float(goal_rate)

    def _build_patient_baseline_followup(self, df_policies: pd.DataFrame) -> pd.DataFrame:
        df_policies = df_policies.copy()

        required_cols = {'patient_id', 'physician_mra', 'physician_sglt2i', 'physician_rasi', 'dqn_mra', 'dqn_sglt2i', 'dqn_rasi'}
        if required_cols.issubset(set(df_policies.columns)):
            concordant_visit = (
                (df_policies['physician_mra'] == df_policies['dqn_mra'].astype(int)) &
                (df_policies['physician_sglt2i'] == df_policies['dqn_sglt2i'].astype(int)) &
                (df_policies['physician_rasi'] == df_policies['dqn_rasi'].astype(int))
            ).astype(float)
            df_patient = (
                concordant_visit.groupby(df_policies['patient_id'])
                .mean()
                .mul(100.0)
                .reset_index(name='concordance_proportion')
            )

            def _prop_to_group(x: float) -> str:
                if pd.isna(x):
                    return np.nan
                if x <= 33:
                    return 'Low'
                if x <= 66:
                    return 'Medium'
                return 'High'

            df_patient['concordance_group'] = df_patient['concordance_proportion'].apply(_prop_to_group)
        else:
            df_patient = pd.DataFrame({
                'patient_id': df_policies['patient_id'].dropna().unique()
            })
            df_patient['concordance_proportion'] = np.nan
            df_patient['concordance_group'] = np.nan

        sort_cols = []
        if 'cre_date' in df_policies.columns:
            sort_cols.append('cre_date')
        elif 'visit_idx' in df_policies.columns:
            sort_cols.append('visit_idx')

        rows = []
        for pid in df_policies['patient_id'].dropna().unique():
            g = df_policies[df_policies['patient_id'] == pid].copy()
            if len(sort_cols) > 0:
                g = g.sort_values(sort_cols)

            egfr_series = pd.to_numeric(g.get('egfr', pd.Series(dtype=float)), errors='coerce')
            next_series = pd.to_numeric(g.get('next_egfr', pd.Series(dtype=float)), errors='coerce')
            egfr_level_series = pd.to_numeric(g.get('egfr_level', pd.Series(dtype=float)), errors='coerce')

            baseline_egfr = np.nan
            if len(egfr_series) > 0:
                base_candidates = egfr_series[(~egfr_series.isna()) & (egfr_series > 0)]
                if len(base_candidates) > 0:
                    baseline_egfr = float(base_candidates.iloc[0])

            baseline_stage_num = np.nan
            if len(egfr_level_series) > 0:
                st_candidates = egfr_level_series[(~egfr_level_series.isna()) & (egfr_level_series > 0) & (egfr_level_series <= 5)]
                if len(st_candidates) > 0:
                    baseline_stage_num = int(st_candidates.iloc[0])
            if pd.isna(baseline_stage_num):
                if pd.isna(baseline_egfr) or baseline_egfr <= 0:
                    baseline_stage_num = 3
                elif baseline_egfr >= 90:
                    baseline_stage_num = 1
                elif baseline_egfr >= 60:
                    baseline_stage_num = 2
                elif baseline_egfr >= 30:
                    baseline_stage_num = 3
                elif baseline_egfr >= 15:
                    baseline_stage_num = 4
                else:
                    baseline_stage_num = 5

            next_egfr_first = np.nan
            if len(next_series) > 0:
                nxt_candidates = next_series[(~next_series.isna()) & (next_series > 0)]
                if len(nxt_candidates) > 0:
                    next_egfr_first = float(nxt_candidates.iloc[0])

            final_egfr_last = np.nan
            if len(next_series) > 0:
                fin_candidates = next_series[(~next_series.isna()) & (next_series > 0)]
                if len(fin_candidates) > 0:
                    final_egfr_last = float(fin_candidates.iloc[-1])
            if pd.isna(final_egfr_last) and len(egfr_series) > 0:
                egfr_candidates = egfr_series[(~egfr_series.isna()) & (egfr_series > 0)]
                if len(egfr_candidates) > 0:
                    final_egfr_last = float(egfr_candidates.iloc[-1])

            baseline_stage = '4-5' if int(baseline_stage_num) in [4, 5] else int(baseline_stage_num)

            rows.append({
                'patient_id': pid,
                'baseline_stage_num': int(baseline_stage_num),
                'baseline_stage': baseline_stage,
                'baseline_egfr': baseline_egfr,
                'next_egfr': next_egfr_first,
                'final_egfr': final_egfr_last,
            })

        df_bf = pd.DataFrame(rows)
        df_bf = df_bf.merge(df_patient[['patient_id', 'concordance_proportion', 'concordance_group']], on='patient_id', how='left')
        return df_bf
    
    def collect_treatment_policies(self, num_episodes: int = 1000) -> pd.DataFrame:
        """Execute collect treatment policies."""
        print(f"\nCollecting treatment policy transitions ({num_episodes} episodes)...")
        
        all_patient_ids = self.df['pid'].unique()
        total_patients = len(all_patient_ids)
        print(f"  Total patients: {total_patients}")
        
        if 'death' in self.df.columns:
            death_patients = self.df[self.df['death'] == 1]['pid'].unique()
            death_patient_count = len(death_patients)
            print(f"  Death patients: {death_patient_count}")
            if death_patient_count > 0 and num_episodes < total_patients:
                print(f"  Warning: num_episodes ({num_episodes}) < total_patients ({total_patients})")
                print(f"           recommend setting num_episodes >= {total_patients}")
        
        self.agent.q_network.eval()
        records = []
        visited_patients = set()
        
        patient_id_list = list(all_patient_ids)
        rng = np.random.RandomState(getattr(Config, 'SEED', None) or 42)
        rng.shuffle(patient_id_list)

        for episode in range(num_episodes):
            if total_patients > 0 and episode > 0 and episode % total_patients == 0:
                rng.shuffle(patient_id_list)

            patient_id = patient_id_list[episode % total_patients]
            state, info = self.env.reset_with_patient(patient_id)
            visited_patients.add(patient_id)
            
            patient_data = self.df[self.df['pid'] == patient_id].sort_values('cre_date')
            
            if len(patient_data) < 2:
                continue

            base_row = patient_data.iloc[0]
            base_cre_date = pd.to_datetime(base_row.get('cre_date', pd.NaT), errors='coerce')
            base_egfr_val = pd.to_numeric(base_row.get('egfr', np.nan), errors='coerce')
            base_stage_raw = pd.to_numeric(base_row.get('ckd_stage', np.nan), errors='coerce')
            if not pd.isna(base_stage_raw) and 1 <= int(base_stage_raw) <= 5:
                baseline_stage_num = int(base_stage_raw)
            elif not pd.isna(base_egfr_val) and base_egfr_val > 0:
                if base_egfr_val >= 90:
                    baseline_stage_num = 1
                elif base_egfr_val >= 60:
                    baseline_stage_num = 2
                elif base_egfr_val >= 30:
                    baseline_stage_num = 3
                elif base_egfr_val >= 15:
                    baseline_stage_num = 4
                else:
                    baseline_stage_num = 5
            else:
                baseline_stage_num = np.nan

            pat_event_info = {}
            for ev in ('cvd', 'kf', 'hf', 'stroke', 'death'):
                ev_flag = int(pd.to_numeric(patient_data[ev], errors='coerce').fillna(0).max() >= 1) if ev in patient_data.columns else 0
                dcol = f'{ev}_date'
                ev_dt = pd.NaT
                if dcol in patient_data.columns:
                    dt_series = pd.to_datetime(patient_data[dcol], errors='coerce').dropna()
                    if len(dt_series) > 0:
                        ev_dt = dt_series.iloc[0]
                prior_col = f'prior_{ev}'
                base_prior_flag = int(pd.to_numeric(base_row.get(prior_col, 0), errors='coerce') or 0) if prior_col in patient_data.columns else 0

                if ev == 'death':
                    is_prevalent = 0
                    is_incident = 1 if ev_flag == 1 else 0
                else:
                    if ev_flag == 1 and pd.notna(ev_dt) and pd.notna(base_cre_date):
                        is_prevalent = 1 if ev_dt <= base_cre_date else 0
                        is_incident = 1 if ev_dt > base_cre_date else 0
                    elif ev_flag == 1 and base_prior_flag == 1:
                        is_prevalent = 1
                        is_incident = 0
                    else:
                        is_prevalent = 0
                        is_incident = 1 if ev_flag == 1 else 0

                pat_event_info[ev] = (is_prevalent, is_incident, ev_dt)
            
            for visit_idx in range(len(patient_data) - 1):
                current_row = patient_data.iloc[visit_idx]
                next_row = patient_data.iloc[visit_idx + 1]
                cur_cre_date = pd.to_datetime(current_row.get('cre_date', pd.NaT), errors='coerce')
                nxt_cre_date = pd.to_datetime(next_row.get('cre_date', pd.NaT), errors='coerce')
                
                egfr = current_row.get('egfr', np.nan)
                next_egfr = next_row.get('egfr', np.nan)
                egfr_level = current_row.get('ckd_stage', np.nan)#self.get_egfr_level(egfr)
                
                if not (pd.isna(egfr) or pd.isna(next_egfr)) and egfr > 0:
                    egfr_delta = (next_egfr - egfr) / egfr
                else:
                    egfr_delta = np.nan
                
                current_death = int(current_row.get('death', 0)) if not pd.isna(current_row.get('death', 0)) else 0
                next_death = int(next_row.get('death', 0)) if not pd.isna(next_row.get('death', 0)) else 0
                
                physician_action = {
                    'mra': int(current_row.get('drug_mra', 0)),
                    'sglt2i': int(current_row.get('drug_sglt2i', 0)),
                    'rasi': int(current_row.get('drug_rasi', 0)),
                }
                physician_drug_count = sum(physician_action.values())
                
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.agent.device)
                    q_values = self.agent.q_network(state_tensor).cpu().numpy()[0]
                    q_softmax = torch.nn.functional.softmax(torch.FloatTensor(q_values), dim=0).numpy()
                    recommendation_scores_all = q_softmax * 1.4
                
                dqn_action_int = np.argmax(q_values)
                dqn_action = self.decode_action(dqn_action_int)
                recommendation_score = recommendation_scores_all[dqn_action_int]
                
                cvd = int(current_row.get('cvd', 0)) if not pd.isna(current_row.get('cvd', 0)) else 0
                next_cvd = int(next_row.get('cvd', 0)) if not pd.isna(next_row.get('cvd', 0)) else 0
                kf = int(current_row.get('kf', 0)) if not pd.isna(current_row.get('kf', 0)) else 0
                next_kf = int(next_row.get('kf', 0)) if not pd.isna(next_row.get('kf', 0)) else 0
                hf = int(current_row.get('hf', 0)) if not pd.isna(current_row.get('hf', 0)) else 0
                next_hf = int(next_row.get('hf', 0)) if not pd.isna(next_row.get('hf', 0)) else 0
                stroke = int(current_row.get('stroke', 0)) if not pd.isna(current_row.get('stroke', 0)) else 0
                next_stroke = int(next_row.get('stroke', 0)) if not pd.isna(next_row.get('stroke', 0)) else 0

                is_last_transition = (visit_idx == len(patient_data) - 2)
                step_incident = {}
                for ev in ('cvd', 'kf', 'hf', 'stroke', 'death'):
                    is_prev, is_inc, ev_dt = pat_event_info[ev]
                    if is_inc == 1:
                        if pd.notna(ev_dt) and pd.notna(cur_cre_date) and pd.notna(nxt_cre_date):
                            in_step = 1 if (cur_cre_date < ev_dt <= nxt_cre_date) else (1 if (is_last_transition and ev_dt > nxt_cre_date) else 0)
                        else:
                            in_step = 1 if is_last_transition else 0
                    else:
                        in_step = 0
                    step_incident[ev] = (is_prev, is_inc, in_step)

                records.append({
                    'patient_id': patient_id,
                    'visit_idx': visit_idx,
                    'cre_date': str(cur_cre_date.date()) if pd.notna(cur_cre_date) else '',
                    'egfr': egfr,
                    'next_egfr': next_egfr,
                    'egfr_delta': egfr_delta,
                    'egfr_level': egfr_level,
                    'baseline_stage_num': baseline_stage_num,
                    'physician_mra': physician_action['mra'],
                    'physician_sglt2i': physician_action['sglt2i'],
                    'physician_rasi': physician_action['rasi'],
                    'physician_drug_count': physician_drug_count,
                    'dqn_action': dqn_action_int,
                    'dqn_mra': int(dqn_action['mra']),
                    'dqn_sglt2i': int(dqn_action['sglt2i']),
                    'dqn_rasi': int(dqn_action['rasi']),
                    'dqn_drug_count': dqn_action['drug_count'],
                    'recommendation_score': recommendation_score,
                    'death': current_death,
                    'next_death': next_death,
                    'baseline_prevalent_death': step_incident['death'][0],
                    'incident_death': step_incident['death'][1],
                    'step_incident_death': step_incident['death'][2],
                    'cvd': cvd,
                    'next_cvd': next_cvd,
                    'baseline_prevalent_cvd': step_incident['cvd'][0],
                    'incident_cvd': step_incident['cvd'][1],
                    'step_incident_cvd': step_incident['cvd'][2],
                    'kf': kf,
                    'next_kf': next_kf,
                    'baseline_prevalent_kf': step_incident['kf'][0],
                    'incident_kf': step_incident['kf'][1],
                    'step_incident_kf': step_incident['kf'][2],
                    'hf': hf,
                    'next_hf': next_hf,
                    'baseline_prevalent_hf': step_incident['hf'][0],
                    'incident_hf': step_incident['hf'][1],
                    'step_incident_hf': step_incident['hf'][2],
                    'stroke': stroke,
                    'next_stroke': next_stroke,
                    'baseline_prevalent_stroke': step_incident['stroke'][0],
                    'incident_stroke': step_incident['stroke'][1],
                    'step_incident_stroke': step_incident['stroke'][2],
                })
                
                next_state, reward, done, step_info = self.env.step(dqn_action_int)
                state = next_state
                
                if done:
                    break
        
        self.agent.q_network.train()
        
        df_policies = pd.DataFrame(records)
        print(f"Collected {len(df_policies)} policy transition records")
        print(f"  Patients covered: {len(visited_patients)} / {total_patients} ({len(visited_patients)/total_patients*100:.1f}%)")
        
        if 'next_death' in df_policies.columns:
            death_records = df_policies[df_policies['next_death'] == 1]
            death_patients_covered = death_records['patient_id'].nunique() if len(death_records) > 0 else 0
            print(f"  Death event records: {len(death_records)}")
            print(f"  Death patients covered: {death_patients_covered}")
            if death_patients_covered == 0 and 'death' in self.df.columns:
                total_death_patients = self.df[self.df['death'] == 1]['pid'].nunique()
                if total_death_patients > 0:
                    print(f"  Warning: {total_death_patients} death patients in dataset were not covered")
                    print(f"           increase num_episodes to cover all patients")
        
        return df_policies
    
    def plot_treatment_policy_heatmaps(self, df_policies: pd.DataFrame, 
                                      save_path: str = None):
        """Execute plot treatment policy heatmaps."""
        if save_path is None:
            save_path = self._get_save_path(EvaluationOutputPaths.get_treatment_policy_heatmaps_path())
        save_path = ensure_dir(save_path)
        print("\nGenerating treatment policy heatmaps...")
        
        delta_thresholds = [-0.05, -0.02, 0.00, 0.02]
        delta_labels = ['-0.05', '-0.02', '0.00', '0.02']
        
        action_labels = [
            '0. No RASi/SGLT2i/MRA',
            '1. MRA only',
            '2. SGLT2i only',
            '3. MRA + SGLT2i',
            '4. RASi only',
            '5. MRA + RASi',
            '6. SGLT2i + RASi',
            '7. MRA + SGLT2i + RASi',
        ]
        num_actions = len(action_labels)

        recommendation_scores = np.zeros((len(delta_thresholds), num_actions))
        bias_values = np.zeros((len(delta_thresholds), num_actions))

        for delta_idx, delta_threshold in enumerate(delta_thresholds):
            if delta_idx == 0:
                subset = df_policies[df_policies['egfr_delta'] < -0.02].copy()
            elif delta_idx == 1:
                subset = df_policies[(df_policies['egfr_delta'] >= -0.02) &
                                    (df_policies['egfr_delta'] < 0.00)].copy()
            elif delta_idx == 2:
                subset = df_policies[(df_policies['egfr_delta'] >= 0.00) &
                                    (df_policies['egfr_delta'] < 0.02)].copy()
            else:
                subset = df_policies[df_policies['egfr_delta'] >= 0.02].copy()

            if len(subset) == 0:
                continue

            phys_actions_arr = (
                subset['physician_mra'].astype(int).to_numpy() * 1
                + subset['physician_sglt2i'].astype(int).to_numpy() * 2
                + subset['physician_rasi'].astype(int).to_numpy() * 4
            )
            dqn_actions_arr = subset['dqn_action'].astype(int).to_numpy()

            for action in range(num_actions):
                action_subset = subset[dqn_actions_arr == action]
                if len(action_subset) > 0:
                    recommendation_scores[delta_idx, action] = float(action_subset['recommendation_score'].mean())
                else:
                    recommendation_scores[delta_idx, action] = 0.0

                dqn_proportion = float((dqn_actions_arr == action).sum()) / len(subset) * 100.0
                physician_proportion = float((phys_actions_arr == action).sum()) / len(subset) * 100.0
                bias_values[delta_idx, action] = dqn_proportion - physician_proportion
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        title_fontsize = 16
        axis_label_fontsize = 15
        tick_label_fontsize = 12
        annot_fontsize = 15
        cbar_label_fontsize = 13
        
        ax1 = axes[0]
        cmap1 = plt.cm.Greens
        im1 = ax1.imshow(recommendation_scores, cmap=cmap1, aspect='auto', 
                        interpolation='nearest', vmin=0, vmax=1.4)
        
        ax1.set_xlabel('Drug Regimen', fontsize=axis_label_fontsize, fontweight='bold')
        ax1.set_ylabel('Threshold/Delta', fontsize=axis_label_fontsize, fontweight='bold')
        # ax1.set_title('DQN Model Recommendation Score', fontsize=title_fontsize, fontweight='bold', pad=15)
        
        ax1.set_xticks(range(num_actions))
        ax1.set_yticks(range(len(delta_thresholds)))
        ax1.set_xticklabels(action_labels, fontsize=tick_label_fontsize, rotation=45, ha='right')
        ax1.set_yticklabels(delta_labels, fontsize=tick_label_fontsize)
        ax1.grid(False)
        
        for i in range(len(delta_thresholds)):
            for j in range(num_actions):
                if recommendation_scores[i, j] > 0:
                    text = ax1.text(j, i, f"{recommendation_scores[i, j]:.2f}",
                                   ha="center", va="center",
                                   color="white" if recommendation_scores[i, j] > 0.7 else "black",
                                   fontsize=annot_fontsize, fontweight='bold')
        
        cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.08)
        cbar1.set_label('Recommendation Score (L)', fontsize=cbar_label_fontsize, fontweight='bold')
        cbar1.ax.tick_params(labelsize=tick_label_fontsize)
        
        ax2 = axes[1]
        cmap2 = plt.cm.RdBu_r
        bias_min = np.nanmin(bias_values)
        bias_max = np.nanmax(bias_values)
        bias_abs_max = max(abs(bias_min), abs(bias_max), 1e-6)
        im2 = ax2.imshow(bias_values, cmap=cmap2, aspect='auto', 
                        interpolation='nearest', vmin=-bias_abs_max, vmax=bias_abs_max)
        
        ax2.set_xlabel('Drug Regimen', fontsize=axis_label_fontsize, fontweight='bold')
        ax2.set_ylabel('Threshold/Delta', fontsize=axis_label_fontsize, fontweight='bold')
        # ax2.set_title("Model Recommendation vs Doctors' Practice (Bias Value)",
        #              fontsize=title_fontsize, fontweight='bold', pad=15)
        
        ax2.set_xticks(range(num_actions))
        ax2.set_yticks(range(len(delta_thresholds)))
        ax2.set_xticklabels(action_labels, fontsize=tick_label_fontsize, rotation=45, ha='right')
        ax2.set_yticklabels(delta_labels, fontsize=tick_label_fontsize)
        ax2.grid(False)
        
        for i in range(len(delta_thresholds)):
            for j in range(num_actions):
                if not np.isnan(bias_values[i, j]) and bias_values[i, j] != 0:
                    text = ax2.text(j, i, f"{bias_values[i, j]:.1f}",
                                   ha="center", va="center",
                                   color="white" if abs(bias_values[i, j]) > bias_abs_max * 0.5 else "black",
                                   fontsize=annot_fontsize, fontweight='bold')
        
        cbar2 = plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.08)
        cbar2.set_label("Bias Value (Recommendation Score - Doctors' Practice) (Proportion)", 
                      fontsize=cbar_label_fontsize, fontweight='bold')
        cbar2.ax.tick_params(labelsize=tick_label_fontsize)
        
        plt.tight_layout(h_pad=1.6)
        save_plot(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved treatment policy heatmaps to: {save_path}")
        plt.close()
    
    def plot_treatment_policy_by_stage_heatmaps(self, df_policies: pd.DataFrame, 
                                                save_path: str = None):
        """Execute plot treatment policy by stage heatmaps."""
        if save_path is None:
            save_path = self._get_save_path(EvaluationOutputPaths.get_treatment_policy_by_stage_heatmaps_path())
        save_path = ensure_dir(save_path)
        print("\nGenerating stage-stratified treatment policy heatmaps...")
        
        action_labels = [
            'No RASi/SGLT2i/MRA',
            'MRA only',
            'SGLT2i only',
            'MRA+SGLT2i',
            'RASi only',
            'MRA+RASi',
            'SGLT2i+RASi',
            'MRA+SGLT2i+RASi'
        ]
        
        ckd_stages = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4']
        num_stages = len(ckd_stages)
        num_actions = len(action_labels)
        
        physician_heatmap = np.zeros((num_stages, num_actions))
        dqn_heatmap = np.zeros((num_stages, num_actions))
        
        df_policies_clean = df_policies.copy()
        df_policies_clean['egfr_level'] = df_policies_clean['egfr_level'].astype(str)
        # for stage_idx, stage in enumerate(ckd_stages):
        #     stage_patterns = [stage, stage.lower(), f'Stage{stage_idx+1}', str(stage_idx+1)]
        #     mask = df_policies_clean['egfr_level'].isin(stage_patterns) | \
        #            df_policies_clean['egfr_level'].str.contains(f'Stage.*{stage_idx+1}', case=False, na=False) | \
        #            df_policies_clean['egfr_level'].str.contains(f'^{stage_idx+1}', case=False, na=False)
        #     df_policies_clean.loc[mask, 'egfr_level'] = stage
        
        for stage_idx, stage in enumerate(ckd_stages):
            stage_data = df_policies_clean[df_policies_clean['egfr_level'] == str(stage_idx+1)].copy()
            
            if len(stage_data) == 0:
                continue
            
            for _, row_data in stage_data.iterrows():
                mra = int(row_data['physician_mra'])
                sglt2i = int(row_data['physician_sglt2i'])
                rasi = int(row_data['physician_rasi'])
                physician_action = (mra * 1) + (sglt2i * 2) + (rasi * 4)
                physician_heatmap[stage_idx, physician_action] += 1
            
            for _, row_data in stage_data.iterrows():
                dqn_action = int(row_data['dqn_action'])
                if 0 <= dqn_action < num_actions:
                    dqn_heatmap[stage_idx, dqn_action] += 1
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        # fig.suptitle('Treatment Policies: Physician vs DQN Agent by CKD Stage',
        #              fontsize=16, fontweight='bold', y=1.02)
        
        policy_types = ['Physician', 'DQN']
        heatmap_data_list = [physician_heatmap, dqn_heatmap]
        
        for idx, (policy_type, heatmap_data) in enumerate(zip(policy_types, heatmap_data_list)):
            ax = axes[idx]
            axis_label_fontsize = 15
            tick_label_fontsize = 12
            annot_fontsize = 15
            cbar_label_fontsize = 13
            
            row_totals = heatmap_data.sum(axis=1)
            heatmap_percentage = np.zeros_like(heatmap_data, dtype=float)
            for i in range(num_stages):
                if row_totals[i] > 0:
                    heatmap_percentage[i, :] = (heatmap_data[i, :] / row_totals[i]) * 100
                    row_sum = heatmap_percentage[i, :].sum()
                    if abs(row_sum - 100.0) > 0.01:
                        non_zero_indices = np.where(heatmap_data[i, :] > 0)[0]
                        if len(non_zero_indices) > 0:
                            last_idx = non_zero_indices[-1]
                            heatmap_percentage[i, last_idx] += (100.0 - row_sum)
                else:
                    heatmap_percentage[i, :] = 0
            
            from matplotlib.colors import LinearSegmentedColormap
            if idx == 0:
                cmap = LinearSegmentedColormap.from_list(
                    'fig2_steelblue',
                    [(0.00, '#f7fafd'), (0.20, '#dce8f4'), (0.42, '#9dbcd8'), (0.65, '#4c78a8'), (1.00, '#1b3a5c')],
                )
            else:
                cmap = LinearSegmentedColormap.from_list(
                    'fig2_coralred',
                    [(0.00, '#fdf8f8'), (0.20, '#fbe3e2'), (0.42, '#f2a8a7'), (0.65, '#e45756'), (1.00, '#8f1d1c')],
                )
            
            vmin = 0
            vmax = 100
            im = ax.imshow(heatmap_percentage, cmap=cmap, aspect='auto', interpolation='nearest', 
                          vmin=vmin, vmax=vmax)
            
            ax.set_xlabel('Drug Combination', fontsize=axis_label_fontsize, fontweight='bold')
            ax.set_ylabel('CKD Stage', fontsize=axis_label_fontsize, fontweight='bold')
            
            ax.set_xticks(range(num_actions))
            ax.set_yticks(range(num_stages))
            ax.set_xticklabels(action_labels, fontsize=tick_label_fontsize, rotation=45, ha='right')

            ax.set_yticklabels(ckd_stages, fontsize=tick_label_fontsize)
            
            for i in range(num_stages):
                for j in range(num_actions):
                    percentage = heatmap_percentage[i, j]
                    if percentage > 0:
                        r_c, g_c, b_c, _ = cmap(np.clip(percentage / 100.0, 0.0, 1.0))
                        lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
                        text_color = "white" if lum < 0.56 else "black"
                    else:
                        text_color = "gray"
                    text = ax.text(j, i, f'{percentage:.1f}',
                                 ha="center", va="center",
                                 color=text_color, 
                                 fontsize=annot_fontsize, fontweight='bold')
            
            # ax.set_title(f'{policy_type} Treatment Policy', fontsize=14, fontweight='bold', pad=15)
            ax.grid(False)
            
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.08)
            cbar.set_label('Percentage (%)', fontsize=cbar_label_fontsize, fontweight='bold')
            cbar.ax.tick_params(labelsize=tick_label_fontsize)
        plt.tight_layout(h_pad=1.6)
        save_plot(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved stage-stratified treatment policy heatmaps to: {save_path}")
        plt.close()
    
    def plot_treatment_policy_baseline_heatmaps(self, df_policies: pd.DataFrame, 
                                                save_path: str = None):
        """Execute plot treatment policy baseline heatmaps."""
        if save_path is None:
            save_path = self._get_save_path(EvaluationOutputPaths.get_treatment_policy_baseline_heatmaps_path())
        save_path = ensure_dir(save_path)
        print("\nGenerating baseline stage-stratified treatment policy heatmaps...")
        
        if 'visit_idx' in df_policies.columns:
            df_baseline = df_policies[df_policies['visit_idx'] == 0].copy()
            print(f"  Filtered {len(df_baseline)} baseline visits from {len(df_policies)} records (index visit per patient)")
        else:
            print("  Warning: visit_idx not found; selecting first row per patient as baseline")
            if 'cre_date' in df_policies.columns:
                df_baseline = df_policies.sort_values('cre_date').groupby('patient_id').first().reset_index()
            else:
                df_baseline = df_policies.groupby('patient_id').first().reset_index()
            print(f"  Filtered {len(df_baseline)} baseline visits from {len(df_policies)} records")
        
        if len(df_baseline) == 0:
            print("  Error: no baseline records available for plotting")
            return
        
        action_labels = [
            'No RASi/SGLT2i/MRA',
            'MRA only',
            'SGLT2i only',
            'MRA+SGLT2i',
            'RASi only',
            'MRA+RASi',
            'SGLT2i+RASi',
            'MRA+SGLT2i+RASi'
        ]
        
        ckd_stages = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4']
        num_stages = len(ckd_stages)
        num_actions = len(action_labels)
        
        physician_heatmap = np.zeros((num_stages, num_actions))
        dqn_heatmap = np.zeros((num_stages, num_actions))
        
        df_baseline_clean = df_baseline.copy()
        df_baseline_clean['egfr_level'] = df_baseline_clean['egfr_level'].astype(str)
        
        for stage_idx, stage in enumerate(ckd_stages):
            stage_data = df_baseline_clean[df_baseline_clean['egfr_level'] == str(stage_idx+1)].copy()

            if len(stage_data) == 0:
                continue

            for _, row_data in stage_data.iterrows():
                mra = int(row_data['physician_mra'])
                sglt2i = int(row_data['physician_sglt2i'])
                rasi = int(row_data['physician_rasi'])
                physician_action = (mra * 1) + (sglt2i * 2) + (rasi * 4)
                physician_heatmap[stage_idx, physician_action] += 1

            for _, row_data in stage_data.iterrows():
                dqn_action = int(row_data['dqn_action'])
                if 0 <= dqn_action < num_actions:
                    dqn_heatmap[stage_idx, dqn_action] += 1
        
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        # fig.suptitle('Treatment Policies: Physician vs DQN Agent by CKD Stage (Baseline Data)',
        #              fontsize=16, fontweight='bold', y=1.02)
        
        policy_types = ['Physician', 'DQN']
        heatmap_data_list = [physician_heatmap, dqn_heatmap]
        
        for idx, (policy_type, heatmap_data) in enumerate(zip(policy_types, heatmap_data_list)):
            ax = axes[idx]
            axis_label_fontsize = 15
            tick_label_fontsize = 12
            annot_fontsize = 15
            cbar_label_fontsize = 13
            
            row_totals = heatmap_data.sum(axis=1)
            heatmap_percentage = np.zeros_like(heatmap_data, dtype=float)
            for i in range(num_stages):
                if row_totals[i] > 0:
                    heatmap_percentage[i, :] = (heatmap_data[i, :] / row_totals[i]) * 100
                    row_sum = heatmap_percentage[i, :].sum()
                    if abs(row_sum - 100.0) > 0.01:
                        non_zero_indices = np.where(heatmap_data[i, :] > 0)[0]
                        if len(non_zero_indices) > 0:
                            last_idx = non_zero_indices[-1]
                            heatmap_percentage[i, last_idx] += (100.0 - row_sum)
                else:
                    heatmap_percentage[i, :] = 0
            
            from matplotlib.colors import LinearSegmentedColormap
            if idx == 0:
                cmap = LinearSegmentedColormap.from_list(
                    'fig2_steelblue',
                    [(0.00, '#f7fafd'), (0.20, '#dce8f4'), (0.42, '#9dbcd8'), (0.65, '#4c78a8'), (1.00, '#1b3a5c')],
                )
            else:
                cmap = LinearSegmentedColormap.from_list(
                    'fig2_coralred',
                    [(0.00, '#fdf8f8'), (0.20, '#fbe3e2'), (0.42, '#f2a8a7'), (0.65, '#e45756'), (1.00, '#8f1d1c')],
                )
            
            vmin = 0
            vmax = 100
            im = ax.imshow(heatmap_percentage, cmap=cmap, aspect='auto', interpolation='nearest',
                          vmin=vmin, vmax=vmax)
            
            ax.set_xlabel('Drug Combination', fontsize=axis_label_fontsize, fontweight='bold')
            ax.set_ylabel('CKD Stage', fontsize=axis_label_fontsize, fontweight='bold')
            
            ax.set_xticks(range(num_actions))
            ax.set_yticks(range(num_stages))
            ax.set_xticklabels(action_labels, fontsize=tick_label_fontsize, rotation=45, ha='right')
            ax.set_yticklabels(ckd_stages, fontsize=tick_label_fontsize)
            
            for i in range(num_stages):
                for j in range(num_actions):
                    percentage = heatmap_percentage[i, j]
                    if percentage > 0:
                        r_c, g_c, b_c, _ = cmap(np.clip(percentage / 100.0, 0.0, 1.0))
                        lum = 0.299 * r_c + 0.587 * g_c + 0.114 * b_c
                        text_color = "white" if lum < 0.56 else "black"
                    else:
                        text_color = "gray"
                    text = ax.text(j, i, f'{percentage:.1f}',
                                 ha="center", va="center",
                                 color=text_color, 
                                 fontsize=annot_fontsize, fontweight='bold')
            
            # ax.set_title(f'{policy_type} Treatment Policy', fontsize=14, fontweight='bold', pad=15)
            ax.grid(False)
            
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.08)
            cbar.set_label('Percentage (%)', fontsize=cbar_label_fontsize, fontweight='bold')
            cbar.ax.tick_params(labelsize=tick_label_fontsize)
        
        plt.tight_layout(h_pad=1.6)
        save_plot(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved baseline treatment policy heatmaps to: {save_path}")
        
        print("\nSummary statistics:")
        print("=" * 60)
        for idx, (policy_type, heatmap_data) in enumerate(zip(policy_types, heatmap_data_list)):
            print(f"\n{policy_type} Strategy:")
            row_totals = heatmap_data.sum(axis=1)
            heatmap_percentage = np.zeros_like(heatmap_data, dtype=float)
            for i in range(num_stages):
                if row_totals[i] > 0:
                    heatmap_percentage[i, :] = (heatmap_data[i, :] / row_totals[i]) * 100
            
            for stage_idx, stage in enumerate(ckd_stages):
                stage_total = row_totals[stage_idx]
                if stage_total > 0:
                    print(f"  {stage}: total visits {int(stage_total)}")
                    for j in range(num_actions):
                        if heatmap_data[stage_idx, j] > 0:
                            count = int(heatmap_data[stage_idx, j])
                            percentage = heatmap_percentage[stage_idx, j]
                            print(f"    Action {j} ({action_labels[j].split('(')[0].strip()}): "
                                  f"{count} ({percentage:.2f}%)")
        print("=" * 60)
        
        plt.close()
    
    def calculate_egfr_goal_achieving(self, df_policies: pd.DataFrame) -> pd.DataFrame:
        """Execute calculate egfr goal achieving."""
        print("\nComputing stage-specific eGFR goal achievement rates...")

        df_bf = self._build_patient_baseline_followup(df_policies)
        df_visits = df_policies.drop(columns=['baseline_stage', 'baseline_stage_num', 'concordance_group'], errors='ignore').copy()
        df_visits = df_visits.merge(
            df_bf[['patient_id', 'baseline_stage', 'baseline_stage_num', 'concordance_group']],
            on='patient_id',
            how='left'
        )

        stage_values = df_bf['baseline_stage_num'].dropna()
        stage_values = stage_values[(stage_values > 0) & (stage_values <= 5)]
        stage_list = [1, 2, 3, '4-5']
        if len(stage_values) > 0:
            available = set([int(x) for x in stage_values.unique()])
            stage_list = []
            for s in [1, 2, 3]:
                if s in available:
                    stage_list.append(s)
            if 4 in available or 5 in available:
                stage_list.append('4-5')
            stage_list = stage_list or [1, 2, 3, '4-5']
        stage_list = stage_list + ['All']

        concordance_groups = ['Low', 'Medium', 'High']

        rows = []

        for stage in stage_list:
            if stage == 'All':
                subset_pat = df_bf.copy()
                subset_vis = df_visits.copy()
            else:
                subset_pat = df_bf[df_bf['baseline_stage'] == stage].copy()
                subset_vis = df_visits[df_visits['baseline_stage'] == stage].copy()

            per_group = {}
            for concordant in concordance_groups:
                pat_g = subset_pat[subset_pat['concordance_group'] == concordant].copy()
                vis_g = subset_vis[subset_vis['concordance_group'] == concordant].copy()
                patient_count = int(pat_g['patient_id'].nunique()) if 'patient_id' in pat_g.columns else 0

                final_pair = pat_g[['baseline_egfr', 'final_egfr', 'baseline_stage_num']].copy()
                final_pair = final_pair.dropna(subset=['baseline_egfr', 'final_egfr', 'baseline_stage_num'])
                final_pair = final_pair[(final_pair['baseline_egfr'] > 0) & (final_pair['final_egfr'] > 0)]
                final_total = int(len(final_pair))
                if final_total > 0:
                    final_goal = self._is_egfr_goal_achieved(final_pair['final_egfr'], final_pair['baseline_stage_num'])
                    final_achieved = int(np.sum(final_goal))
                    final_rate = float(final_achieved / final_total * 100.0) if final_total > 0 else 0.0
                else:
                    final_achieved = 0
                    final_rate = 0.0

                next_pair = vis_g[['egfr', 'next_egfr', 'baseline_stage_num']].copy()
                next_pair['egfr'] = pd.to_numeric(next_pair['egfr'], errors='coerce')
                next_pair['next_egfr'] = pd.to_numeric(next_pair['next_egfr'], errors='coerce')
                next_pair = next_pair.dropna(subset=['egfr', 'next_egfr', 'baseline_stage_num'])
                next_pair = next_pair[(next_pair['egfr'] > 0) & (next_pair['next_egfr'] > 0)]
                next_total = int(len(next_pair))
                if next_total > 0:
                    next_goal = self._is_egfr_goal_achieved(next_pair['next_egfr'], next_pair['baseline_stage_num'])
                    next_achieved = int(np.sum(next_goal))
                    next_rate = float(next_achieved / next_total * 100.0) if next_total > 0 else 0.0
                else:
                    next_achieved = 0
                    next_rate = 0.0

                per_group[concordant] = {
                    'patient_count': patient_count,
                    'final_total': final_total,
                    'next_total': next_total,
                    'final_achieved': final_achieved,
                    'final_rate': final_rate,
                    'next_achieved': next_achieved,
                    'next_rate': next_rate,
                }

            low_data = per_group.get('Low', {})
            high_data = per_group.get('High', {})

            final_diff = np.nan
            next_diff = np.nan
            final_pvalue = np.nan
            next_pvalue = np.nan

            final_high_total = int(high_data.get('final_total', 0))
            final_low_total = int(low_data.get('final_total', 0))
            final_high_achieved = int(high_data.get('final_achieved', 0))
            final_low_achieved = int(low_data.get('final_achieved', 0))

            if final_high_total > 0 and final_low_total > 0:
                final_diff = float(high_data.get('final_rate', 0.0) - low_data.get('final_rate', 0.0))
                contingency_final = np.array([
                    [final_high_achieved, final_high_total - final_high_achieved],
                    [final_low_achieved, final_low_total - final_low_achieved]
                ])
                try:
                    if np.all(contingency_final >= 0) and np.sum(contingency_final) > 0:
                        if np.any(contingency_final == 0):
                            try:
                                from scipy.stats import fisher_exact
                                _, final_pvalue = fisher_exact(contingency_final)
                            except Exception:
                                final_pvalue = np.nan
                        else:
                            _, final_pvalue = stats.chi2_contingency(contingency_final, correction=True)[:2]
                    else:
                        final_pvalue = np.nan
                except (ValueError, ZeroDivisionError):
                    try:
                        from scipy.stats import fisher_exact
                        _, final_pvalue = fisher_exact(contingency_final)
                    except Exception:
                        final_pvalue = np.nan

            next_high_total = int(high_data.get('next_total', 0))
            next_low_total = int(low_data.get('next_total', 0))
            next_high_achieved = int(high_data.get('next_achieved', 0))
            next_low_achieved = int(low_data.get('next_achieved', 0))

            if next_high_total > 0 and next_low_total > 0:
                next_diff = float(high_data.get('next_rate', 0.0) - low_data.get('next_rate', 0.0))
                contingency_next = np.array([
                    [next_high_achieved, next_high_total - next_high_achieved],
                    [next_low_achieved, next_low_total - next_low_achieved]
                ])
                try:
                    if np.all(contingency_next >= 0) and np.sum(contingency_next) > 0:
                        if np.any(contingency_next == 0):
                            try:
                                from scipy.stats import fisher_exact
                                _, next_pvalue = fisher_exact(contingency_next)
                            except Exception:
                                next_pvalue = np.nan
                        else:
                            _, next_pvalue = stats.chi2_contingency(contingency_next, correction=True)[:2]
                    else:
                        next_pvalue = np.nan
                except (ValueError, ZeroDivisionError):
                    try:
                        from scipy.stats import fisher_exact
                        _, next_pvalue = fisher_exact(contingency_next)
                    except Exception:
                        next_pvalue = np.nan

            for idx, concordant in enumerate(concordance_groups):
                g_data = per_group.get(concordant, {})
                patient_count = int(g_data.get('patient_count', 0))
                total_visits = int(g_data.get('next_total', 0))
                final_total = int(g_data.get('final_total', 0))
                final_achieved = int(g_data.get('final_achieved', 0))
                next_achieved = int(g_data.get('next_achieved', 0))

                final_rate_str = f"{float(g_data.get('final_rate', 0.0)):.2f}" if final_total > 0 else ""
                next_rate_str = f"{float(g_data.get('next_rate', 0.0)):.2f}" if total_visits > 0 else ""

                final_diff_str = f"{final_diff:.2f}" if concordant == 'High' and not pd.isna(final_diff) else ""
                next_diff_str = f"{next_diff:.2f}" if concordant == 'High' and not pd.isna(next_diff) else ""

                final_p_str = ""
                if concordant == 'High' and not pd.isna(final_pvalue):
                    final_p_str = "<0.001" if float(final_pvalue) < 0.001 else f"{float(final_pvalue):.3f}"

                next_p_str = ""
                if concordant == 'High' and not pd.isna(next_pvalue):
                    next_p_str = "<0.001" if float(next_pvalue) < 0.001 else f"{float(next_pvalue):.3f}"

                rows.append({
                    'CKD stage': stage if idx == 0 else '',
                    'Model concordance': concordant,
                    'Number of patients': patient_count,
                    'Number of visits': total_visits,
                    'Final visits - Counts': final_achieved,
                    'Final visits - Rate (%)': final_rate_str,
                    'Final visits - Difference': final_diff_str,
                    'Final visits - P': final_p_str,
                    'Next visits - Counts': next_achieved,
                    'Next visits - Rate (%)': next_rate_str,
                    'Next visits - Difference': next_diff_str,
                    'Next visits - P': next_p_str,
                })

        std_stages = [s for s in stage_list if s != 'All']
        stage_pat_totals = {s: int(len(df_bf[df_bf['baseline_stage'] == s])) for s in std_stages}
        stage_vis_totals = {s: int(len(df_visits[df_visits['baseline_stage'] == s])) for s in std_stages}
        tot_pat_all = sum(stage_pat_totals.values())
        tot_vis_all = sum(stage_vis_totals.values())

        if tot_pat_all > 0 and tot_vis_all > 0:
            w_pat = {s: stage_pat_totals[s] / tot_pat_all for s in std_stages}
            w_vis = {s: stage_vis_totals[s] / tot_vis_all for s in std_stages}

            std_fin_rate, std_fin_var = {}, {}
            std_nxt_rate, std_nxt_var = {}, {}
            std_pat_cnt, std_vis_cnt, std_fin_ach, std_nxt_ach = {}, {}, {}, {}

            for g in concordance_groups:
                f_num, f_wsum, f_var = 0.0, 0.0, 0.0
                n_num, n_wsum, n_var = 0.0, 0.0, 0.0
                p_cnt, v_cnt, fa_cnt, na_cnt = 0, 0, 0, 0

                for s in std_stages:
                    pat_sg = df_bf[(df_bf['baseline_stage'] == s) & (df_bf['concordance_group'] == g)]
                    vis_sg = df_visits[(df_visits['baseline_stage'] == s) & (df_visits['concordance_group'] == g)]
                    p_cnt += int(pat_sg['patient_id'].nunique())

                    fp = pat_sg[['baseline_egfr', 'final_egfr', 'baseline_stage_num']].dropna()
                    fp = fp[(fp['baseline_egfr'] > 0) & (fp['final_egfr'] > 0)]
                    if len(fp) > 0 and w_pat[s] > 0:
                        fg_hit = self._is_egfr_goal_achieved(fp['final_egfr'], fp['baseline_stage_num'])
                        p_hat = float(np.mean(fg_hit))
                        fa_cnt += int(np.sum(fg_hit))
                        f_num += w_pat[s] * p_hat
                        f_wsum += w_pat[s]
                        f_var += (w_pat[s] ** 2) * (p_hat * (1.0 - p_hat) / len(fp))

                    np_df = vis_sg[['egfr', 'next_egfr', 'baseline_stage_num']].copy()
                    np_df['egfr'] = pd.to_numeric(np_df['egfr'], errors='coerce')
                    np_df['next_egfr'] = pd.to_numeric(np_df['next_egfr'], errors='coerce')
                    np_df = np_df.dropna()
                    np_df = np_df[(np_df['egfr'] > 0) & (np_df['next_egfr'] > 0)]
                    v_cnt += int(len(np_df))
                    if len(np_df) > 0 and w_vis[s] > 0:
                        ng_hit = self._is_egfr_goal_achieved(np_df['next_egfr'], np_df['baseline_stage_num'])
                        p_hat = float(np.mean(ng_hit))
                        na_cnt += int(np.sum(ng_hit))
                        n_num += w_vis[s] * p_hat
                        n_wsum += w_vis[s]
                        n_var += (w_vis[s] ** 2) * (p_hat * (1.0 - p_hat) / len(np_df))

                std_fin_rate[g] = (f_num / f_wsum * 100.0) if f_wsum > 0 else np.nan
                std_fin_var[g] = (f_var / (f_wsum ** 2) * 10000.0) if f_wsum > 0 else np.nan
                std_nxt_rate[g] = (n_num / n_wsum * 100.0) if n_wsum > 0 else np.nan
                std_nxt_var[g] = (n_var / (n_wsum ** 2) * 10000.0) if n_wsum > 0 else np.nan
                std_pat_cnt[g], std_vis_cnt[g], std_fin_ach[g], std_nxt_ach[g] = p_cnt, v_cnt, fa_cnt, na_cnt

            fin_diff_std = std_fin_rate.get('High', np.nan) - std_fin_rate.get('Low', np.nan)
            fin_se_std = np.sqrt(std_fin_var.get('High', np.nan) + std_fin_var.get('Low', np.nan))
            fin_p_std = float(2.0 * (1.0 - stats.norm.cdf(abs(fin_diff_std) / fin_se_std))) if (not pd.isna(fin_se_std) and fin_se_std > 0) else np.nan

            nxt_diff_std = std_nxt_rate.get('High', np.nan) - std_nxt_rate.get('Low', np.nan)
            nxt_se_std = np.sqrt(std_nxt_var.get('High', np.nan) + std_nxt_var.get('Low', np.nan))
            nxt_p_std = float(2.0 * (1.0 - stats.norm.cdf(abs(nxt_diff_std) / nxt_se_std))) if (not pd.isna(nxt_se_std) and nxt_se_std > 0) else np.nan

            for idx, concordant in enumerate(concordance_groups):
                rows.append({
                    'CKD stage': 'All (Stage-std)' if idx == 0 else '',
                    'Model concordance': concordant,
                    'Number of patients': std_pat_cnt[concordant],
                    'Number of visits': std_vis_cnt[concordant],
                    'Final visits - Counts': std_fin_ach[concordant],
                    'Final visits - Rate (%)': f"{std_fin_rate[concordant]:.2f}" if not pd.isna(std_fin_rate[concordant]) else "",
                    'Final visits - Difference': f"{fin_diff_std:.2f}" if concordant == 'High' and not pd.isna(fin_diff_std) else "",
                    'Final visits - P': ("<0.001" if fin_p_std < 0.001 else f"{fin_p_std:.3f}") if concordant == 'High' and not pd.isna(fin_p_std) else "",
                    'Next visits - Counts': std_nxt_ach[concordant],
                    'Next visits - Rate (%)': f"{std_nxt_rate[concordant]:.2f}" if not pd.isna(std_nxt_rate[concordant]) else "",
                    'Next visits - Difference': f"{nxt_diff_std:.2f}" if concordant == 'High' and not pd.isna(nxt_diff_std) else "",
                    'Next visits - P': ("<0.001" if nxt_p_std < 0.001 else f"{nxt_p_std:.3f}") if concordant == 'High' and not pd.isna(nxt_p_std) else "",
                })

        df_out = pd.DataFrame(rows, columns=[
            'CKD stage',
            'Model concordance',
            'Number of patients',
            'Number of visits',
            'Final visits - Counts',
            'Final visits - Rate (%)',
            'Final visits - Difference',
            'Final visits - P',
            'Next visits - Counts',
            'Next visits - Rate (%)',
            'Next visits - Difference',
            'Next visits - P',
        ])
        return df_out
    
    def export_manuscript_table2(self, df_policies: pd.DataFrame,
                                 save_csv_path: str = None,
                                 save_md_path: str = None) -> pd.DataFrame:
        """Execute export manuscript table2."""
        base_dir = self.results_dir if self.results_dir else os.path.dirname(
            self._get_save_path(EvaluationOutputPaths.get_egfr_goal_results_path())
        )
        if save_csv_path is None:
            save_csv_path = os.path.join(base_dir, 'Table_2.csv')
        if save_md_path is None:
            save_md_path = os.path.join(base_dir, 'Table_2.md')
        save_csv_path = ensure_dir(save_csv_path)
        save_md_path = ensure_dir(save_md_path)

        print("\nExporting manuscript Table 1 (Table_2.csv / Table_2.md)...")

        df_bf = self._build_patient_baseline_followup(df_policies)
        stage_values = df_bf['baseline_stage_num'].dropna()
        stage_values = stage_values[(stage_values > 0) & (stage_values <= 5)]
        available = set(int(x) for x in stage_values.unique()) if len(stage_values) > 0 else {1, 2, 3, 4}

        stage_specs = []
        for s in [1, 2, 3]:
            if s in available:
                stage_specs.append((s, str(s)))
        if 4 in available and 5 in available:
            stage_specs.append(('4-5', '4-5'))
        elif 4 in available:
            stage_specs.append(('4-5', '4'))
        elif 5 in available:
            stage_specs.append(('4-5', '5'))

        group_list = ['Low', 'Medium', 'High']

        def _fmt_p(p):
            if pd.isna(p):
                return ""
            return "<0.001" if float(p) < 0.001 else f"{float(p):.3f}"

        def _build_panel_rows(df_panel: pd.DataFrame, group_col: str, cohort_label: str):
            """Execute build panel rows."""
            panel_rows = []
            for stage_key, stage_label in stage_specs + [('Overall', 'Overall')]:
                sub = df_panel if stage_key == 'Overall' else df_panel[df_panel['baseline_stage'] == stage_key]

                ct_rows = []
                anova_groups = []
                group_stats = {}

                for g in group_list:
                    pat_g = sub[sub[group_col] == g]
                    pat_valid = pat_g[['final_egfr', 'baseline_stage_num']].copy()
                    pat_valid['final_egfr'] = pd.to_numeric(pat_valid['final_egfr'], errors='coerce')
                    pat_valid = pat_valid.dropna(subset=['final_egfr', 'baseline_stage_num'])
                    pat_valid = pat_valid[pat_valid['final_egfr'] > 0]
                    vals = pat_valid['final_egfr']
                    n_pat = int(len(vals))
                    n_hit = int(self._is_egfr_goal_achieved(vals, pat_valid['baseline_stage_num']).sum()) if n_pat > 0 else 0
                    rate = (n_hit / n_pat * 100.0) if n_pat > 0 else np.nan
                    mean_v = float(vals.mean()) if n_pat > 0 else np.nan
                    sd_v = float(vals.std(ddof=1)) if n_pat > 1 else (0.0 if n_pat == 1 else np.nan)
                    group_stats[g] = {
                        'n': n_pat,
                        'hit': n_hit,
                        'rate': rate,
                        'mean': mean_v,
                        'sd': sd_v,
                    }
                    if n_pat > 0:
                        ct_rows.append([n_hit, n_pat - n_hit])
                        anova_groups.append(vals.values)

                p_chi2 = np.nan
                if len(ct_rows) >= 2:
                    ct_arr = np.array(ct_rows)
                    try:
                        if np.all(ct_arr.sum(axis=0) > 0) and np.all(ct_arr.sum(axis=1) > 0):
                            _, p_chi2, _, _ = stats.chi2_contingency(ct_arr, correction=False)
                    except Exception:
                        p_chi2 = np.nan

                p_anova = np.nan
                if len(anova_groups) >= 2 and all(len(a) > 0 for a in anova_groups):
                    try:
                        _, p_anova = stats.f_oneway(*anova_groups)
                    except Exception:
                        p_anova = np.nan

                for idx, g in enumerate(group_list):
                    gs = group_stats[g]
                    panel_rows.append({
                        'Cohort': cohort_label,
                        'CKD stage': stage_label if idx == 0 else '',
                        'Physician–DDQN concordance': g,
                        'Number of patients': gs['n'],
                        'eGFR goal-achieving rate (%)': f"{gs['rate']:.2f}" if not pd.isna(gs['rate']) else '',
                        'P (goal-achieving rate)': _fmt_p(p_chi2) if idx == 0 else '',
                        'eGFR average level, Mean ± SD (mL/min/1.73 m²)': (
                            f"{gs['mean']:.2f} ± {gs['sd']:.2f}" if not pd.isna(gs['mean']) else ''
                        ),
                        'P (eGFR average level)': _fmt_p(p_anova) if idx == 0 else '',
                    })

            std_keys = [k for k, _ in stage_specs]
            stage_totals = {k: int((df_panel['baseline_stage'] == k).sum()) for k in std_keys}
            tot_panel = sum(stage_totals.values())
            w_panel = {}
            if tot_panel > 0:
                w_panel = {k: stage_totals[k] / tot_panel for k in std_keys}
                std_rate, std_rate_var = {}, {}
                std_mean, std_sd, std_mean_var = {}, {}, {}
                std_n = {}

                for g in group_list:
                    r_parts, m_parts = [], []
                    n_tot_g = 0
                    for k in std_keys:
                        pat_sg = df_panel[(df_panel['baseline_stage'] == k) & (df_panel[group_col] == g)]
                        vals = pd.to_numeric(pat_sg['final_egfr'], errors='coerce').dropna()
                        vals = vals[vals > 0]
                        n_sg = int(len(vals))
                        n_tot_g += n_sg
                        if n_sg > 0 and w_panel[k] > 0:
                            thr_k = self._egfr_goal_threshold_for_stage(k)
                            p_sg = float((vals > thr_k).mean())
                            r_parts.append((w_panel[k], p_sg, n_sg))
                            mu_sg = float(vals.mean())
                            sd_sg = float(vals.std(ddof=1)) if n_sg > 1 else 0.0
                            m_parts.append((w_panel[k], mu_sg, sd_sg, n_sg))
                    std_n[g] = n_tot_g
                    if r_parts:
                        ws = sum(x[0] for x in r_parts)
                        p_hat = sum((x[0] / ws) * x[1] for x in r_parts)
                        v_p = sum(((x[0] / ws) ** 2) * (x[1] * (1.0 - x[1]) / x[2]) for x in r_parts)
                        std_rate[g] = p_hat * 100.0
                        std_rate_var[g] = v_p * (100.0 ** 2)
                    else:
                        std_rate[g], std_rate_var[g] = np.nan, np.nan

                    if m_parts:
                        ws = sum(x[0] for x in m_parts)
                        mu_hat = sum((x[0] / ws) * x[1] for x in m_parts)
                        pooled_var = sum((x[0] / ws) * (x[2] ** 2 + (x[1] - mu_hat) ** 2) for x in m_parts)
                        var_mu = sum(((x[0] / ws) ** 2) * ((x[2] ** 2) / x[3]) for x in m_parts)
                        std_mean[g] = mu_hat
                        std_sd[g] = float(np.sqrt(max(pooled_var, 0.0)))
                        std_mean_var[g] = var_mu
                    else:
                        std_mean[g], std_sd[g], std_mean_var[g] = np.nan, np.nan, np.nan

                def _wald_3group_p(est_map, var_map):
                    valid_g = [g for g in group_list if not pd.isna(est_map.get(g)) and not pd.isna(var_map.get(g)) and var_map[g] > 0]
                    if len(valid_g) < 2:
                        return np.nan
                    w = np.array([1.0 / var_map[g] for g in valid_g])
                    y = np.array([est_map[g] for g in valid_g])
                    y_bar = float(np.sum(w * y) / np.sum(w))
                    q_stat = float(np.sum(w * (y - y_bar) ** 2))
                    return float(stats.chi2.sf(q_stat, df=len(valid_g) - 1))

                p_std_rate = _wald_3group_p(std_rate, std_rate_var)
                p_std_mean = _wald_3group_p(std_mean, std_mean_var)

                for idx, g in enumerate(group_list):
                    panel_rows.append({
                        'Cohort': cohort_label,
                        'CKD stage': 'Overall (Stage-standardized)' if idx == 0 else '',
                        'Physician–DDQN concordance': g,
                        'Number of patients': std_n[g],
                        'eGFR goal-achieving rate (%)': f"{std_rate[g]:.2f}" if not pd.isna(std_rate[g]) else '',
                        'P (goal-achieving rate)': _fmt_p(p_std_rate) if idx == 0 else '',
                        'eGFR average level, Mean ± SD (mL/min/1.73 m²)': (
                            f"{std_mean[g]:.2f} ± {std_sd[g]:.2f}" if not pd.isna(std_mean[g]) else ''
                        ),
                        'P (eGFR average level)': _fmt_p(p_std_mean) if idx == 0 else '',
                    })
            return panel_rows, w_panel, tot_panel

        def _prop_to_group_active(x: float) -> str:
            if pd.isna(x):
                return np.nan
            if x <= 33:
                return 'Low'
            if x <= 66:
                return 'Medium'
            return 'High'

        # Panel A: All patients
        n_all_pat = int(df_bf['patient_id'].nunique())
        all_label = f'All patients (N={n_all_pat})'
        all_rows, w_all, tot_all = _build_panel_rows(df_bf, 'concordance_group', all_label)

        # Panel B: Active-Rx cohort (excl. 0==0 visits)
        df_act_map = self._compute_active_rx_concordance(df_policies)
        df_act_bf = df_bf.merge(df_act_map, on='patient_id', how='inner').copy()
        df_act_bf['active_concordance_group'] = df_act_bf['active_concordance_proportion'].apply(_prop_to_group_active)
        n_act_pat = int(df_act_bf['patient_id'].nunique())
        act_label = f'Active-Rx excl. 0==0 (N={n_act_pat})'
        act_rows, w_act, tot_act = _build_panel_rows(df_act_bf, 'active_concordance_group', act_label) if n_act_pat > 0 else ([], {}, 0)

        rows = []
        for idx_r, r_all in enumerate(all_rows):
            r_act = act_rows[idx_r] if idx_r < len(act_rows) else {}
            rows.append({
                'CKD stage': r_all['CKD stage'],
                'Physician–DDQN concordance': r_all['Physician–DDQN concordance'],
                f'All (N={n_all_pat:,}) - n': r_all['Number of patients'],
                f'All (N={n_all_pat:,}) - eGFR goal rate (%)': r_all['eGFR goal-achieving rate (%)'],
                f'All (N={n_all_pat:,}) - P (rate)': r_all['P (goal-achieving rate)'],
                f'All (N={n_all_pat:,}) - eGFR Mean ± SD (mL/min/1.73 m²)': r_all['eGFR average level, Mean ± SD (mL/min/1.73 m²)'],
                f'All (N={n_all_pat:,}) - P (eGFR)': r_all['P (eGFR average level)'],
                f'Active-Rx (N={n_act_pat:,}) - n': r_act.get('Number of patients', ''),
                f'Active-Rx (N={n_act_pat:,}) - eGFR goal rate (%)': r_act.get('eGFR goal-achieving rate (%)', ''),
                f'Active-Rx (N={n_act_pat:,}) - P (rate)': r_act.get('P (goal-achieving rate)', ''),
                f'Active-Rx (N={n_act_pat:,}) - eGFR Mean ± SD (mL/min/1.73 m²)': r_act.get('eGFR average level, Mean ± SD (mL/min/1.73 m²)', ''),
                f'Active-Rx (N={n_act_pat:,}) - P (eGFR)': r_act.get('P (eGFR average level)', ''),
            })

        df_table2 = pd.DataFrame(rows)
        import csv as _csv
        top_header = [
            '', '',
            f'All patients (N={n_all_pat:,})', '', '', '', '',
            f'Active-Rx excl. 0==0 (N={n_act_pat:,})', '', '', '', '',
        ]
        sub_header = [
            'CKD stage', 'Physician–DDQN concordance',
            'n', 'eGFR goal rate (%)', 'P', 'eGFR Mean ± SD (mL/min/1.73 m²)', 'P',
            'n', 'eGFR goal rate (%)', 'P', 'eGFR Mean ± SD (mL/min/1.73 m²)', 'P',
        ]
        with open(save_csv_path, 'w', encoding='utf-8-sig', newline='') as f:
            writer = _csv.writer(f)
            writer.writerow(top_header)
            writer.writerow(sub_header)
            for idx_r, r_all in enumerate(all_rows):
                r_act = act_rows[idx_r] if idx_r < len(act_rows) else {}
                writer.writerow([
                    r_all['CKD stage'],
                    r_all['Physician–DDQN concordance'],
                    r_all['Number of patients'],
                    r_all['eGFR goal-achieving rate (%)'],
                    r_all['P (goal-achieving rate)'],
                    r_all['eGFR average level, Mean ± SD (mL/min/1.73 m²)'],
                    r_all['P (eGFR average level)'],
                    r_act.get('Number of patients', ''),
                    r_act.get('eGFR goal-achieving rate (%)', ''),
                    r_act.get('P (goal-achieving rate)', ''),
                    r_act.get('eGFR average level, Mean ± SD (mL/min/1.73 m²)', ''),
                    r_act.get('P (eGFR average level)', ''),
                ])

        md_lines = [
            "**Table 1. Short-term kidney outcomes stratified by physician–DDQN concordance across CKD stages (All patients vs. Active-treatment cohort excluding `0 == 0` visits).**",
            "",
            "<table>",
            "  <thead>",
            "    <tr>",
            "      <th rowspan=\"2\" align=\"left\">CKD stage</th>",
            "      <th rowspan=\"2\" align=\"left\">Concordance</th>",
            f"      <th colspan=\"5\" align=\"center\">All patients (N = {n_all_pat:,})</th>",
            f"      <th colspan=\"5\" align=\"center\">Active-Rx excl. 0 == 0 (N = {n_act_pat:,})</th>",
            "    </tr>",
            "    <tr>",
            "      <th align=\"right\">n</th>",
            "      <th align=\"right\">Goal rate (%)</th>",
            "      <th align=\"right\">P</th>",
            "      <th align=\"right\">eGFR, Mean ± SD</th>",
            "      <th align=\"right\">P</th>",
            "      <th align=\"right\">n</th>",
            "      <th align=\"right\">Goal rate (%)</th>",
            "      <th align=\"right\">P</th>",
            "      <th align=\"right\">eGFR, Mean ± SD</th>",
            "      <th align=\"right\">P</th>",
            "    </tr>",
            "  </thead>",
            "  <tbody>",
        ]
        for idx_r, r_all in enumerate(all_rows):
            r_act = act_rows[idx_r] if idx_r < len(act_rows) else {}
            stage_cell = f"<b>{r_all['CKD stage']}</b>" if r_all['CKD stage'] else ""
            p_all_r = str(r_all['P (goal-achieving rate)']).replace('<', '&lt;')
            p_all_e = str(r_all['P (eGFR average level)']).replace('<', '&lt;')
            p_act_r = str(r_act.get('P (goal-achieving rate)', '')).replace('<', '&lt;')
            p_act_e = str(r_act.get('P (eGFR average level)', '')).replace('<', '&lt;')
            md_lines.append(
                f"    <tr>"
                f"<td align=\"left\">{stage_cell}</td>"
                f"<td align=\"left\">{r_all['Physician–DDQN concordance']}</td>"
                f"<td align=\"right\">{r_all['Number of patients']}</td>"
                f"<td align=\"right\">{r_all['eGFR goal-achieving rate (%)']}</td>"
                f"<td align=\"right\">{p_all_r}</td>"
                f"<td align=\"right\">{r_all['eGFR average level, Mean ± SD (mL/min/1.73 m²)']}</td>"
                f"<td align=\"right\">{p_all_e}</td>"
                f"<td align=\"right\">{r_act.get('Number of patients', '')}</td>"
                f"<td align=\"right\">{r_act.get('eGFR goal-achieving rate (%)', '')}</td>"
                f"<td align=\"right\">{p_act_r}</td>"
                f"<td align=\"right\">{r_act.get('eGFR average level, Mean ± SD (mL/min/1.73 m²)', '')}</td>"
                f"<td align=\"right\">{p_act_e}</td>"
                f"</tr>"
            )
        md_lines.extend([
            "  </tbody>",
            "</table>",
        ])

        weight_desc_all = "; ".join(
            f"Stage {label}, {w_all[k] * 100.0:.2f}%"
            for k, label in stage_specs
            if tot_all > 0 and k in w_all
        )
        weight_desc_act = "; ".join(
            f"Stage {label}, {w_act[k] * 100.0:.2f}%"
            for k, label in stage_specs
            if tot_act > 0 and k in w_act
        )
        md_lines.extend([
            "",
            "Note: CKD, chronic kidney disease; DDQN, Double Deep Q-Network; eGFR, estimated glomerular filtration rate (mL/min/1.73 m²); SD, standard deviation. "
            "The eGFR goal-achieving rate was defined using baseline stage-specific thresholds at the end of follow-up: eGFR > 90 mL/min/1.73 m² for Stage 1, > 60 mL/min/1.73 m² for Stage 2, > 45 mL/min/1.73 m² for Stage 3, and > 30 mL/min/1.73 m² for Stage 4–5. "
            "In both cohorts, physician–DDQN concordance was categorized identically into Low (≤33%), Medium (33–66%), and High (>66%). "
            "`Active-Rx` restricts concordance calculation to active-treatment transitions (excluding visits where both physician and DDQN prescribed no drug, i.e., `0 == 0`) among patients with ≥1 such visit, while retaining each patient's true baseline CKD stage and end-of-follow-up eGFR. "
            "P values compare differences among the three concordance groups within each CKD stage and crude Overall (Pearson χ² test for goal-achieving rates; one-way ANOVA for mean eGFR levels). "
            f"`Overall (Stage-standardized)` reports directly baseline-stage-standardized rates and means weighted by each cohort's baseline CKD stage distribution (All: {weight_desc_all}; Active-Rx: {weight_desc_act}), compared across the three concordance groups using 2-df Wald χ² tests.",
            "",
        ])
        with open(save_md_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(md_lines))

        print(f"Saved manuscript Table 1 (All | Active-Rx) to: {save_csv_path} and {save_md_path}")
        return df_table2
    
    def export_egfr_average_levels_table_csv(self, df_policies: pd.DataFrame, save_path: str = None) -> pd.DataFrame:
        """Execute export egfr average levels table csv."""
        if save_path is None:
            save_path = self._get_save_path(EvaluationOutputPaths.get_egfr_average_results_path())
        save_path = ensure_dir(save_path)
        
        df_bf = self._build_patient_baseline_followup(df_policies)
        df_visits = df_policies.drop(columns=['baseline_stage', 'baseline_stage_num', 'concordance_group'], errors='ignore').copy()
        df_visits = df_visits.merge(
            df_bf[['patient_id', 'baseline_stage', 'baseline_stage_num', 'concordance_group']],
            on='patient_id',
            how='left'
        )

        stage_values = df_bf['baseline_stage_num'].dropna()
        stage_values = stage_values[(stage_values > 0) & (stage_values <= 5)]
        stage_list = [1, 2, 3, '4-5']
        if len(stage_values) > 0:
            available = set([int(x) for x in stage_values.unique()])
            stage_list = []
            for s in [1, 2, 3]:
                if s in available:
                    stage_list.append(s)
            if 4 in available or 5 in available:
                stage_list.append('4-5')
            stage_list = stage_list or [1, 2, 3, '4-5']

        stage_list = stage_list + ['All']

        group_list = ['Low', 'Medium', 'High']
        
        rows = []
        
        for stage in stage_list:
            if stage == 'All':
                stage_pat_df = df_bf
                stage_vis_df = df_visits
            else:
                stage_pat_df = df_bf[df_bf['baseline_stage'] == stage]
                stage_vis_df = df_visits[df_visits['baseline_stage'] == stage]
            
            final_vals_by_group = {}
            next_vals_by_group = {}
            group_counts = {}
            group_patients = {}
            
            for g in group_list:
                pat_g = stage_pat_df[stage_pat_df['concordance_group'] == g]
                vis_g = stage_vis_df[stage_vis_df['concordance_group'] == g]
                group_patients[g] = int(pat_g['patient_id'].nunique()) if 'patient_id' in pat_g.columns else 0
                group_counts[g] = int(len(vis_g))
                
                final_vals = pd.to_numeric(pat_g['final_egfr'], errors='coerce').dropna()
                final_vals = final_vals[final_vals > 0]
                
                next_vals = pd.to_numeric(vis_g['next_egfr'], errors='coerce').dropna()
                next_vals = next_vals[next_vals > 0]
                
                final_vals_by_group[g] = final_vals.astype(float)
                next_vals_by_group[g] = next_vals.astype(float)
            
            low_final = final_vals_by_group.get('Low', pd.Series(dtype=float))
            high_final = final_vals_by_group.get('High', pd.Series(dtype=float))
            low_next = next_vals_by_group.get('Low', pd.Series(dtype=float))
            high_next = next_vals_by_group.get('High', pd.Series(dtype=float))
            
            if len(low_final) > 0 and len(high_final) > 0:
                final_diff = float(high_final.mean() - low_final.mean())
            else:
                final_diff = np.nan
            
            if len(low_next) > 0 and len(high_next) > 0:
                next_diff = float(high_next.mean() - low_next.mean())
            else:
                next_diff = np.nan
            
            if len(low_final) >= 2 and len(high_final) >= 2:
                try:
                    final_p = float(stats.ttest_ind(high_final, low_final, equal_var=False, nan_policy='omit').pvalue)
                except Exception:
                    final_p = np.nan
            else:
                final_p = np.nan
            
            if len(low_next) >= 2 and len(high_next) >= 2:
                try:
                    next_p = float(stats.ttest_ind(high_next, low_next, equal_var=False, nan_policy='omit').pvalue)
                except Exception:
                    next_p = np.nan
            else:
                next_p = np.nan
            
            for idx, g in enumerate(group_list):
                final_vals = final_vals_by_group.get(g, pd.Series(dtype=float))
                next_vals = next_vals_by_group.get(g, pd.Series(dtype=float))
                
                final_count = int(len(final_vals))
                next_count = int(len(next_vals))
                
                if final_count > 0:
                    final_mean = float(final_vals.mean())
                    final_sd = float(final_vals.std(ddof=1)) if final_count > 1 else 0.0
                    final_mean_sd = f"{final_mean:.2f} ± {final_sd:.2f}"
                else:
                    final_mean_sd = ""
                
                if next_count > 0:
                    next_mean = float(next_vals.mean())
                    next_sd = float(next_vals.std(ddof=1)) if next_count > 1 else 0.0
                    next_mean_sd = f"{next_mean:.2f} ± {next_sd:.2f}"
                else:
                    next_mean_sd = ""
                
                if g == 'High' and not pd.isna(final_diff):
                    final_diff_str = f"{final_diff:.2f}"
                else:
                    final_diff_str = ""
                
                if g == 'High' and not pd.isna(next_diff):
                    next_diff_str = f"{next_diff:.2f}"
                else:
                    next_diff_str = ""
                
                if g == 'High' and not pd.isna(final_p):
                    final_p_str = "<0.001" if final_p < 0.001 else f"{final_p:.3f}"
                else:
                    final_p_str = ""
                
                if g == 'High' and not pd.isna(next_p):
                    next_p_str = "<0.001" if next_p < 0.001 else f"{next_p:.3f}"
                else:
                    next_p_str = ""
                
                rows.append({
                    'CKD stage': stage if idx == 0 else '',
                    'Model concordance': g,
                    'Number of patients': group_patients.get(g, 0),
                    'Number of visits': group_counts.get(g, 0),
                    'Final visits - Counts': final_count,
                    'Final visits - Mean ± SD': final_mean_sd,
                    'Final visits - Difference': final_diff_str,
                    'Final visits - P': final_p_str,
                    'Next visits - Counts': next_count,
                    'Next visits - Mean ± SD': next_mean_sd,
                    'Next visits - Difference': next_diff_str,
                    'Next visits - P': next_p_str,
                })
        
        std_stages = [s for s in stage_list if s != 'All']
        stage_pat_totals = {s: int(len(df_bf[df_bf['baseline_stage'] == s])) for s in std_stages}
        stage_vis_totals = {s: int(len(df_visits[df_visits['baseline_stage'] == s])) for s in std_stages}
        tot_pat_all = sum(stage_pat_totals.values())
        tot_vis_all = sum(stage_vis_totals.values())

        if tot_pat_all > 0 and tot_vis_all > 0:
            w_pat = {s: stage_pat_totals[s] / tot_pat_all for s in std_stages}
            w_vis = {s: stage_vis_totals[s] / tot_vis_all for s in std_stages}

            std_fin_mean, std_fin_sd, std_fin_var_mean, std_fin_n = {}, {}, {}, {}
            std_nxt_mean, std_nxt_sd, std_nxt_var_mean, std_nxt_n = {}, {}, {}, {}
            std_pat_cnt, std_vis_cnt = {}, {}

            for g in group_list:
                f_parts, n_parts = [], []
                p_cnt, v_cnt = 0, 0
                for s in std_stages:
                    pat_sg = df_bf[(df_bf['baseline_stage'] == s) & (df_bf['concordance_group'] == g)]
                    vis_sg = df_visits[(df_visits['baseline_stage'] == s) & (df_visits['concordance_group'] == g)]
                    p_cnt += int(pat_sg['patient_id'].nunique())
                    v_cnt += int(len(vis_sg))
                    fv = pd.to_numeric(pat_sg['final_egfr'], errors='coerce').dropna()
                    fv = fv[fv > 0]
                    if len(fv) > 0 and w_pat[s] > 0:
                        f_parts.append((w_pat[s], float(fv.mean()), float(fv.std(ddof=1)) if len(fv) > 1 else 0.0, len(fv)))
                    nv = pd.to_numeric(vis_sg['next_egfr'], errors='coerce').dropna()
                    nv = nv[nv > 0]
                    if len(nv) > 0 and w_vis[s] > 0:
                        n_parts.append((w_vis[s], float(nv.mean()), float(nv.std(ddof=1)) if len(nv) > 1 else 0.0, len(nv)))

                std_pat_cnt[g], std_vis_cnt[g] = p_cnt, v_cnt
                std_fin_n[g] = sum(x[3] for x in f_parts)
                std_nxt_n[g] = sum(x[3] for x in n_parts)

                if f_parts:
                    ws = sum(x[0] for x in f_parts)
                    mu = sum(x[0] * x[1] for x in f_parts) / ws
                    pooled_var = sum((x[0] / ws) * (x[2] ** 2 + (x[1] - mu) ** 2) for x in f_parts)
                    var_mu = sum(((x[0] / ws) ** 2) * ((x[2] ** 2) / x[3]) for x in f_parts)
                    std_fin_mean[g], std_fin_sd[g], std_fin_var_mean[g] = mu, float(np.sqrt(pooled_var)), var_mu
                else:
                    std_fin_mean[g], std_fin_sd[g], std_fin_var_mean[g] = np.nan, np.nan, np.nan

                if n_parts:
                    ws = sum(x[0] for x in n_parts)
                    mu = sum(x[0] * x[1] for x in n_parts) / ws
                    pooled_var = sum((x[0] / ws) * (x[2] ** 2 + (x[1] - mu) ** 2) for x in n_parts)
                    var_mu = sum(((x[0] / ws) ** 2) * ((x[2] ** 2) / x[3]) for x in n_parts)
                    std_nxt_mean[g], std_nxt_sd[g], std_nxt_var_mean[g] = mu, float(np.sqrt(pooled_var)), var_mu
                else:
                    std_nxt_mean[g], std_nxt_sd[g], std_nxt_var_mean[g] = np.nan, np.nan, np.nan

            f_diff_std = std_fin_mean.get('High', np.nan) - std_fin_mean.get('Low', np.nan)
            f_se_std = np.sqrt(std_fin_var_mean.get('High', np.nan) + std_fin_var_mean.get('Low', np.nan))
            f_p_std = float(2.0 * (1.0 - stats.norm.cdf(abs(f_diff_std) / f_se_std))) if (not pd.isna(f_se_std) and f_se_std > 0) else np.nan

            n_diff_std = std_nxt_mean.get('High', np.nan) - std_nxt_mean.get('Low', np.nan)
            n_se_std = np.sqrt(std_nxt_var_mean.get('High', np.nan) + std_nxt_var_mean.get('Low', np.nan))
            n_p_std = float(2.0 * (1.0 - stats.norm.cdf(abs(n_diff_std) / n_se_std))) if (not pd.isna(n_se_std) and n_se_std > 0) else np.nan

            for idx, g in enumerate(group_list):
                rows.append({
                    'CKD stage': 'All (Stage-std)' if idx == 0 else '',
                    'Model concordance': g,
                    'Number of patients': std_pat_cnt[g],
                    'Number of visits': std_vis_cnt[g],
                    'Final visits - Counts': std_fin_n[g],
                    'Final visits - Mean ± SD': f"{std_fin_mean[g]:.2f} ± {std_fin_sd[g]:.2f}" if not pd.isna(std_fin_mean[g]) else "",
                    'Final visits - Difference': f"{f_diff_std:.2f}" if g == 'High' and not pd.isna(f_diff_std) else "",
                    'Final visits - P': ("<0.001" if f_p_std < 0.001 else f"{f_p_std:.3f}") if g == 'High' and not pd.isna(f_p_std) else "",
                    'Next visits - Counts': std_nxt_n[g],
                    'Next visits - Mean ± SD': f"{std_nxt_mean[g]:.2f} ± {std_nxt_sd[g]:.2f}" if not pd.isna(std_nxt_mean[g]) else "",
                    'Next visits - Difference': f"{n_diff_std:.2f}" if g == 'High' and not pd.isna(n_diff_std) else "",
                    'Next visits - P': ("<0.001" if n_p_std < 0.001 else f"{n_p_std:.3f}") if g == 'High' and not pd.isna(n_p_std) else "",
                })

        df_out = pd.DataFrame(rows, columns=[
            'CKD stage',
            'Model concordance',
            'Number of patients',
            'Number of visits',
            'Final visits - Counts',
            'Final visits - Mean ± SD',
            'Final visits - Difference',
            'Final visits - P',
            'Next visits - Counts',
            'Next visits - Mean ± SD',
            'Next visits - Difference',
            'Next visits - P',
        ])
        
        df_out.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"Saved mean eGFR summary CSV to: {save_path}")
        return df_out
    
    def plot_guideline_medication_use_by_concordance(self, df_policies: pd.DataFrame, save_path: str = None) -> pd.DataFrame:
        """Execute plot guideline medication use by concordance."""
        if save_path is None:
            save_path = self._get_save_path(EvaluationOutputPaths.get_medication_concordance_path())
        save_path = ensure_dir(save_path)

        df_visits = df_policies.copy()

        needed_cols = [
            'dm', 'ualb', 'proteinuria_dipstick_grade', 'proteinuria_dipstick_grade_raw',
            'k', 'k_raw', 'prior_hf', 'hf', 'history_rasi', 'claim_has_protein',
        ]
        attach_cols = [c for c in needed_cols if c not in df_visits.columns and c in self.df.columns]
        if len(attach_cols) > 0 and 'cre_date' in self.df.columns and 'pid' in self.df.columns:
            src = self.df[['pid', 'cre_date'] + attach_cols].copy()
            src['cre_date'] = pd.to_datetime(src['cre_date'], errors='coerce')
            src = src.sort_values(['pid', 'cre_date'])
            src['_visit_idx'] = src.groupby('pid').cumcount()
            df_visits = df_visits.merge(
                src[['pid', '_visit_idx'] + attach_cols],
                left_on=['patient_id', 'visit_idx'],
                right_on=['pid', '_visit_idx'],
                how='left'
            )
            df_visits = df_visits.drop(columns=['pid', '_visit_idx'], errors='ignore')

        for c in needed_cols:
            if c not in df_visits.columns:
                df_visits[c] = np.nan

        dm = pd.to_numeric(df_visits['dm'], errors='coerce').fillna(0).astype(int)
        hf_src = df_visits['prior_hf'] if df_visits['prior_hf'].notna().any() else df_visits['hf']
        hf = pd.to_numeric(hf_src, errors='coerce').fillna(0).astype(int)
        dip = pd.to_numeric(
            df_visits['proteinuria_dipstick_grade_raw'].combine_first(df_visits['proteinuria_dipstick_grade']),
            errors='coerce',
        )
        ualb_bin = pd.to_numeric(df_visits['ualb'], errors='coerce').fillna(0).astype(int)
        k_val = pd.to_numeric(df_visits['k_raw'].combine_first(df_visits['k']), errors='coerce')
        hist_rasi = pd.to_numeric(df_visits['history_rasi'], errors='coerce').fillna(0).astype(int)
        egfr_val = pd.to_numeric(df_visits['egfr'], errors='coerce')

        protein_ge_1plus = (dip >= 1.0) | (dip.isna() & (ualb_bin >= 1))
        protein_ge_2plus = (dip >= 2.0)
        protein_le_1plus = (dip <= 1.0) | (dip.isna() & (ualb_bin == 0))

        df_visits['_rasi_eligible'] = (egfr_val >= 15.0) & protein_ge_1plus
        df_visits['_sglt2i_eligible'] = (
            ((dm == 1) & (egfr_val >= 20.0)) |
            ((egfr_val >= 20.0) & (protein_ge_2plus | (hf == 1))) |
            ((egfr_val >= 20.0) & (egfr_val <= 45.0) & protein_le_1plus)
        )
        df_visits['_mra_eligible'] = (
            (dm == 1) &
            (egfr_val > 25.0) &
            (k_val >= 3.5) & (k_val <= 5.0) &
            protein_ge_1plus &
            (hist_rasi == 1)
        )

        concordant = (
            (df_visits['physician_mra'] == df_visits['dqn_mra'].astype(int)) &
            (df_visits['physician_sglt2i'] == df_visits['dqn_sglt2i'].astype(int)) &
            (df_visits['physician_rasi'] == df_visits['dqn_rasi'].astype(int))
        ).astype(int)

        patient_stats = (
            df_visits.assign(_concordant=concordant)
            .groupby('patient_id')
            .agg(total_visits=('_concordant', 'size'), concordant_visits=('_concordant', 'sum'))
            .reset_index()
        )
        patient_stats = patient_stats[patient_stats['total_visits'] >= self.min_visits_for_concordance].copy()
        if len(patient_stats) == 0:
            print("Warning: insufficient patient visits to plot GDMT medication rate curves")
            return pd.DataFrame()

        patient_stats['concordance_proportion'] = patient_stats['concordant_visits'] / patient_stats['total_visits'] * 100.0

        bins = [0, 20, 40, 60, 80, 100]
        labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
        patient_stats['concordance_group'] = pd.cut(
            patient_stats['concordance_proportion'], bins=bins, labels=labels, include_lowest=True
        )

        df_visits = df_visits.merge(
            patient_stats[['patient_id', 'concordance_group']],
            on='patient_id',
            how='inner'
        )

        x_positions = [10, 30, 50, 70, 90]

        def _group_rate(df_sub: pd.DataFrame, elig_col: str, drug_col: str) -> Tuple[float, int]:
            sub = df_sub[df_sub[elig_col].astype(bool)]
            denom = int(len(sub))
            if denom == 0:
                return np.nan, 0
            return float(sub[drug_col].mean() * 100), denom

        plot_rows = []
        series_map = {
            'MRA': ('_mra_eligible', 'physician_mra'),
            'SGLT2i': ('_sglt2i_eligible', 'physician_sglt2i'),
            'RASi': ('_rasi_eligible', 'physician_rasi'),
        }

        y_values = {k: [] for k in series_map.keys()}
        n_values = {k: [] for k in series_map.keys()}

        for lab in labels:
            df_g = df_visits[df_visits['concordance_group'] == lab]
            for drug_name, (elig_col, drug_col) in series_map.items():
                rate, denom = _group_rate(df_g, elig_col, drug_col)
                y_values[drug_name].append(rate)
                n_values[drug_name].append(denom)
                plot_rows.append({
                    'concordance_group': lab,
                    'drug': drug_name,
                    'eligible_visits': denom,
                    'physician_use_rate_pct': rate,
                })
        
        df_plot = pd.DataFrame(plot_rows)
        x_map = dict(zip(labels, x_positions))
        df_xy = df_plot.copy()
        df_xy['x'] = df_xy['concordance_group'].map(x_map)
        df_xy['y'] = df_xy['physician_use_rate_pct']
        for drug_name in ['MRA', 'SGLT2i', 'RASi']:
            sub = df_xy[df_xy['drug'] == drug_name].sort_values('x')
            if len(sub) == 0:
                continue
            self._append_concordance_xy(
                plot_key='guideline_medication_use_by_concordance',
                series_key=drug_name,
                x=sub['x'],
                y=sub['y'],
                concordance_group=sub['concordance_group'],
                eligible_visits=sub['eligible_visits'],
            )
        csv_path = self.export_concordance_plots_xy_csv()
        print(f"Updated concordance XY source CSV: {csv_path}")
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(x_positions, y_values['MRA'], marker='o', linewidth=2.2, label='MRA')
        ax.plot(x_positions, y_values['SGLT2i'], marker='o', linewidth=2.2, label='SGLT2i')
        ax.plot(x_positions, y_values['RASi'], marker='o', linewidth=2.2, label='RASi')

        ax.set_xlabel('Model-concordant proportion', fontsize=13, fontweight='bold')
        ax.set_ylabel('Guideline directed medical therapy', fontsize=13, fontweight='bold')
        ax.set_xlim(-5, 105)
        all_y = []
        for drug_name in ['MRA', 'SGLT2i', 'RASi']:
            all_y.extend([v for v in y_values.get(drug_name, []) if not pd.isna(v)])
        if len(all_y) == 0:
            y_min, y_max = 0, 100
        else:
            y_data_min = float(np.min(all_y))
            y_data_max = float(np.max(all_y))
            pad = max(3.0, (y_data_max - y_data_min) * 0.12)
            y_min = max(0.0, y_data_min - pad)
            y_max = min(100.0, y_data_max + pad)
            y_min = float(np.floor(y_min / 10.0) * 10.0)
            y_max = float(np.ceil(y_max / 10.0) * 10.0)
            if y_max <= y_min:
                y_max = min(100.0, y_min + 10.0)
        ax.set_ylim(y_min, y_max)
        y_range = y_max - y_min
        y_step = 20 if y_range >= 60 else 10
        ax.set_yticks(list(np.arange(y_min, y_max + 0.1, y_step)))
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
        ax.legend(fontsize=11, loc='best', frameon=True, fancybox=True, shadow=True, framealpha=0.95)
        
        plt.tight_layout(h_pad=1.6)
        save_plot(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved GDMT medication rate plot to: {save_path}")
        
        for drug_name in ['MRA', 'SGLT2i', 'RASi']:
            counts_str = ", ".join([f"{labels[i]}:n={n_values[drug_name][i]}" for i in range(len(labels))])
            print(f"  {drug_name} eligible visits: {counts_str}")
        
        plt.close()
        return df_plot
    
    @staticmethod
    def _compute_active_rx_concordance(df_policies: pd.DataFrame) -> pd.DataFrame:
        """Execute compute active rx concordance."""
        df = df_policies.copy()
        phys_cnt = (
            pd.to_numeric(df['physician_mra'], errors='coerce').fillna(0).astype(int)
            + pd.to_numeric(df['physician_sglt2i'], errors='coerce').fillna(0).astype(int)
            + pd.to_numeric(df['physician_rasi'], errors='coerce').fillna(0).astype(int)
        )
        dqn_cnt = (
            pd.to_numeric(df['dqn_mra'], errors='coerce').fillna(0).astype(int)
            + pd.to_numeric(df['dqn_sglt2i'], errors='coerce').fillna(0).astype(int)
            + pd.to_numeric(df['dqn_rasi'], errors='coerce').fillna(0).astype(int)
        )
        df['_is_double_zero'] = (phys_cnt == 0) & (dqn_cnt == 0)
        df['_is_concordant'] = (
            (pd.to_numeric(df['physician_mra'], errors='coerce').fillna(0).astype(int)
             == pd.to_numeric(df['dqn_mra'], errors='coerce').fillna(0).astype(int))
            & (pd.to_numeric(df['physician_sglt2i'], errors='coerce').fillna(0).astype(int)
               == pd.to_numeric(df['dqn_sglt2i'], errors='coerce').fillna(0).astype(int))
            & (pd.to_numeric(df['physician_rasi'], errors='coerce').fillna(0).astype(int)
               == pd.to_numeric(df['dqn_rasi'], errors='coerce').fillna(0).astype(int))
        )
        df_act = df[~df['_is_double_zero']].copy()
        if len(df_act) == 0:
            return pd.DataFrame(columns=[
                'patient_id', 'active_total_visits', 'active_concordant_visits', 'active_concordance_proportion'
            ])
        grp = df_act.groupby('patient_id', sort=False)['_is_concordant'].agg(['count', 'sum']).reset_index()
        grp.columns = ['patient_id', 'active_total_visits', 'active_concordant_visits']
        grp['active_concordance_proportion'] = (grp['active_concordant_visits'] / grp['active_total_visits']) * 100.0
        return grp

    def _compute_binned_egfr_curves(self, df_sub: pd.DataFrame, concordance_col: str = 'concordance_proportion'):
        """Execute compute binned egfr curves."""
        bins = [0, 20, 40, 60, 80, 100]
        labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
        x_positions = [10, 30, 50, 70, 90]
        df_c = df_sub.copy()
        df_c['concordance_group'] = pd.cut(df_c[concordance_col], bins=bins, labels=labels, include_lowest=True)

        group_stats = df_c.groupby('concordance_group')['goal_achieving_rate'].agg(['mean', 'std', 'count', 'sem'])
        egfr_stats = df_c.groupby('concordance_group')['final_egfr'].agg(['mean', 'count'])

        standard_stages = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Stage 5']
        stage_counts_all = (
            df_c[df_c['primary_stage'].isin(standard_stages)]
            .groupby('primary_stage')['patient_id']
            .nunique()
        )
        total_stage_n = int(stage_counts_all.sum())
        stage_weights = {
            s: (stage_counts_all.get(s, 0) / total_stage_n) if total_stage_n > 0 else 0.0
            for s in standard_stages
        }

        std_means_by_group, std_sems_by_group, std_egfr_by_group, std_egfr_sems_by_group = {}, {}, {}, {}
        for g in labels:
            g_df = df_c[df_c['concordance_group'] == g]
            if len(g_df) == 0 or total_stage_n == 0:
                std_means_by_group[g] = np.nan
                std_sems_by_group[g] = np.nan
                std_egfr_by_group[g] = np.nan
                std_egfr_sems_by_group[g] = np.nan
                continue
            st_stats = g_df[g_df['primary_stage'].isin(standard_stages)].groupby('primary_stage')['goal_achieving_rate'].agg(['mean', 'std', 'count'])
            st_egfr = g_df[g_df['primary_stage'].isin(standard_stages)].groupby('primary_stage')['final_egfr'].agg(['mean', 'std', 'count'])
            num, var_num, w_sum = 0.0, 0.0, 0.0
            eg_num, eg_var_num, eg_w = 0.0, 0.0, 0.0
            for s in standard_stages:
                w = stage_weights.get(s, 0.0)
                if w == 0:
                    continue
                if s in st_stats.index and int(st_stats.loc[s, 'count']) > 0:
                    c_s = int(st_stats.loc[s, 'count'])
                    m_s = float(st_stats.loc[s, 'mean'])
                    sd_s = float(st_stats.loc[s, 'std']) if not pd.isna(st_stats.loc[s, 'std']) else 0.0
                    sem_s = (sd_s / np.sqrt(c_s)) if c_s > 0 else 0.0
                    num += w * m_s
                    var_num += (w ** 2) * (sem_s ** 2)
                    w_sum += w
                if s in st_egfr.index and int(st_egfr.loc[s, 'count']) > 0:
                    ce_s = int(st_egfr.loc[s, 'count'])
                    me_s = float(st_egfr.loc[s, 'mean'])
                    sde_s = float(st_egfr.loc[s, 'std']) if not pd.isna(st_egfr.loc[s, 'std']) else 0.0
                    seme_s = (sde_s / np.sqrt(ce_s)) if ce_s > 0 else 0.0
                    eg_num += w * me_s
                    eg_var_num += (w ** 2) * (seme_s ** 2)
                    eg_w += w
            std_means_by_group[g] = (num / w_sum) if w_sum > 0 else np.nan
            std_sems_by_group[g] = (np.sqrt(var_num) / w_sum) if w_sum > 0 else np.nan
            std_egfr_by_group[g] = (eg_num / eg_w) if eg_w > 0 else np.nan
            std_egfr_sems_by_group[g] = (np.sqrt(eg_var_num) / eg_w) if eg_w > 0 else np.nan

        out = {
            'x': [], 'bins': [], 'counts': [],
            'std_rate': [], 'std_sem': [],
            'crude_rate': [], 'crude_sem': [],
            'std_egfr': [], 'std_egfr_sem': [], 'crude_egfr': [],
        }
        for i, lab in enumerate(labels):
            cnt = int(group_stats.loc[lab, 'count']) if lab in group_stats.index else 0
            sr = std_means_by_group.get(lab, np.nan)
            if cnt <= 0 or pd.isna(sr):
                continue
            cr = float(group_stats.loc[lab, 'mean'])
            csem = group_stats.loc[lab, 'sem']
            if pd.isna(csem) or csem == 0:
                sd_v = group_stats.loc[lab, 'std']
                csem = (sd_v / np.sqrt(cnt)) if (cnt > 0 and not pd.isna(sd_v)) else 0.0
            out['x'].append(x_positions[i])
            out['bins'].append(lab)
            out['counts'].append(cnt)
            out['std_rate'].append(float(sr))
            out['std_sem'].append(float(std_sems_by_group.get(lab, 0.0)))
            out['crude_rate'].append(cr)
            out['crude_sem'].append(float(csem))
            out['std_egfr'].append(float(std_egfr_by_group.get(lab, np.nan)))
            out['std_egfr_sem'].append(float(std_egfr_sems_by_group.get(lab, 0.0)))
            out['crude_egfr'].append(
                float(egfr_stats.loc[lab, 'mean']) if (lab in egfr_stats.index and int(egfr_stats.loc[lab, 'count']) > 0) else np.nan
            )
        return out

    def plot_concordance_relationship(self, df_policies: pd.DataFrame,
                                     save_path: str = None):
        """Execute plot concordance relationship."""
        if save_path is None:
            save_path = self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_path())
        save_path = ensure_dir(save_path)
        print("\nGenerating Figure 4 concordance vs short-term eGFR outcomes...")

        visit_counts = df_policies.groupby('patient_id').size()
        eligible_pids = set(visit_counts[visit_counts >= self.min_visits_for_concordance].index)
        df_bf = self._build_patient_baseline_followup(df_policies)
        df_bf = df_bf[df_bf['patient_id'].isin(eligible_pids)].copy()
        df_bf = df_bf.dropna(subset=['baseline_egfr', 'final_egfr', 'baseline_stage_num', 'concordance_proportion'])
        df_bf = df_bf[(df_bf['baseline_egfr'] > 0) & (df_bf['final_egfr'] > 0)].copy()

        patient_concordance = []
        for _, row in df_bf.iterrows():
            base_e = float(row['baseline_egfr'])
            fin_e = float(row['final_egfr'])
            st_num = int(row['baseline_stage_num'])
            achieved = (fin_e > self._egfr_goal_threshold_for_stage(st_num))
            patient_concordance.append({
                'patient_id': row['patient_id'],
                'concordance_proportion': float(row['concordance_proportion']),
                'goal_achieving_rate': 100.0 if achieved else 0.0,
                'primary_stage': f'Stage {st_num}',
                'initial_egfr': base_e,
                'final_egfr': fin_e,
            })

        df_concordance = pd.DataFrame(patient_concordance)
        if len(df_concordance) == 0:
            print("Warning: insufficient data to generate concordance plot")
            return

        all_res = self._compute_binned_egfr_curves(df_concordance, 'concordance_proportion')
        if len(all_res['x']) == 0:
            print("Warning: no valid data points available for plotting")
            return

        df_act_map = self._compute_active_rx_concordance(df_policies)
        df_act_conc = df_concordance.merge(df_act_map, on='patient_id', how='inner')
        act_res = self._compute_binned_egfr_curves(df_act_conc, 'active_concordance_proportion') if len(df_act_conc) > 0 else {'x': []}

        base_dir = self.results_dir if self.results_dir else os.path.dirname(save_path)
        src_csv_fig4 = os.path.join(base_dir, 'Figure_4_continuous_egfr_fit_data.csv')
        self.plot_concordance_continuous_scatter_fit(
            df_policies, save_path=save_path, source_csv_path=src_csv_fig4
        )
        print(f"Saved Figure 4 concordance relationship plot to: {save_path}")
        print(f"  All patients: {len(df_concordance)} | Active-Rx patients (excl. 0==0): {len(df_act_conc)}")
        for x, b, c, sr, ss, cr, se, ce in zip(
            all_res['x'], all_res['bins'], all_res['counts'],
            all_res['std_rate'], all_res['std_sem'], all_res['crude_rate'],
            all_res['std_egfr'], all_res['crude_egfr']
        ):
            print(f"    [All]       {b}: n={c}, stage-std={sr:.2f}% ± {1.96*ss:.2f}%, crude={cr:.2f}%, std_eGFR={se:.2f}, crude_eGFR={ce:.2f}")
        if len(act_res['x']) > 0:
            for x, b, c, sr, ss, cr, se, ce in zip(
                act_res['x'], act_res['bins'], act_res['counts'],
                act_res['std_rate'], act_res['std_sem'], act_res['crude_rate'],
                act_res['std_egfr'], act_res['crude_egfr']
            ):
                print(f"    [Active-Rx] {b}: n={c}, stage-std={sr:.2f}% ± {1.96*ss:.2f}%, crude={cr:.2f}%, std_eGFR={se:.2f}, crude_eGFR={ce:.2f}")

        self._append_concordance_xy(
            plot_key='concordance_relationship',
            series_key='final_egfr_goal_achieving_rate_stage_std_pct',
            x=all_res['x'], y=all_res['std_rate'], concordance_group=all_res['bins'],
            n=all_res['counts'], sem=all_res['std_sem'],
            ci95_half_width=[1.96 * s for s in all_res['std_sem']],
        )
        self._append_concordance_xy(
            plot_key='concordance_relationship',
            series_key='final_egfr_goal_achieving_rate_crude_pct',
            x=all_res['x'], y=all_res['crude_rate'], concordance_group=all_res['bins'],
            n=all_res['counts'], sem=all_res['crude_sem'],
            ci95_half_width=[1.96 * s for s in all_res['crude_sem']],
        )
        self._append_concordance_xy(
            plot_key='concordance_relationship',
            series_key='final_egfr_stage_std_mean',
            x=all_res['x'], y=all_res['std_egfr'], concordance_group=all_res['bins'],
            n=all_res['counts'],
        )
        self._append_concordance_xy(
            plot_key='concordance_relationship',
            series_key='final_egfr_crude_mean',
            x=all_res['x'], y=all_res['crude_egfr'], concordance_group=all_res['bins'],
            n=all_res['counts'],
        )
        if len(act_res['x']) > 0:
            self._append_concordance_xy(
                plot_key='concordance_relationship',
                series_key='final_egfr_goal_achieving_rate_active_rx_stage_std_pct',
                x=act_res['x'], y=act_res['std_rate'], concordance_group=act_res['bins'],
                n=act_res['counts'], sem=act_res['std_sem'],
                ci95_half_width=[1.96 * s for s in act_res['std_sem']],
            )
            self._append_concordance_xy(
                plot_key='concordance_relationship',
                series_key='final_egfr_goal_achieving_rate_active_rx_crude_pct',
                x=act_res['x'], y=act_res['crude_rate'], concordance_group=act_res['bins'],
                n=act_res['counts'], sem=act_res['crude_sem'],
                ci95_half_width=[1.96 * s for s in act_res['crude_sem']],
            )
            self._append_concordance_xy(
                plot_key='concordance_relationship',
                series_key='final_egfr_active_rx_stage_std_mean',
                x=act_res['x'], y=act_res['std_egfr'], concordance_group=act_res['bins'],
                n=act_res['counts'],
            )
            self._append_concordance_xy(
                plot_key='concordance_relationship',
                series_key='final_egfr_active_rx_crude_mean',
                x=act_res['x'], y=act_res['crude_egfr'], concordance_group=act_res['bins'],
                n=act_res['counts'],
            )
        csv_path = self.export_concordance_plots_xy_csv()
        print(f"Updated concordance XY source CSV: {csv_path}")

    def plot_concordance_continuous_scatter_fit(self, df_policies: pd.DataFrame,
                                                save_path: str = None,
                                                source_csv_path: str = None,
                                                min_point_n: int = 5):
        """Execute plot concordance continuous scatter fit."""
        import patsy
        import statsmodels.formula.api as smf

        base_dir = self.results_dir if self.results_dir else os.path.dirname(
            self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_path())
        )
        if save_path is None:
            save_path = os.path.join(base_dir, 'Figure_S4_egfr_continuous_scatter_fit.png')
        if source_csv_path is None:
            source_csv_path = os.path.join(base_dir, 'Figure_S4_continuous_egfr_fit_data.csv')
        save_path = ensure_dir(save_path)
        source_csv_path = ensure_dir(source_csv_path)

        print("\nGenerating continuous concordance scatter and spline fit plot...")

        visit_counts = df_policies.groupby('patient_id').size()
        eligible_pids = set(visit_counts[visit_counts >= self.min_visits_for_concordance].index)
        df_bf = self._build_patient_baseline_followup(df_policies)
        df_bf = df_bf[df_bf['patient_id'].isin(eligible_pids)].copy()
        df_bf = df_bf.dropna(subset=['baseline_egfr', 'final_egfr', 'baseline_stage_num', 'concordance_proportion'])
        df_bf = df_bf[(df_bf['baseline_egfr'] > 0) & (df_bf['final_egfr'] > 0)].copy()
        if len(df_bf) == 0:
            print("Warning: no valid patient data; skipping continuous concordance plot")
            return

        df_bf['goal'] = self._is_egfr_goal_achieved(df_bf['final_egfr'], df_bf['baseline_stage_num']).astype(int)
        df_bf['stage'] = df_bf['baseline_stage_num'].astype(int).astype(str)

        df_act_map = self._compute_active_rx_concordance(df_policies)
        df_act = df_bf.merge(df_act_map, on='patient_id', how='inner').copy()

        def _fit_cohort_continuous(df_in: pd.DataFrame, x_col: str, cohort_key: str):
            d = df_in[['patient_id', 'final_egfr', 'goal', 'stage', x_col]].copy()
            d = d.rename(columns={x_col: 'x'})
            d['x'] = pd.to_numeric(d['x'], errors='coerce')
            d = d.dropna(subset=['x', 'final_egfr', 'goal', 'stage']).copy()
            stages_sorted = sorted(d['stage'].unique())
            w_map = d['stage'].value_counts(normalize=True).to_dict()

            st_e_mean = d.groupby('stage')['final_egfr'].transform('mean')
            st_g_mean = d.groupby('stage')['goal'].transform('mean')
            d['egfr_adj'] = d['final_egfr'] - st_e_mean + d['final_egfr'].mean()
            d['goal_adj'] = (d['goal'] - st_g_mean + d['goal'].mean()) * 100.0
            d['x_exact'] = d['x'].round(2)
            pts = d.groupby('x_exact', as_index=False).agg(
                n=('patient_id', 'count'),
                goal_adj=('goal_adj', 'mean'),
                egfr_adj=('egfr_adj', 'mean'),
                goal_crude=('goal', lambda s: float(s.mean()) * 100.0),
                egfr_crude=('final_egfr', 'mean'),
            )
            pts['goal_adj'] = np.clip(pts['goal_adj'], 0.0, 100.0)
            pts['egfr_adj'] = np.clip(pts['egfr_adj'], 0.0, 160.0)
            pts_plot = pts[pts['n'] >= min_point_n].copy()

            mod_lin_e = smf.ols('final_egfr ~ x + C(stage)', data=d).fit()
            mod_lin_g = smf.logit('goal ~ x + C(stage)', data=d).fit(disp=False)
            lin_e_beta10 = float(mod_lin_e.params['x'] * 10.0)
            lin_e_p = float(mod_lin_e.pvalues['x'])
            lin_g_or10 = float(np.exp(mod_lin_g.params['x'] * 10.0))
            lin_g_p = float(mod_lin_g.pvalues['x'])

            x_grid = np.linspace(0.0, 100.0, 101)
            cov_e = mod_lin_e.cov_params().values
            beta_e = mod_lin_e.params.values
            cov_g = mod_lin_g.cov_params().values
            beta_g = mod_lin_g.params.values

            Z_e_by_st, Z_g_by_st = {}, {}
            for st in stages_sorted:
                grid_df = pd.DataFrame({'x': x_grid, 'stage': [st] * len(x_grid)})
                Z_e_by_st[st] = np.asarray(patsy.build_design_matrices([mod_lin_e.model.data.design_info], grid_df)[0])
                Z_g_by_st[st] = np.asarray(patsy.build_design_matrices([mod_lin_g.model.data.design_info], grid_df)[0])

            Z_e_bar = sum(w_map[st] * Z_e_by_st[st] for st in stages_sorted)
            egfr_hat = Z_e_bar @ beta_e
            egfr_se = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', Z_e_bar, cov_e, Z_e_bar), 0.0))

            goal_hat = np.zeros(len(x_grid))
            G_bar = np.zeros_like(Z_g_by_st[stages_sorted[0]])
            for st in stages_sorted:
                eta = Z_g_by_st[st] @ beta_g
                p_st = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
                goal_hat += w_map[st] * p_st
                G_bar += (w_map[st] * (p_st * (1.0 - p_st)))[:, None] * Z_g_by_st[st]
            goal_se = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', G_bar, cov_g, G_bar), 0.0))

            return {
                'cohort': cohort_key,
                'n_total': int(len(d)),
                'pts_plot': pts_plot,
                'x_grid': x_grid,
                'goal_hat': goal_hat * 100.0,
                'goal_lo': np.clip((goal_hat - 1.96 * goal_se) * 100.0, 0.0, 100.0),
                'goal_hi': np.clip((goal_hat + 1.96 * goal_se) * 100.0, 0.0, 100.0),
                'egfr_hat': egfr_hat,
                'egfr_lo': egfr_hat - 1.96 * egfr_se,
                'egfr_hi': egfr_hat + 1.96 * egfr_se,
                'lin_g_or10': lin_g_or10,
                'lin_g_p': lin_g_p,
                'lin_e_beta10': lin_e_beta10,
                'lin_e_p': lin_e_p,
            }

        res_all = _fit_cohort_continuous(df_bf, 'concordance_proportion', 'All')
        res_act = _fit_cohort_continuous(df_act, 'active_concordance_proportion', 'Active-Rx') if len(df_act) > 0 else None

        df_bin_all = pd.DataFrame({
            'patient_id': df_bf['patient_id'],
            'concordance_proportion': df_bf['concordance_proportion'].astype(float),
            'goal_achieving_rate': df_bf['goal'].astype(float) * 100.0,
            'primary_stage': 'Stage ' + df_bf['baseline_stage_num'].astype(int).astype(str),
            'final_egfr': df_bf['final_egfr'].astype(float),
        })
        bin_all = self._compute_binned_egfr_curves(df_bin_all, 'concordance_proportion')
        bin_act = None
        if len(df_act) > 0:
            df_bin_act = pd.DataFrame({
                'patient_id': df_act['patient_id'],
                'active_concordance_proportion': df_act['active_concordance_proportion'].astype(float),
                'goal_achieving_rate': df_act['goal'].astype(float) * 100.0,
                'primary_stage': 'Stage ' + df_act['baseline_stage_num'].astype(int).astype(str),
                'final_egfr': df_act['final_egfr'].astype(float),
            })
            bin_act = self._compute_binned_egfr_curves(df_bin_act, 'active_concordance_proportion')

        def _fmt_p_inline(p):
            return '<0.001' if p < 0.001 else f'{p:.3f}'

        color_goal = '#e45756'
        color_egfr = '#4c78a8'
        color_fit = '#555555'
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 10.6))

        def _size_scale(n_arr):
            return 22.0 + 7.5 * np.sqrt(np.asarray(n_arr, dtype=float))

        from matplotlib.lines import Line2D

        # --- Panel (a): Final eGFR goal-achieving rate ---
        ax1.scatter(
            res_all['pts_plot']['x_exact'], res_all['pts_plot']['goal_adj'],
            s=_size_scale(res_all['pts_plot']['n']),
            facecolors=color_goal, edgecolors='white', linewidths=0.7, marker='o', alpha=0.30, zorder=2,
        )
        if res_act is not None:
            ax1.fill_between(res_act['x_grid'], res_act['goal_lo'], res_act['goal_hi'],
                             color=color_fit, alpha=0.12, zorder=3)
            ax1.plot(res_act['x_grid'], res_act['goal_hat'], color=color_fit, linestyle='-', linewidth=2.2, zorder=5)
        ax1.fill_between(res_all['x_grid'], res_all['goal_lo'], res_all['goal_hi'],
                         color=color_fit, alpha=0.06, zorder=2)
        ax1.plot(res_all['x_grid'], res_all['goal_hat'], color=color_fit, linestyle='--', dashes=(4, 2.2), linewidth=1.8, zorder=4)

        if bin_act is not None and len(bin_act['x']) > 0:
            act_x_shift = [xv + 1.4 for xv in bin_act['x']]
            ax1.errorbar(act_x_shift, bin_act['std_rate'], yerr=[1.96 * s for s in bin_act['std_sem']],
                         fmt='none', color=color_goal, alpha=0.52, capsize=4.0, capthick=1.4, elinewidth=1.4, zorder=6)
            ax1.plot(act_x_shift, bin_act['std_rate'], color=color_goal, linestyle='-', marker='o',
                     linewidth=2.1, markersize=6.8, alpha=0.95, markeredgecolor='white', markeredgewidth=1.1, zorder=7)
        if len(bin_all['x']) > 0:
            ax1.errorbar(bin_all['x'], bin_all['std_rate'], yerr=[1.96 * s for s in bin_all['std_sem']],
                         fmt='none', color=color_goal, alpha=0.38, capsize=3.6, capthick=1.2, elinewidth=1.2, zorder=5)
            ax1.plot(bin_all['x'], bin_all['std_rate'], color=color_goal, linestyle='--', dashes=(4, 2.2), marker='s',
                     linewidth=1.8, markersize=6.2, alpha=0.92, markerfacecolor='white',
                     markeredgecolor=color_goal, markeredgewidth=1.6, zorder=6)

        handles_a = []
        if res_act is not None:
            handles_a.append(Line2D([0], [0], color=color_goal, lw=2.1, ls='-', marker='o', markersize=6.5,
                                    markerfacecolor=color_goal, markeredgecolor='white', markeredgewidth=1.0,
                                    label='Active treatment — Binned'))
        handles_a.append(Line2D([0], [0], color=color_goal, lw=1.8, ls='--', dashes=(4, 2.2), marker='s', markersize=6.0,
                                markerfacecolor='white', markeredgecolor=color_goal, markeredgewidth=1.5,
                                label='All — Binned'))
        if res_act is not None:
            handles_a.append(Line2D([0], [0], color=color_fit, lw=2.2, ls='-',
                                    label='Active treatment — Linear fit'))
        handles_a.append(Line2D([0], [0], color=color_fit, lw=1.8, ls='--', dashes=(4, 2.2),
                                label='All — Linear fit'))
        ax1.legend(handles=handles_a, loc='lower right', fontsize=8.4, handlelength=3.4,
                   frameon=True, fancybox=True, shadow=True, framealpha=0.96)

        trend_txt_a = (
            f"Linear trend (stage-adjusted):\n"
            f"  Active treatment (N={res_act['n_total']:,}): OR = {res_act['lin_g_or10']:.3f} / +10%\n"
            f"  All (N={res_all['n_total']:,}): OR = {res_all['lin_g_or10']:.3f} / +10%"
        ) if res_act is not None else f"All (N={res_all['n_total']:,}): OR = {res_all['lin_g_or10']:.3f} / +10%"
        ax1.text(0.03, 0.96, trend_txt_a, transform=ax1.transAxes, ha='left', va='top', fontsize=8.5,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#cccccc', alpha=0.95), zorder=8)
        ax1.set_title('(a) Final eGFR goal-achieving rate', fontsize=12.5, fontweight='bold', pad=10, loc='left')
        ax1.set_xlabel('Model-concordant proportion (%)', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Final eGFR goal-achieving rate (stage-std, %)', fontsize=12, fontweight='bold')
        ax1.set_xlim(-4, 104)
        ax1.set_ylim(20, 105)
        ax1.set_xticks([0, 20, 40, 60, 80, 100])
        ax1.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=10.5)
        ax1.tick_params(axis='y', labelsize=10.5)
        ax1.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

        # --- Panel (b): Final eGFR level ---
        ax2.scatter(
            res_all['pts_plot']['x_exact'], res_all['pts_plot']['egfr_adj'],
            s=_size_scale(res_all['pts_plot']['n']),
            facecolors=color_egfr, edgecolors='white', linewidths=0.7, marker='o', alpha=0.30, zorder=2,
        )
        if res_act is not None:
            ax2.fill_between(res_act['x_grid'], res_act['egfr_lo'], res_act['egfr_hi'],
                             color=color_fit, alpha=0.12, zorder=3)
            ax2.plot(res_act['x_grid'], res_act['egfr_hat'], color=color_fit, linestyle='-', linewidth=2.2, zorder=5)
        ax2.fill_between(res_all['x_grid'], res_all['egfr_lo'], res_all['egfr_hi'],
                         color=color_fit, alpha=0.06, zorder=2)
        ax2.plot(res_all['x_grid'], res_all['egfr_hat'], color=color_fit, linestyle='--', dashes=(4, 2.2), linewidth=1.8, zorder=4)

        if bin_act is not None and len(bin_act['x']) > 0:
            act_x_shift = [xv + 1.4 for xv in bin_act['x']]
            ax2.errorbar(act_x_shift, bin_act['std_egfr'], yerr=[1.96 * s for s in bin_act['std_egfr_sem']],
                         fmt='none', color=color_egfr, alpha=0.52, capsize=4.0, capthick=1.4, elinewidth=1.4, zorder=6)
            ax2.plot(act_x_shift, bin_act['std_egfr'], color=color_egfr, linestyle='-', marker='o',
                     linewidth=2.1, markersize=6.8, alpha=0.95, markeredgecolor='white', markeredgewidth=1.1, zorder=7)
        if len(bin_all['x']) > 0:
            ax2.errorbar(bin_all['x'], bin_all['std_egfr'], yerr=[1.96 * s for s in bin_all['std_egfr_sem']],
                         fmt='none', color=color_egfr, alpha=0.38, capsize=3.6, capthick=1.2, elinewidth=1.2, zorder=5)
            ax2.plot(bin_all['x'], bin_all['std_egfr'], color=color_egfr, linestyle='--', dashes=(4, 2.2), marker='s',
                     linewidth=1.8, markersize=6.2, alpha=0.92, markerfacecolor='white',
                     markeredgecolor=color_egfr, markeredgewidth=1.6, zorder=6)

        handles_b = []
        if res_act is not None:
            handles_b.append(Line2D([0], [0], color=color_egfr, lw=2.1, ls='-', marker='o', markersize=6.5,
                                    markerfacecolor=color_egfr, markeredgecolor='white', markeredgewidth=1.0,
                                    label='Active treatment — Binned'))
        handles_b.append(Line2D([0], [0], color=color_egfr, lw=1.8, ls='--', dashes=(4, 2.2), marker='s', markersize=6.0,
                                markerfacecolor='white', markeredgecolor=color_egfr, markeredgewidth=1.5,
                                label='All — Binned'))
        if res_act is not None:
            handles_b.append(Line2D([0], [0], color=color_fit, lw=2.2, ls='-',
                                    label='Active treatment — Linear fit'))
        handles_b.append(Line2D([0], [0], color=color_fit, lw=1.8, ls='--', dashes=(4, 2.2),
                                label='All — Linear fit'))
        ax2.legend(handles=handles_b, loc='lower right', fontsize=8.4, handlelength=3.4,
                   frameon=True, fancybox=True, shadow=True, framealpha=0.96)

        trend_txt_b = (
            f"Linear trend (stage-adjusted):\n"
            f"  Active treatment (N={res_act['n_total']:,}): β = {res_act['lin_e_beta10']:+.3f} / +10%\n"
            f"  All (N={res_all['n_total']:,}): β = {res_all['lin_e_beta10']:+.3f} / +10%"
        ) if res_act is not None else f"All (N={res_all['n_total']:,}): β = {res_all['lin_e_beta10']:+.3f} / +10%"
        ax2.text(0.03, 0.96, trend_txt_b, transform=ax2.transAxes, ha='left', va='top', fontsize=8.5,
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='white', edgecolor='#cccccc', alpha=0.95), zorder=8)
        ax2.set_title('(b) Final eGFR level', fontsize=12.5, fontweight='bold', pad=10, loc='left')
        ax2.set_xlabel('Model-concordant proportion (%)', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Final eGFR level (stage-std, mL/min/1.73 m²)', fontsize=12, fontweight='bold')
        ax2.set_xlim(-4, 104)
        ax2.set_ylim(48, 96)
        ax2.set_xticks([0, 20, 40, 60, 80, 100])
        ax2.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=10.5)
        ax2.tick_params(axis='y', labelsize=10.5)
        ax2.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

        plt.tight_layout(h_pad=1.6)
        save_plot(save_path, dpi=300, bbox_inches='tight')
        plt.close()

        src_rows = []
        for res in [r for r in [res_all, res_act] if r is not None]:
            for _, pr in res['pts_plot'].iterrows():
                src_rows.append({
                    'cohort': res['cohort'], 'record_type': 'exact_scatter_point',
                    'x_concordance_pct': float(pr['x_exact']), 'n_patients': int(pr['n']),
                    'goal_rate_stage_std_pct': round(float(pr['goal_adj']), 4),
                    'goal_ci95_low': '', 'goal_ci95_high': '',
                    'egfr_stage_std': round(float(pr['egfr_adj']), 4),
                    'egfr_ci95_low': '', 'egfr_ci95_high': '',
                })
            for i in range(len(res['x_grid'])):
                src_rows.append({
                    'cohort': res['cohort'], 'record_type': 'linear_fitted_curve',
                    'x_concordance_pct': float(res['x_grid'][i]), 'n_patients': res['n_total'],
                    'goal_rate_stage_std_pct': round(float(res['goal_hat'][i]), 4),
                    'goal_ci95_low': round(float(res['goal_lo'][i]), 4),
                    'goal_ci95_high': round(float(res['goal_hi'][i]), 4),
                    'egfr_stage_std': round(float(res['egfr_hat'][i]), 4),
                    'egfr_ci95_low': round(float(res['egfr_lo'][i]), 4),
                    'egfr_ci95_high': round(float(res['egfr_hi'][i]), 4),
                })
        for cohort_lbl, b_res in [('All', bin_all), ('Active-Rx', bin_act)]:
            if b_res is None:
                continue
            for x_v, n_v, g_v, g_se, e_v, e_se in zip(
                b_res['x'], b_res['counts'], b_res['std_rate'], b_res['std_sem'],
                b_res['std_egfr'], b_res['std_egfr_sem']
            ):
                src_rows.append({
                    'cohort': cohort_lbl, 'record_type': 'binned_fig4_polyline',
                    'x_concordance_pct': float(x_v), 'n_patients': int(n_v),
                    'goal_rate_stage_std_pct': round(float(g_v), 4),
                    'goal_ci95_low': round(float(g_v - 1.96 * g_se), 4),
                    'goal_ci95_high': round(float(g_v + 1.96 * g_se), 4),
                    'egfr_stage_std': round(float(e_v), 4) if not pd.isna(e_v) else '',
                    'egfr_ci95_low': round(float(e_v - 1.96 * e_se), 4) if not pd.isna(e_v) else '',
                    'egfr_ci95_high': round(float(e_v + 1.96 * e_se), 4) if not pd.isna(e_v) else '',
                })
        pd.DataFrame(src_rows).to_csv(source_csv_path, index=False, encoding='utf-8-sig')
        print(f"Saved continuous concordance plot to: {save_path} (source: {source_csv_path})")
        return {'all': res_all, 'active_rx': res_act}

    def plot_concordance_relationship_by_stage(self, df_policies: pd.DataFrame,
                                               save_dir: str = None):
        """Execute plot concordance relationship by stage."""
        if save_dir is None:
            save_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_path()))
        save_dir = ensure_dir(save_dir)
        print("\nGenerating stage-stratified concordance relationship plots...")

        ckd_stages = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Stage 5']
        ckd_stages_level = [['Stage 1', 'Stage 2', 'Stage 3'], ['Stage 4', 'Stage 5']]
        stage_results = {}

        visit_counts = df_policies.groupby('patient_id').size()
        eligible_pids = set(visit_counts[visit_counts >= self.min_visits_for_concordance].index)
        df_bf = self._build_patient_baseline_followup(df_policies)
        df_bf = df_bf[df_bf['patient_id'].isin(eligible_pids)].copy()
        df_bf = df_bf.dropna(subset=['baseline_egfr', 'final_egfr', 'baseline_stage_num', 'concordance_proportion'])
        df_bf = df_bf[(df_bf['baseline_egfr'] > 0) & (df_bf['final_egfr'] > 0)].copy()

        patient_concordance = []
        for _, row in df_bf.iterrows():
            base_e = float(row['baseline_egfr'])
            fin_e = float(row['final_egfr'])
            st_num = int(row['baseline_stage_num'])
            achieved = (fin_e > self._egfr_goal_threshold_for_stage(st_num))

            patient_concordance.append({
                'patient_id': row['patient_id'],
                'concordance_proportion': float(row['concordance_proportion']),
                'goal_achieving_rate': 100.0 if achieved else 0.0,
                'primary_stage': f'Stage {st_num}',
                'initial_egfr': base_e,
                'final_egfr': fin_e,
            })

        df_concordance = pd.DataFrame(patient_concordance)

        if len(df_concordance) == 0:
            print("Warning: insufficient data for stage-stratified concordance plots")
            return

        for ckd_stages in ckd_stages_level:
        # for stage in ckd_stages:
            stage_data = df_concordance[df_concordance['primary_stage'].isin(ckd_stages)].copy()

            if len(stage_data) == 0:
                print(f"  {ckd_stages}: no data, skipping")
                continue

            bins = [0, 20, 40, 60, 80, 100]
            labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
            stage_data['concordance_group'] = pd.cut(stage_data['concordance_proportion'],
                                                     bins=bins, labels=labels, include_lowest=True)

            group_stats = stage_data.groupby('concordance_group')['goal_achieving_rate'].agg([
                'mean', 'std', 'count', 'sem'
            ])
            egfr_stats = stage_data.groupby('concordance_group')['final_egfr'].agg(['mean', 'count'])

            x_positions = [10, 30, 50, 70, 90]
            position_labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
            dqn_means = []
            dqn_sems = []
            dqn_counts = []
            final_egfr_means = []

            for label in labels:
                if label in group_stats.index:
                    dqn_means.append(group_stats.loc[label, 'mean'])
                    sem = group_stats.loc[label, 'sem']
                    if pd.isna(sem) or sem == 0:
                        count = group_stats.loc[label, 'count']
                        std_val = group_stats.loc[label, 'std']
                        sem = std_val / np.sqrt(count) if count > 0 else 0
                    dqn_sems.append(sem)
                    dqn_counts.append(int(group_stats.loc[label, 'count']))
                else:
                    dqn_means.append(np.nan)
                    dqn_sems.append(np.nan)
                    dqn_counts.append(0)

                if label in egfr_stats.index and int(egfr_stats.loc[label, 'count']) > 0:
                    final_egfr_means.append(float(egfr_stats.loc[label, 'mean']))
                else:
                    final_egfr_means.append(np.nan)

            zero_concordance_data = stage_data[stage_data['concordance_proportion'] == 0]
            has_zero_point = len(zero_concordance_data) > 0
            has_0_20_data = '0-20%' in group_stats.index

            # if has_zero_point:
            #     zero_mean = zero_concordance_data['goal_achieving_rate'].mean()
            #     zero_count = len(zero_concordance_data)
            #     zero_std = zero_concordance_data['goal_achieving_rate'].std()
            #     zero_sem = zero_std / np.sqrt(zero_count) if zero_count > 0 else 0
            #
            #     x_positions = [0] + x_positions
            #     position_labels = ['0%'] + position_labels
            #     dqn_means = [zero_mean] + dqn_means
            #     dqn_sems = [zero_sem] + dqn_sems
            #     dqn_counts = [zero_count] + dqn_counts
            # elif has_0_20_data:
            #     zero_20_mean = group_stats.loc['0-20%', 'mean']
            #     zero_20_count = int(group_stats.loc['0-20%', 'count'])
            #     zero_20_std = group_stats.loc['0-20%', 'std']
            #     zero_20_sem = group_stats.loc['0-20%', 'sem']
            #     if pd.isna(zero_20_sem) or zero_20_sem == 0:
            #         zero_20_sem = zero_20_std / np.sqrt(zero_20_count) if zero_20_count > 0 else 0
            #
            #     x_positions = [0] + x_positions
            #     position_labels = ['0-20%'] + position_labels
            #     dqn_means = [zero_20_mean] + dqn_means
            #     dqn_sems = [zero_20_sem] + dqn_sems
            #     dqn_counts = [zero_20_count] + dqn_counts

            valid_indices = [i for i, val in enumerate(dqn_means) if not pd.isna(val) and dqn_counts[i] > 0]

            if len(valid_indices) == 0:
                print(f"  {ckd_stages}: no valid data points, skipping")
                continue

            valid_x = [x_positions[i] for i in valid_indices]
            valid_means = [dqn_means[i] for i in valid_indices]
            valid_sems = [dqn_sems[i] for i in valid_indices]
            valid_counts = [dqn_counts[i] for i in valid_indices]
            valid_bins = [position_labels[i] for i in valid_indices]

            fig, ax = plt.subplots(figsize=(10, 6))

            ax.plot(valid_x, valid_means, 'r-', marker='s', linewidth=2.5,
                   markersize=10, label='DQN', alpha=0.9, markeredgecolor='white',
                   markeredgewidth=1.5, zorder=3)

            ax.errorbar(valid_x, valid_means, yerr=[1.96 * sem for sem in valid_sems],
                       fmt='none', color='red', alpha=0.6, capsize=6, capthick=2,
                       elinewidth=2, zorder=2)

            ax2 = ax.twinx()
            valid_egfr_idx = [i for i in valid_indices if not pd.isna(final_egfr_means[i])]
            if len(valid_egfr_idx) > 0:
                egfr_x = [x_positions[i] for i in valid_egfr_idx]
                egfr_y = [final_egfr_means[i] for i in valid_egfr_idx]
                egfr_bins = [position_labels[i] for i in valid_egfr_idx]
                ax2.plot(egfr_x, egfr_y, color='#ff7f0e', linestyle='-.', marker='^', linewidth=2.0,
                         markersize=8, label='Final eGFR (mean)', alpha=0.85, markeredgecolor='white',
                         markeredgewidth=1.0, zorder=3)
                egfr_y_min = float(np.nanmin(egfr_y))
                egfr_y_max = float(np.nanmax(egfr_y))
                if egfr_y_max > egfr_y_min:
                    pad = (egfr_y_max - egfr_y_min) * 0.12
                    ax2.set_ylim(egfr_y_min - pad, egfr_y_max + pad)
            ax2.set_ylabel('Final eGFR level (mean)', fontsize=13, fontweight='bold')
            ax2.tick_params(axis='y', labelsize=11)

            for i, (x, y, count) in enumerate(zip(valid_x, valid_means, valid_counts)):
                ax.text(x, y - 1.96 * valid_sems[i] - 3, f'n={count}',
                       ha='center', va='top', fontsize=9, color='gray',
                       style='italic', zorder=4)

            ax.set_xlabel('Model-concordant proportion', fontsize=13, fontweight='bold')
            ax.set_ylabel('Final eGFR goal-achieving rate', fontsize=13, fontweight='bold')
            # ax.set_title(f'Relationship between final eGFR-goal achieving rate and model-concordant proportion',
            #             fontsize=12, fontweight='bold', pad=20)

            x_min, x_max = -5, 105
            y_data_min = min(valid_means) - max([1.96 * sem for sem in valid_sems]) - 5
            y_data_max = max(valid_means) + max([1.96 * sem for sem in valid_sems]) + 5

            y_min = max(0, min(40, int(y_data_min / 10) * 10))
            y_max = min(100, max(90, int((y_data_max + 9) / 10) * 10))

            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=11)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

            y_ticks = np.arange(y_min, y_max + 1, 10)
            ax.set_yticks(y_ticks)
            ax.set_yticklabels([f'{int(t)}' for t in y_ticks], fontsize=11)

            handles1, labels1 = ax.get_legend_handles_labels()
            handles2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(handles1 + handles2, labels1 + labels2, fontsize=11, loc='upper left',
                      frameon=True, fancybox=True, shadow=True, framealpha=0.95)

            stage_name = "_".join(ckd_stages).replace('Stage ', '_').lower()
            save_path = os.path.join(save_dir, f'concordance_relationship_{stage_name}.png')
            plt.tight_layout()
            save_plot(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            self._append_concordance_xy(
                plot_key=f'concordance_relationship_by_stage:{stage_name}',
                series_key='final_egfr_goal_achieving_rate_mean_pct',
                x=valid_x,
                y=valid_means,
                concordance_group=valid_bins,
                n=valid_counts,
                sem=valid_sems,
                ci95_half_width=[1.96 * s for s in valid_sems],
            )
            if len(valid_egfr_idx) > 0:
                self._append_concordance_xy(
                    plot_key=f'concordance_relationship_by_stage:{stage_name}',
                    series_key='final_egfr_mean',
                    x=egfr_x,
                    y=egfr_y,
                    concordance_group=egfr_bins,
                )
            csv_path = self.export_concordance_plots_xy_csv()
            print(f"Updated concordance XY source CSV: {csv_path}")

            # stage_results[stage] = {
            #     'total_patients': len(stage_data),
            #     'mean_initial_egfr': stage_data['initial_egfr'].mean(),
            #     'data_points': []
            # }

            # for i, idx in enumerate(valid_indices):
            #     label = position_labels[idx] if idx < len(position_labels) else f"Position {x_positions[idx]}"
            #     stage_results[stage]['data_points'].append({
            #         'concordance_group': label,
            #         'n': valid_counts[i],
            #         'mean': valid_means[i],
            #         'sem': valid_sems[i]
            #     })

            print(f"  {ckd_stages}: n={len(stage_data)}, saved plot to: {save_path}")
            # for dp in stage_results[stage]['data_points']:
            #     print(f"    {dp['concordance_group']}: n={dp['n']}, mean={dp['mean']:.2f}% ± {1.96*dp['sem']:.2f}%")

        self._generate_stage_concordance_report(stage_results, save_dir)

        return stage_results

    def _generate_stage_concordance_report(self, stage_results: dict, save_dir: str):
        """Execute generate stage concordance report."""
        report_path = os.path.join(save_dir, 'concordance_relationship_by_stage_report.md')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# Stage-Stratified Concordance vs eGFR Goal Achievement Report\n\n")
            f.write("## Generated\n")
            f.write(f"{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            f.write("## Overview\n\n")
            f.write("Stage-stratified evaluation of physician-model concordance versus stage-specific eGFR goal achievement.\n\n")

            f.write("## Stage-Specific Results\n\n")

            for stage in ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Stage 5']:
                if stage not in stage_results:
                    continue

                result = stage_results[stage]
                f.write(f"### {stage}\n\n")
                f.write(f"- **Total patients**: {result['total_patients']}\n")
                f.write(f"- **Mean baseline eGFR**: {result['mean_initial_egfr']:.2f} ml/min/1.73m²\n\n")

                f.write("| Concordance bin | Patients | Mean goal rate | 95% CI |\n")
                f.write("|-----------|--------|---------------|--------|\n")

                for dp in result['data_points']:
                    ci_lower = dp['mean'] - 1.96 * dp['sem']
                    ci_upper = dp['mean'] + 1.96 * dp['sem']
                    f.write(f"| {dp['concordance_group']} | {dp['n']} | {dp['mean']:.2f}% | "
                           f"[{ci_lower:.2f}%, {ci_upper:.2f}%] |\n")

                f.write("\n")

            f.write("## Summary Trends\n\n")

            trends = []
            for stage in ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Stage 5']:
                if stage not in stage_results:
                    continue

                result = stage_results[stage]
                if len(result['data_points']) >= 2:
                    sorted_dps = sorted(result['data_points'], key=lambda x: x['mean'])
                    if len(sorted_dps) > 0:
                        min_rate = sorted_dps[0]['mean']
                        max_rate = sorted_dps[-1]['mean']
                        trend = "increasing" if max_rate > min_rate else "decreasing" if max_rate < min_rate else "stable"
                        trends.append(f"- **{stage}**: goal rate trend is {trend} "
                                    f"(min: {min_rate:.2f}%, max: {max_rate:.2f}%)")

            if trends:
                f.write("### Stage-Specific Goal Rate Trends\n\n")
                for trend in trends:
                    f.write(trend + "\n")
                f.write("\n")

            f.write("## Notes\n\n")
            f.write("Stratifying by baseline CKD stage isolates within-stage concordance associations from baseline severity confounding.\n")
            f.write("\n")

        print(f"\nSaved stage-stratified summary report to: {report_path}")

    def plot_concordance_relationship_by_grouped_stages(self, df_policies: pd.DataFrame,
                                                      save_dir: str = None):
        """Execute plot concordance relationship by grouped stages."""
        if save_dir is None:
            save_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_path()))
        save_dir = ensure_dir(save_dir)
        print("\nGenerating stage-group concordance relationship plots...")

        stage_groups = [['Stage 1', 'Stage 2', 'Stage 3'], ['Stage 4', 'Stage 5']]

        patient_concordance = []

        for pid in df_policies['patient_id'].unique():
            patient_data = df_policies[df_policies['patient_id'] == pid]

            if len(patient_data) < self.min_visits_for_concordance:
                continue

            concordant_count = (
                (patient_data['physician_mra'] == patient_data['dqn_mra'].astype(int)) &
                (patient_data['physician_sglt2i'] == patient_data['dqn_sglt2i'].astype(int)) &
                (patient_data['physician_rasi'] == patient_data['dqn_rasi'].astype(int))
            ).sum()
            concordance_proportion = (concordant_count / len(patient_data)) * 100

            initial_egfr = patient_data['egfr'].dropna()
            final_egfr = patient_data['next_egfr'].dropna()

            if len(initial_egfr) > 0 and len(final_egfr) > 0:
                goal_rate = self.calculate_stage_specific_goal_achieving(initial_egfr, final_egfr)

                if goal_rate >= 0:
                    initial_egfr_mean = initial_egfr.mean()
                    final_egfr_mean = final_egfr.mean()
                    primary_stage = self.get_egfr_level(initial_egfr_mean)

                    baseline_egfr = np.nan
                    if 'cre_date' in patient_data.columns:
                        patient_data_sorted = patient_data.sort_values('cre_date')
                    else:
                        patient_data_sorted = patient_data
                    egfr_series = patient_data_sorted['egfr'].dropna()
                    if len(egfr_series) > 0:
                        baseline_egfr = float(egfr_series.iloc[0])

                    mortality = 0
                    if 'next_death' in patient_data.columns and patient_data['next_death'].sum() > 0:
                        mortality = 1
                    elif 'death' in patient_data.columns and (patient_data['death'].iloc[-1] == 1 or patient_data['death'].sum() > 0):
                        mortality = 1

                    cvd = 1 if ('next_cvd' in patient_data.columns and patient_data['next_cvd'].sum() > 0) else 0
                    kf = 1 if ('next_kf' in patient_data.columns and patient_data['next_kf'].sum() > 0) else 0
                    hf = 1 if ('next_hf' in patient_data.columns and patient_data['next_hf'].sum() > 0) else 0
                    stroke = 1 if ('next_stroke' in patient_data.columns and patient_data['next_stroke'].sum() > 0) else 0

                    patient_concordance.append({
                        'patient_id': pid,
                        'concordance_proportion': concordance_proportion,
                        'goal_achieving_rate': goal_rate,
                        'primary_stage': primary_stage,
                        'baseline_egfr': baseline_egfr,
                        'final_egfr': final_egfr_mean,
                        'visit_count': int(len(patient_data)),
                        'mortality': mortality,
                        'cvd': cvd,
                        'kf': kf,
                        'hf': hf,
                        'stroke': stroke,
                    })

        df_concordance = pd.DataFrame(patient_concordance)

        if len(df_concordance) == 0:
            print("Warning: insufficient data for stage-group concordance plots")
            return

        for group in stage_groups:
            group_data = df_concordance[df_concordance['primary_stage'].isin(group)].copy()

            if len(group_data) == 0:
                print(f"  Group {group}: no data, skipping")
                continue

            bins = [0, 20, 40, 60, 80, 100]
            labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
            x_positions = [10, 30, 50, 70, 90]
            group_data['concordance_group'] = pd.cut(group_data['concordance_proportion'],
                                                     bins=bins, labels=labels, include_lowest=True)

            group_name = "_".join(group).replace('Stage ', '').lower()
            x_to_group_label = dict(zip(x_positions, labels))
            profile_cols = ['goal_achieving_rate', 'baseline_egfr', 'visit_count']
            event_cols = [c for c in ['mortality', 'cvd', 'kf', 'hf', 'stroke'] if c in group_data.columns]

            agg_dict = {
                'goal_achieving_rate': ['mean', 'std', 'count', 'sem'],
                'baseline_egfr': ['mean', 'median'],
                'visit_count': ['mean', 'median'],
            }
            for ec in event_cols:
                agg_dict[ec] = ['mean', 'sum', 'count']

            profile = group_data.groupby('concordance_group').agg(agg_dict)
            profile.columns = ['_'.join([c for c in col if c]) for col in profile.columns.values]
            if 'goal_achieving_rate_mean' in profile.columns:
                profile['goal_achieving_rate_mean'] = profile['goal_achieving_rate_mean']
            for ec in event_cols:
                mean_col = f'{ec}_mean'
                if mean_col in profile.columns:
                    profile[f'{ec}_rate_pct'] = profile[mean_col] * 100

            stage_counts = group_data.groupby(['concordance_group', 'primary_stage']).size().unstack(fill_value=0)
            stage_counts.columns = [f'count_{c}' for c in stage_counts.columns]

            profile_out = profile.join(stage_counts, how='left').reset_index()
            profile_path = os.path.join(save_dir, f'concordance_goal_profile_grouped_stages_{group_name}.csv')
            profile_out.to_csv(profile_path, index=False)

            if group_data['primary_stage'].nunique() > 1:
                fig_s, ax_s = plt.subplots(figsize=(10, 6))
                for st in group:
                    sub = group_data[group_data['primary_stage'] == st].copy()
                    if len(sub) == 0:
                        continue
                    st_stats = sub.groupby('concordance_group')['goal_achieving_rate'].agg(['mean', 'count'])
                    means = []
                    counts = []
                    for lab in labels:
                        if lab in st_stats.index:
                            means.append(st_stats.loc[lab, 'mean'])
                            counts.append(int(st_stats.loc[lab, 'count']))
                        else:
                            means.append(np.nan)
                            counts.append(0)
                    valid_idx = [i for i, v in enumerate(means) if not pd.isna(v) and counts[i] > 0]
                    if len(valid_idx) == 0:
                        continue
                    vx = [x_positions[i] for i in valid_idx]
                    vy = [means[i] for i in valid_idx]
                    ax_s.plot(vx, vy, marker='o', linewidth=2.2, label=f'{st}', alpha=0.9)
                    self._append_concordance_xy(
                        plot_key=f'concordance_relationship_grouped_stages:{group_name}:stratified_by_stage',
                        series_key=str(st),
                        x=vx,
                        y=vy,
                        concordance_group=[x_to_group_label.get(xx, '') for xx in vx],
                        primary_stage=[st] * len(vx),
                    )
                ax_s.set_xlabel('Model-concordant proportion', fontsize=13, fontweight='bold')
                ax_s.set_ylabel('Final eGFR goal-achieving rate', fontsize=13, fontweight='bold')
                # ax_s.set_title(f'Stage-stratified: final eGFR goal-achieving rate vs concordance\nGroup: {", ".join(group)}',
                #                fontsize=12, fontweight='bold', pad=20)
                ax_s.set_xlim(-5, 105)
                ax_s.set_ylim(0, 100)
                ax_s.set_xticks([0, 20, 40, 60, 80, 100])
                ax_s.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=11)
                ax_s.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
                ax_s.legend(fontsize=10, loc='lower left', frameon=True, fancybox=True, shadow=True, framealpha=0.95)
                plt.tight_layout()
                save_path_stage = os.path.join(save_dir, f'concordance_relationship_grouped_stages_{group_name}_stratified_by_stage.png')
                save_plot(save_path_stage, dpi=300, bbox_inches='tight')
                plt.close()

            if 'visit_count' in group_data.columns and group_data['visit_count'].notna().any():
                def vc_group(v):
                    try:
                        iv = int(v)
                    except Exception:
                        return np.nan
                    if iv <= 3:
                        return '2-3'
                    if iv <= 6:
                        return '4-6'
                    return '7+'

                group_data['visit_count_group'] = group_data['visit_count'].map(vc_group)
                fig_v, ax_v = plt.subplots(figsize=(10, 6))
                for vcg in ['2-3', '4-6', '7+']:
                    sub = group_data[group_data['visit_count_group'] == vcg].copy()
                    if len(sub) == 0:
                        continue
                    vc_stats = sub.groupby('concordance_group')['goal_achieving_rate'].agg(['mean', 'count'])
                    means = []
                    counts = []
                    for lab in labels:
                        if lab in vc_stats.index:
                            means.append(vc_stats.loc[lab, 'mean'])
                            counts.append(int(vc_stats.loc[lab, 'count']))
                        else:
                            means.append(np.nan)
                            counts.append(0)
                    valid_idx = [i for i, v in enumerate(means) if not pd.isna(v) and counts[i] > 0]
                    if len(valid_idx) == 0:
                        continue
                    vx = [x_positions[i] for i in valid_idx]
                    vy = [means[i] for i in valid_idx]
                    ax_v.plot(vx, vy, marker='o', linewidth=2.2, label=f'visits {vcg}', alpha=0.9)
                    self._append_concordance_xy(
                        plot_key=f'concordance_relationship_grouped_stages:{group_name}:stratified_by_visit_count',
                        series_key=str(vcg),
                        x=vx,
                        y=vy,
                        concordance_group=[x_to_group_label.get(xx, '') for xx in vx],
                        visit_count_group=[vcg] * len(vx),
                    )
                ax_v.set_xlabel('Model-concordant proportion', fontsize=13, fontweight='bold')
                ax_v.set_ylabel('Final eGFR goal-achieving rate', fontsize=13, fontweight='bold')
                # ax_v.set_title(f'Visit-count-stratified: final eGFR goal-achieving rate vs concordance\nGroup: {", ".join(group)}',
                #                fontsize=12, fontweight='bold', pad=20)
                ax_v.set_xlim(-5, 105)
                ax_v.set_ylim(0, 100)
                ax_v.set_xticks([0, 20, 40, 60, 80, 100])
                ax_v.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=11)
                ax_v.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
                ax_v.legend(fontsize=10, loc='lower left', frameon=True, fancybox=True, shadow=True, framealpha=0.95)
                plt.tight_layout()
                save_path_vc = os.path.join(save_dir, f'concordance_relationship_grouped_stages_{group_name}_stratified_by_visit_count.png')
                save_plot(save_path_vc, dpi=300, bbox_inches='tight')
                plt.close()

            group_stats = group_data.groupby('concordance_group')['goal_achieving_rate'].agg([
                'mean', 'std', 'count', 'sem'
            ])
            egfr_stats = group_data.groupby('concordance_group')['final_egfr'].agg(['mean', 'count'])

            x_positions = [10, 30, 50, 70, 90]
            dqn_means = []
            dqn_sems = []
            dqn_counts = []
            final_egfr_means = []

            for label in labels:
                if label in group_stats.index:
                    dqn_means.append(group_stats.loc[label, 'mean'])
                    sem = group_stats.loc[label, 'sem']
                    if pd.isna(sem) or sem == 0:
                        count = group_stats.loc[label, 'count']
                        std_val = group_stats.loc[label, 'std']
                        sem = std_val / np.sqrt(count) if count > 0 else 0
                    dqn_sems.append(sem)
                    dqn_counts.append(int(group_stats.loc[label, 'count']))
                else:
                    dqn_means.append(np.nan)
                    dqn_sems.append(np.nan)
                    dqn_counts.append(0)

                if label in egfr_stats.index and int(egfr_stats.loc[label, 'count']) > 0:
                    final_egfr_means.append(float(egfr_stats.loc[label, 'mean']))
                else:
                    final_egfr_means.append(np.nan)

            valid_indices = [i for i, val in enumerate(dqn_means) if not pd.isna(val) and dqn_counts[i] > 0]
            if len(valid_indices) == 0:
                print(f"  Group {group}: no valid data points, skipping")
                continue

            valid_x = [x_positions[i] for i in valid_indices]
            valid_means = [dqn_means[i] for i in valid_indices]
            valid_sems = [dqn_sems[i] for i in valid_indices]
            valid_counts = [dqn_counts[i] for i in valid_indices]
            valid_bins = [labels[i] for i in valid_indices]

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(valid_x, valid_means, 'r-', marker='s', linewidth=2.5,
                   markersize=10, label='DQN', alpha=0.9, markeredgecolor='white',
                   markeredgewidth=1.5, zorder=3)

            ax.errorbar(valid_x, valid_means, yerr=[1.96 * sem for sem in valid_sems],
                       fmt='none', color='red', alpha=0.6, capsize=6, capthick=2,
                       elinewidth=2, zorder=2)

            ax2 = ax.twinx()
            valid_egfr_idx = [i for i in valid_indices if not pd.isna(final_egfr_means[i])]
            if len(valid_egfr_idx) > 0:
                egfr_x = [x_positions[i] for i in valid_egfr_idx]
                egfr_y = [final_egfr_means[i] for i in valid_egfr_idx]
                egfr_bins = [labels[i] for i in valid_egfr_idx]
                ax2.plot(egfr_x, egfr_y, color='#ff7f0e', linestyle='-.', marker='^', linewidth=2.0,
                         markersize=8, label='Final eGFR (mean)', alpha=0.85, markeredgecolor='white',
                         markeredgewidth=1.0, zorder=3)
                egfr_y_min = float(np.nanmin(egfr_y))
                egfr_y_max = float(np.nanmax(egfr_y))
                if egfr_y_max > egfr_y_min:
                    pad = (egfr_y_max - egfr_y_min) * 0.12
                    ax2.set_ylim(egfr_y_min - pad, egfr_y_max + pad)
            ax2.set_ylabel('Final eGFR level (mean)', fontsize=13, fontweight='bold')
            ax2.tick_params(axis='y', labelsize=11)

            for i, (x, y, count) in enumerate(zip(valid_x, valid_means, valid_counts)):
                ax.text(x, y - 1.96 * valid_sems[i] - 3, f'n={count}',
                       ha='center', va='top', fontsize=9, color='gray',
                       style='italic', zorder=4)

            ax.set_xlabel('Model-concordant proportion', fontsize=13, fontweight='bold')
            ax.set_ylabel('Final eGFR goal-achieving rate', fontsize=13, fontweight='bold')
            # ax.set_title(f'Relationship between final eGFR-goal achieving rate and model-concordant proportion\nStages: {", ".join(group)}',
            #             fontsize=12, fontweight='bold', pad=20)

            ax.set_xlim(-5, 105)
            y_data_min = min(valid_means) - max([1.96 * sem for sem in valid_sems]) - 5
            y_data_max = max(valid_means) + max([1.96 * sem for sem in valid_sems]) + 5
            y_min = max(0, min(40, int(y_data_min / 10) * 10))
            y_max = min(100, max(90, int((y_data_max + 9) / 10) * 10))
            ax.set_ylim(y_min, y_max)
            
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=11)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
            
            y_ticks = np.arange(y_min, y_max + 1, 10)
            ax.set_yticks(y_ticks)
            ax.set_yticklabels([f'{int(t)}' for t in y_ticks], fontsize=11)
            
            handles1, labels1 = ax.get_legend_handles_labels()
            handles2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(handles1 + handles2, labels1 + labels2, fontsize=11, loc='upper left',
                      frameon=True, fancybox=True, shadow=True, framealpha=0.95)
            
            save_path = os.path.join(save_dir, f'concordance_relationship_grouped_stages_{group_name}.png')
            plt.tight_layout()
            save_plot(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            self._append_concordance_xy(
                plot_key=f'concordance_relationship_grouped_stages:{group_name}',
                series_key='final_egfr_goal_achieving_rate_mean_pct',
                x=valid_x,
                y=valid_means,
                concordance_group=valid_bins,
                n=valid_counts,
                sem=valid_sems,
                ci95_half_width=[1.96 * s for s in valid_sems],
            )
            if len(valid_egfr_idx) > 0:
                self._append_concordance_xy(
                    plot_key=f'concordance_relationship_grouped_stages:{group_name}',
                    series_key='final_egfr_mean',
                    x=egfr_x,
                    y=egfr_y,
                    concordance_group=egfr_bins,
                )
            csv_path = self.export_concordance_plots_xy_csv()
            print(f"Updated concordance XY source CSV: {csv_path}")
            
            print(f"  Group {group}: n={len(group_data)}, saved plot to: {save_path}")

    def run_concordance_adjusted_analysis(self, df_policies: pd.DataFrame, save_dir: str = None,
                                         prefix: str = 'concordance_adjusted'):
        if save_dir is None:
            save_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_mortality_path()))
        save_dir = ensure_dir(save_dir)

        patient_rows = []
        for pid in df_policies['patient_id'].unique():
            patient_data = df_policies[df_policies['patient_id'] == pid]
            if len(patient_data) < self.min_visits_for_concordance:
                continue

            concordant_count = (
                (patient_data['physician_mra'] == patient_data['dqn_mra'].astype(int)) &
                (patient_data['physician_sglt2i'] == patient_data['dqn_sglt2i'].astype(int)) &
                (patient_data['physician_rasi'] == patient_data['dqn_rasi'].astype(int))
            ).sum()

            if 'cre_date' in patient_data.columns:
                patient_data_sorted = patient_data.sort_values('cre_date')
            else:
                patient_data_sorted = patient_data
            egfr_series = patient_data_sorted['egfr'].dropna()
            baseline_egfr = float(egfr_series.iloc[0]) if len(egfr_series) > 0 else np.nan

            initial_egfr = patient_data['egfr'].dropna()
            final_egfr = patient_data['next_egfr'].dropna()
            goal_rate = np.nan
            if len(initial_egfr) > 0 and len(final_egfr) > 0:
                gr = self.calculate_stage_specific_goal_achieving(initial_egfr, final_egfr)
                if gr >= 0:
                    goal_rate = float(gr)

            initial_egfr_mean = initial_egfr.mean() if len(initial_egfr) > 0 else np.nan
            stage = self.get_egfr_level(initial_egfr_mean) if not pd.isna(initial_egfr_mean) else 'Unknown'

            mortality = 0
            if 'next_death' in patient_data.columns and patient_data['next_death'].sum() > 0:
                mortality = 1
            elif 'death' in patient_data.columns and (patient_data['death'].iloc[-1] == 1 or patient_data['death'].sum() > 0):
                mortality = 1
            elif 'current_death' in patient_data.columns and (patient_data['current_death'].iloc[-1] == 1 or patient_data['current_death'].sum() > 0):
                mortality = 1

            row = {
                'patient_id': pid,
                'concordance_proportion': float(concordance_proportion),
                'concordance_per_10': float(concordance_proportion) / 10.0,
                'baseline_egfr': baseline_egfr,
                'visit_count': int(len(patient_data)),
                'stage': stage,
                'mortality': int(mortality),
                'goal_achieving_rate': goal_rate,
            }

            for c in ['cvd', 'kf', 'hf', 'stroke']:
                if c in patient_data_sorted.columns:
                    s = patient_data_sorted[c].dropna()
                    if len(s) > 0:
                        row[c] = int(pd.to_numeric(s.iloc[0], errors='coerce') if not pd.isna(s.iloc[0]) else 0) if str(s.iloc[0]) != '' else 0
                    else:
                        row[c] = 0
            patient_rows.append(row)

        df_pat = pd.DataFrame(patient_rows)
        if len(df_pat) == 0:
            print("Warning: insufficient data for adjusted regression analysis")
            return

        df_pat_path = os.path.join(save_dir, f'{prefix}_patient_level.csv')
        df_pat.to_csv(df_pat_path, index=False)

        covariates = ['concordance_per_10', 'baseline_egfr', 'visit_count']
        for c in ['cvd', 'kf', 'hf', 'stroke']:
            if c in df_pat.columns:
                covariates.append(c)
        cat_cols = ['stage']

        df_m = df_pat.dropna(subset=['mortality', 'concordance_per_10', 'baseline_egfr', 'visit_count', 'stage']).copy()
        if len(df_m['mortality'].unique()) < 2:
            print("Warning: insufficient mortality events for adjusted logistic regression")
            return

        X_m = df_m[covariates + cat_cols]
        y_m = df_m['mortality'].astype(int)

        if ColumnTransformer is None or Pipeline is None or LogisticRegression is None or OneHotEncoder is None or StandardScaler is None:
            print("Skipping adjusted outcome regression: scikit-learn unavailable")
            return

        pre = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), covariates),
                ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
            ],
            remainder='drop'
        )

        clf = LogisticRegression(max_iter=2000, solver='lbfgs')
        pipe = Pipeline([('pre', pre), ('clf', clf)])
        pipe.fit(X_m, y_m)

        try:
            proba = pipe.predict_proba(X_m)[:, 1]
            auc = roc_auc_score(y_m, proba)
        except Exception:
            auc = np.nan

        ohe = pipe.named_steps['pre'].named_transformers_['cat']
        cat_names = list(ohe.get_feature_names_out(cat_cols))
        feature_names = covariates + cat_names
        coefs = pipe.named_steps['clf'].coef_.reshape(-1)

        coef_df = pd.DataFrame({
            'feature': feature_names,
            'coef': coefs,
            'odds_ratio': np.exp(coefs),
        }).sort_values('feature')
        coef_df_path = os.path.join(save_dir, f'{prefix}_mortality_logit_coeffs.csv')
        coef_df.to_csv(coef_df_path, index=False)

        conc_row = coef_df[coef_df['feature'] == 'concordance_per_10']
        if len(conc_row) > 0:
            or10 = float(conc_row['odds_ratio'].iloc[0])
        else:
            or10 = np.nan

        print("\nAdjusted concordance-mortality logistic regression:")
        print(f"  Sample size (patients): {len(df_m)}")
        print(f"  Mortality rate: {y_m.mean() * 100:.2f}%")
        print(f"  In-sample AUC: {auc:.3f}" if not pd.isna(auc) else "  In-sample AUC: NA")
        print(f"  OR per +10% concordance: {or10:.4f}" if not pd.isna(or10) else "  OR per +10% concordance: NA")
        print(f"  Coefficients: {coef_df_path}")

        df_g = df_pat.dropna(subset=['goal_achieving_rate', 'concordance_per_10', 'baseline_egfr', 'visit_count', 'stage']).copy()
        if len(df_g) > 10:
            X_g = df_g[covariates + cat_cols]
            y_g = df_g['goal_achieving_rate'].astype(float)
            reg = LinearRegression()
            pipe_g = Pipeline([('pre', pre), ('reg', reg)])
            pipe_g.fit(X_g, y_g)
            reg_coefs = pipe_g.named_steps['reg'].coef_.reshape(-1)
            coef_g_df = pd.DataFrame({
                'feature': feature_names,
                'coef': reg_coefs,
            }).sort_values('feature')
            coef_g_df_path = os.path.join(save_dir, f'{prefix}_goal_linear_coeffs.csv')
            coef_g_df.to_csv(coef_g_df_path, index=False)
            conc_g = coef_g_df[coef_g_df['feature'] == 'concordance_per_10']
            if len(conc_g) > 0:
                beta10 = float(conc_g['coef'].iloc[0])
                print("\nAdjusted concordance-eGFR goal linear regression:")
                print(f"  Goal rate change per +10% concordance (percentage points): {beta10:.4f}")
                print(f"  Coefficients: {coef_g_df_path}")

        print(f"\nAdjusted regression outputs:")
        print(f"  - Patient-level dataset: {df_pat_path}")
        print(f"  - Mortality logistic coefficients: {coef_df_path}")

    def plot_concordance_relationship_mortality_by_grouped_stages(self, df_policies: pd.DataFrame,
                                                                 save_dir: str = None):
        """Execute plot concordance relationship mortality by grouped stages."""
        if save_dir is None:
            save_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_mortality_path()))
        save_dir = ensure_dir(save_dir)
        print("\nGenerating stage-group concordance vs mortality plots...")
        
        stage_groups = [['Stage 1', 'Stage 2', 'Stage 3'], ['Stage 4', 'Stage 5']]
        
        patient_concordance = []
        
        for pid in df_policies['patient_id'].unique():
            patient_data = df_policies[df_policies['patient_id'] == pid]
            
            if len(patient_data) < self.min_visits_for_concordance:
                continue
            
            concordant_count = (
                (patient_data['physician_mra'] == patient_data['dqn_mra'].astype(int)) &
                (patient_data['physician_sglt2i'] == patient_data['dqn_sglt2i'].astype(int)) &
                (patient_data['physician_rasi'] == patient_data['dqn_rasi'].astype(int))
            ).sum()
            concordance_proportion = (concordant_count / len(patient_data)) * 100
            
            mortality = 0
            if 'next_death' in patient_data.columns and patient_data['next_death'].sum() > 0:
                mortality = 1
            elif 'death' in patient_data.columns and (patient_data['death'].iloc[-1] == 1 or patient_data['death'].sum() > 0):
                mortality = 1
            elif 'current_death' in patient_data.columns and (patient_data['current_death'].iloc[-1] == 1 or patient_data['current_death'].sum() > 0):
                mortality = 1
            
            initial_egfr = patient_data['egfr'].dropna()
            if len(initial_egfr) > 0:
                initial_egfr_mean = initial_egfr.mean()
                primary_stage = self.get_egfr_level(initial_egfr_mean)
                
                patient_concordance.append({
                    'patient_id': pid,
                    'concordance_proportion': concordance_proportion,
                    'mortality': mortality,
                    'primary_stage': primary_stage
                })
        
        df_concordance = pd.DataFrame(patient_concordance)
        
        if len(df_concordance) == 0:
            print("Warning: insufficient data for stage-group mortality plots")
            return
        
        for group in stage_groups:
            group_data = df_concordance[df_concordance['primary_stage'].isin(group)].copy()
            
            if len(group_data) == 0:
                print(f"  Group {group}: no data, skipping")
                continue
            
            bins = [0, 20, 40, 60, 80, 100]
            labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
            group_data['concordance_group'] = pd.cut(group_data['concordance_proportion'],
                                                     bins=bins, labels=labels, include_lowest=True)
            
            group_stats = group_data.groupby('concordance_group').agg({
                'mortality': ['sum', 'count', 'mean']
            })
            group_stats.columns = ['death_count', 'total_count', 'mortality_rate']
            group_stats['mortality_rate'] = group_stats['mortality_rate'] * 100
            
            group_stats['mortality_se'] = np.sqrt(
                (group_stats['mortality_rate'] / 100) * (1 - group_stats['mortality_rate'] / 100) /
                group_stats['total_count']
            ) * 100
            
            x_positions = [10, 30, 50, 70, 90]
            mortality_rates = []
            mortality_sems = []
            death_counts = []
            total_counts = []
            
            for label in labels:
                if label in group_stats.index:
                    mortality_rates.append(group_stats.loc[label, 'mortality_rate'])
                    mortality_sems.append(group_stats.loc[label, 'mortality_se'])
                    death_counts.append(int(group_stats.loc[label, 'death_count']))
                    total_counts.append(int(group_stats.loc[label, 'total_count']))
                else:
                    mortality_rates.append(np.nan)
                    mortality_sems.append(np.nan)
                    death_counts.append(0)
                    total_counts.append(0)
            
            valid_indices = [i for i, val in enumerate(mortality_rates) if not pd.isna(val) and total_counts[i] > 0]
            if len(valid_indices) == 0:
                print(f"  Group {group}: no valid data points, skipping")
                continue
            
            valid_x = [x_positions[i] for i in valid_indices]
            valid_rates = [mortality_rates[i] for i in valid_indices]
            valid_sems = [mortality_sems[i] for i in valid_indices]
            valid_death_counts = [death_counts[i] for i in valid_indices]
            valid_total_counts = [total_counts[i] for i in valid_indices]
            valid_bins = [labels[i] for i in valid_indices]
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(valid_x, valid_rates, 'b-', marker='o', linewidth=2.5, 
                   markersize=10, label='DQN', alpha=0.9, markeredgecolor='white', 
                   markeredgewidth=1.5, zorder=3)
            
            ax.errorbar(valid_x, valid_rates, yerr=[1.96 * sem for sem in valid_sems], 
                       fmt='none', color='blue', alpha=0.6, capsize=6, capthick=2,
                       elinewidth=2, zorder=2)
            
            for i, (x, y, dc, tc) in enumerate(zip(valid_x, valid_rates, valid_death_counts, valid_total_counts)):
                ax.text(x, y + 1.96 * valid_sems[i] + 1, f'{dc}/{tc}', 
                       ha='center', va='bottom', fontsize=9, color='darkblue', 
                       style='italic', fontweight='bold', zorder=4)
                ax.text(x, y + 1.96 * valid_sems[i] + 3.5, f'n={tc}', 
                       ha='center', va='bottom', fontsize=8, color='gray', 
                       style='italic', zorder=4)
            
            ax.set_xlabel('Model-concordant proportion', fontsize=13, fontweight='bold')
            ax.set_ylabel('Mortality rate', fontsize=13, fontweight='bold')
            # ax.set_title(f'Relationship between mortality rate and model-concordant proportion\nStages: {", ".join(group)}',
            #             fontsize=12, fontweight='bold', pad=20)
            
            ax.set_xlim(-5, 105)
            y_data_max = max(valid_rates) + max([1.96 * sem for sem in valid_sems]) + 5
            y_max = min(100, max(20, int((y_data_max + 4) / 5) * 5))
            ax.set_ylim(0, y_max)
            
            ax.set_xticks([0, 20, 40, 60, 80, 100])
            ax.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=11)
            ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)
            
            ax.legend(fontsize=11, loc='upper left', frameon=True, fancybox=True, 
                     shadow=True, framealpha=0.95)
            
            group_name = "_".join(group).replace('Stage ', '').lower()
            save_path = os.path.join(save_dir, f'concordance_relationship_mortality_grouped_stages_{group_name}.png')
            plt.tight_layout()
            save_plot(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            self._append_concordance_xy(
                plot_key=f'concordance_relationship_mortality_grouped_stages:{group_name}',
                series_key='mortality_rate_pct',
                x=valid_x,
                y=valid_rates,
                concordance_group=valid_bins,
                deaths=valid_death_counts,
                n=valid_total_counts,
                sem=valid_sems,
                ci95_half_width=[1.96 * s for s in valid_sems],
            )
            csv_path = self.export_concordance_plots_xy_csv()
            print(f"Updated concordance XY source CSV: {csv_path}")
            
            print(f"  Group {group}: n={len(group_data)}, saved plot to: {save_path}")
    
    def plot_concordance_relationship_mortality(self, df_policies: pd.DataFrame,
                                                save_path: str = None):
        """Execute plot concordance relationship mortality."""
        if save_path is None:
            save_path = self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_mortality_path())
        return self._plot_concordance_relationship_event_rate(
            df_policies,
            event_col='incident_death',
            event_name='Mortality',
            prevalent_col='baseline_prevalent_death',
            fallback_col='next_death',
            save_path=save_path,
            plot_key='concordance_relationship_mortality',
            is_mortality=True,
        )

    def _resolve_patient_event_status(self, df_policies: pd.DataFrame, event_key: str,
                                      event_col: str, prevalent_col: str = None, fallback_col: str = None) -> pd.DataFrame:
        """Execute resolve patient event status."""
        df_bf = self._build_patient_baseline_followup(df_policies)
        stage_map = {
            row['patient_id']: f"Stage {int(row['baseline_stage_num'])}"
            for _, row in df_bf.dropna(subset=['baseline_stage_num']).iterrows()
        }

        prevalent_fallback_map = {}
        incident_fallback_map = {}
        if (event_col not in df_policies.columns) or (prevalent_col and prevalent_col not in df_policies.columns):
            if self.df is not None and 'pid' in self.df.columns and event_key in self.df.columns:
                src = self.df.copy()
                src['cre_date'] = pd.to_datetime(src['cre_date'], errors='coerce')
                src = src.sort_values(['pid', 'cre_date'])
                dcol = f'{event_key}_date'
                if dcol in src.columns:
                    src[dcol] = pd.to_datetime(src[dcol], errors='coerce')
                for pid, g in src.groupby('pid', sort=False):
                    base_dt = g['cre_date'].iloc[0]
                    ev_flag = int(pd.to_numeric(g[event_key], errors='coerce').fillna(0).max() >= 1)
                    ev_dt = g[dcol].dropna().iloc[0] if (dcol in g.columns and g[dcol].notna().any()) else pd.NaT
                    if event_key == 'death':
                        prevalent_fallback_map[pid] = 0
                        incident_fallback_map[pid] = ev_flag
                    elif ev_flag == 1 and pd.notna(ev_dt) and pd.notna(base_dt):
                        prevalent_fallback_map[pid] = 1 if ev_dt <= base_dt else 0
                        incident_fallback_map[pid] = 1 if ev_dt > base_dt else 0
                    else:
                        prevalent_fallback_map[pid] = 0
                        incident_fallback_map[pid] = ev_flag

        rows = []
        excluded_prevalent = 0
        filtered_min_visits = 0
        for pid, patient_data in df_policies.groupby('patient_id', sort=False):
            if len(patient_data) < self.min_visits_for_concordance:
                filtered_min_visits += 1
                continue

            if prevalent_col and prevalent_col in patient_data.columns:
                is_prev = int(pd.to_numeric(patient_data[prevalent_col], errors='coerce').fillna(0).max() >= 1)
            else:
                is_prev = int(prevalent_fallback_map.get(pid, 0))
            if is_prev == 1:
                excluded_prevalent += 1
                continue

            if event_col in patient_data.columns:
                ev_inc = int(pd.to_numeric(patient_data[event_col], errors='coerce').fillna(0).max() >= 1)
            elif pid in incident_fallback_map:
                ev_inc = int(incident_fallback_map[pid])
            elif fallback_col and fallback_col in patient_data.columns:
                ev_inc = int(pd.to_numeric(patient_data[fallback_col], errors='coerce').fillna(0).max() >= 1)
            else:
                ev_inc = 0

            concordant_count = (
                (patient_data['physician_mra'] == patient_data['dqn_mra'].astype(int)) &
                (patient_data['physician_sglt2i'] == patient_data['dqn_sglt2i'].astype(int)) &
                (patient_data['physician_rasi'] == patient_data['dqn_rasi'].astype(int))
            ).sum()
            concordance_proportion = (concordant_count / len(patient_data)) * 100.0

            rows.append({
                'patient_id': pid,
                'concordance_proportion': concordance_proportion,
                'event': ev_inc,
                'baseline_stage': stage_map.get(pid, 'Unknown'),
            })

        df_out = pd.DataFrame(rows)
        df_out.attrs['excluded_prevalent'] = excluded_prevalent
        df_out.attrs['filtered_min_visits'] = filtered_min_visits
        return df_out

    @staticmethod
    def _compute_binned_event_curves(df_sub: pd.DataFrame, concordance_col: str = 'concordance_proportion'):
        """Execute compute binned event curves."""
        bins = [0, 20, 40, 60, 80, 100]
        labels = ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%']
        x_positions = [10, 30, 50, 70, 90]
        df_c = df_sub.copy()
        df_c['concordance_group'] = pd.cut(df_c[concordance_col], bins=bins, labels=labels, include_lowest=True)

        group_stats = df_c.groupby('concordance_group').agg({'event': ['sum', 'count', 'mean']})
        group_stats.columns = ['event_count', 'total_count', 'crude_rate']
        group_stats['crude_rate'] = group_stats['crude_rate'] * 100.0
        group_stats['crude_se'] = np.sqrt(
            (group_stats['crude_rate'] / 100.0) * (1.0 - group_stats['crude_rate'] / 100.0)
            / group_stats['total_count'].replace(0, np.nan)
        ) * 100.0

        standard_stages = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Stage 5']
        stage_counts_all = (
            df_c[df_c['baseline_stage'].isin(standard_stages)]
            .groupby('baseline_stage')['patient_id']
            .nunique()
        )
        tot_stage_n = int(stage_counts_all.sum())
        stage_weights = {
            s: (stage_counts_all.get(s, 0) / tot_stage_n) if tot_stage_n > 0 else 0.0
            for s in standard_stages
        }

        out = {
            'x': [], 'bins': [], 'events': [], 'counts': [],
            'std_rate': [], 'std_sem': [],
            'crude_rate': [], 'crude_sem': [],
        }
        for i, lab in enumerate(labels):
            g_sub = df_c[df_c['concordance_group'] == lab]
            cnt = int(group_stats.loc[lab, 'total_count']) if lab in group_stats.index else 0
            if cnt <= 0 or len(g_sub) == 0 or tot_stage_n == 0:
                continue
            st_agg = g_sub[g_sub['baseline_stage'].isin(standard_stages)].groupby('baseline_stage')['event'].agg(['mean', 'count'])
            num, var_num, w_sum = 0.0, 0.0, 0.0
            for s in standard_stages:
                w = stage_weights.get(s, 0.0)
                if w == 0 or s not in st_agg.index:
                    continue
                n_s = int(st_agg.loc[s, 'count'])
                if n_s <= 0:
                    continue
                p_s = float(st_agg.loc[s, 'mean'])
                num += w * p_s
                var_num += (w ** 2) * (p_s * (1.0 - p_s) / n_s)
                w_sum += w
            if w_sum <= 0:
                continue
            out['x'].append(x_positions[i])
            out['bins'].append(lab)
            out['events'].append(int(group_stats.loc[lab, 'event_count']))
            out['counts'].append(cnt)
            out['std_rate'].append(num / w_sum * 100.0)
            out['std_sem'].append(np.sqrt(var_num) / w_sum * 100.0)
            out['crude_rate'].append(float(group_stats.loc[lab, 'crude_rate']))
            out['crude_sem'].append(float(group_stats.loc[lab, 'crude_se']) if not pd.isna(group_stats.loc[lab, 'crude_se']) else 0.0)
        return out

    def _fit_and_render_event_scatter_panel(self, ax, df_concordance: pd.DataFrame,
                                            df_act_ev: pd.DataFrame,
                                            all_res: dict, act_res: dict,
                                            ylabel: str, title: str = None,
                                            outcome_color: str = '#4c78a8',
                                            min_point_n: int = 5,
                                            y_compress_cfg: dict = None):
        """Execute fit and render event scatter panel."""
        import patsy
        import statsmodels.formula.api as smf
        from matplotlib.lines import Line2D

        def _fit_event_cohort(df_in: pd.DataFrame, x_col: str, cohort_key: str):
            d = df_in[['patient_id', 'event', 'baseline_stage', x_col]].copy()
            d = d.rename(columns={x_col: 'x', 'baseline_stage': 'stage'})
            d['x'] = pd.to_numeric(d['x'], errors='coerce')
            d['event'] = pd.to_numeric(d['event'], errors='coerce')
            d['stage'] = d['stage'].astype(str)
            d = d.dropna(subset=['x', 'event', 'stage']).copy()
            stages_sorted = sorted(d['stage'].unique())
            w_map = d['stage'].value_counts(normalize=True).to_dict()

            st_mean = d.groupby('stage')['event'].transform('mean')
            d['ev_adj'] = (d['event'] - st_mean + d['event'].mean()) * 100.0
            d['x_exact'] = d['x'].round(2)
            pts = d.groupby('x_exact', as_index=False).agg(
                n=('patient_id', 'count'),
                ev_adj=('ev_adj', 'mean'),
                ev_crude=('event', lambda s: float(s.mean()) * 100.0),
            )
            pts['ev_adj'] = np.clip(pts['ev_adj'], 0.0, 100.0)
            pts_plot = pts[pts['n'] >= min_point_n].copy()

            mod_lin = smf.logit('event ~ x + C(stage)', data=d).fit(disp=False)
            or10 = float(np.exp(mod_lin.params['x'] * 10.0))
            p_val = float(mod_lin.pvalues['x'])

            x_grid = np.linspace(0.0, 100.0, 101)
            cov_m = mod_lin.cov_params().values
            beta_m = mod_lin.params.values
            Z_by_st = {}
            for st in stages_sorted:
                grid_df = pd.DataFrame({'x': x_grid, 'stage': [st] * len(x_grid)})
                Z_by_st[st] = np.asarray(patsy.build_design_matrices([mod_lin.model.data.design_info], grid_df)[0])

            rate_hat = np.zeros(len(x_grid))
            G_bar = np.zeros_like(Z_by_st[stages_sorted[0]])
            for st in stages_sorted:
                eta = Z_by_st[st] @ beta_m
                p_st = 1.0 / (1.0 + np.exp(-np.clip(eta, -30.0, 30.0)))
                rate_hat += w_map[st] * p_st
                G_bar += (w_map[st] * (p_st * (1.0 - p_st)))[:, None] * Z_by_st[st]
            rate_se = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', G_bar, cov_m, G_bar), 0.0))

            return {
                'cohort': cohort_key,
                'n_total': int(len(d)),
                'n_events': int(d['event'].sum()),
                'pts_plot': pts_plot,
                'x_grid': x_grid,
                'rate_hat': rate_hat * 100.0,
                'rate_lo': np.clip((rate_hat - 1.96 * rate_se) * 100.0, 0.0, 100.0),
                'rate_hi': np.clip((rate_hat + 1.96 * rate_se) * 100.0, 0.0, 100.0),
                'or10': or10,
                'p_val': p_val,
            }

        res_all = _fit_event_cohort(df_concordance, 'concordance_proportion', 'All')
        res_act = _fit_event_cohort(df_act_ev, 'active_concordance_proportion', 'Active-Rx') if len(df_act_ev) > 0 else None

        color_fit = '#555555'
        size_arr = 22.0 + 7.5 * np.sqrt(np.asarray(res_all['pts_plot']['n'], dtype=float))

        ax.scatter(
            res_all['pts_plot']['x_exact'], res_all['pts_plot']['ev_adj'],
            s=size_arr, facecolors=outcome_color, edgecolors='white',
            linewidths=0.7, marker='o', alpha=0.30, zorder=2,
        )

        if res_act is not None:
            ax.fill_between(res_act['x_grid'], res_act['rate_lo'], res_act['rate_hi'],
                            color=color_fit, alpha=0.12, zorder=3)
            ax.plot(res_act['x_grid'], res_act['rate_hat'], color=color_fit, linestyle='-', linewidth=2.2, zorder=5)
        ax.fill_between(res_all['x_grid'], res_all['rate_lo'], res_all['rate_hi'],
                        color=color_fit, alpha=0.06, zorder=2)
        ax.plot(res_all['x_grid'], res_all['rate_hat'], color=color_fit, linestyle='--', dashes=(4, 2.2), linewidth=1.8, zorder=4)

        if len(act_res.get('x', [])) > 0:
            act_x_shift = [xv + 1.4 for xv in act_res['x']]
            yerr_act_lo = [min(y, 1.96 * sem) for y, sem in zip(act_res['std_rate'], act_res['std_sem'])]
            yerr_act_hi = [1.96 * sem for sem in act_res['std_sem']]
            ax.errorbar(act_x_shift, act_res['std_rate'], yerr=[yerr_act_lo, yerr_act_hi],
                        fmt='none', color=outcome_color, alpha=0.52, capsize=4.0, capthick=1.4, elinewidth=1.4, zorder=6)
            ax.plot(act_x_shift, act_res['std_rate'], color=outcome_color, linestyle='-', marker='o',
                    linewidth=2.1, markersize=6.8, alpha=0.95, markeredgecolor='white', markeredgewidth=1.1, zorder=7)
        if len(all_res.get('x', [])) > 0:
            yerr_all_lo = [min(y, 1.96 * sem) for y, sem in zip(all_res['std_rate'], all_res['std_sem'])]
            yerr_all_hi = [1.96 * sem for sem in all_res['std_sem']]
            ax.errorbar(all_res['x'], all_res['std_rate'], yerr=[yerr_all_lo, yerr_all_hi],
                        fmt='none', color=outcome_color, alpha=0.38, capsize=3.6, capthick=1.2, elinewidth=1.2, zorder=5)
            ax.plot(all_res['x'], all_res['std_rate'], color=outcome_color, linestyle='--', dashes=(4, 2.2), marker='s',
                    linewidth=1.8, markersize=6.2, alpha=0.92, markerfacecolor='white',
                    markeredgecolor=outcome_color, markeredgewidth=1.6, zorder=6)

        if y_compress_cfg is not None:
            y_break = float(y_compress_cfg['y_break'])
            k_comp = float(y_compress_cfg['k'])
            y_max = float(y_compress_cfg['y_max'])
            yticks = list(y_compress_cfg['yticks'])
            y_min = -y_break * 0.06

            def _fwd(y):
                y_arr = np.asarray(y, dtype=float)
                return np.where(y_arr <= y_break, y_arr, y_break + k_comp * (y_arr - y_break))

            def _inv(z):
                z_arr = np.asarray(z, dtype=float)
                return np.where(z_arr <= y_break, z_arr, y_break + (z_arr - y_break) / k_comp)

            ax.set_yscale('function', functions=(_fwd, _inv))
            ax.axhline(y_break, color='#999999', linestyle=':', linewidth=1.0, alpha=0.7, zorder=1)
        else:
            max_candidates = [float(res_all['pts_plot']['ev_adj'].max()) if len(res_all['pts_plot']) > 0 else 10.0]
            max_candidates += [y + 1.96 * s for y, s in zip(all_res['std_rate'], all_res['std_sem'])]
            max_candidates.append(float(np.max(res_all['rate_hi'])))
            if len(act_res.get('x', [])) > 0:
                max_candidates += [y + 1.96 * s for y, s in zip(act_res['std_rate'], act_res['std_sem'])]
            if res_act is not None:
                max_candidates.append(float(np.max(res_act['rate_hi'])))
            raw_top = max(max_candidates)
            target_top = raw_top * 1.38
            step = 5 if target_top <= 45 else 10
            y_max = min(100.0, max(20.0, float(int(np.ceil(target_top / step) * step))))
            y_min = -y_max * 0.04
            yticks = None

        trend_txt = (
            f"Linear trend (stage-adjusted):\n"
            f"  Active treatment (N={res_act['n_total']:,}): OR = {res_act['or10']:.3f} / +10%\n"
            f"  All (N={res_all['n_total']:,}): OR = {res_all['or10']:.3f} / +10%"
        ) if res_act is not None else f"All (N={res_all['n_total']:,}): OR = {res_all['or10']:.3f} / +10%"
        ax.text(0.03, 0.96, trend_txt, transform=ax.transAxes, ha='left', va='top', fontsize=8.4,
                bbox=dict(boxstyle='round,pad=0.38', facecolor='white', edgecolor='#cccccc', alpha=0.95), zorder=8)

        handles = []
        if res_act is not None:
            handles.append(Line2D([0], [0], color=outcome_color, lw=2.1, ls='-', marker='o', markersize=6.3,
                                  markerfacecolor=outcome_color, markeredgecolor='white', markeredgewidth=1.0,
                                  label='Active treatment — Binned'))
        handles.append(Line2D([0], [0], color=outcome_color, lw=1.8, ls='--', dashes=(4, 2.2), marker='s', markersize=5.8,
                              markerfacecolor='white', markeredgecolor=outcome_color, markeredgewidth=1.5,
                              label='All — Binned'))
        if res_act is not None:
            handles.append(Line2D([0], [0], color=color_fit, lw=2.2, ls='-', label='Active treatment — Linear fit'))
        handles.append(Line2D([0], [0], color=color_fit, lw=1.8, ls='--', dashes=(4, 2.2), label='All — Linear fit'))
        ax.legend(handles=handles, loc='upper right', fontsize=8.2, handlelength=3.2,
                  frameon=True, fancybox=True, shadow=True, framealpha=0.95)

        if title:
            ax.set_title(title, fontsize=12.5, fontweight='bold', pad=10, loc='left')
        ax.set_xlabel('Model-concordant proportion (%)', fontsize=12, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=12, fontweight='bold')
        ax.set_xlim(-4, 104)
        ax.set_ylim(y_min, y_max)
        if yticks is not None:
            ax.set_yticks(yticks)
            ax.set_yticklabels([f'{int(t)}' for t in yticks], fontsize=10.5)
        else:
            yticks_auto = [t for t in ax.get_yticks() if 0 <= t <= y_max + 1e-6]
            if yticks_auto:
                ax.set_yticks(yticks_auto)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=10.5)
        ax.tick_params(axis='y', labelsize=10.5)
        ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.8)

        return {'all': res_all, 'active_rx': res_act}

    @staticmethod
    def _get_event_y_compress_cfg(event_key: str) -> dict:
        """Execute get event y compress cfg."""
        cfg_map = {
            'death':  {'y_break': 8.0,  'k': 0.16, 'y_max': 40.0, 'yticks': [0, 2, 4, 6, 8, 20, 40]},
            'kf':     {'y_break': 20.0, 'k': 0.20, 'y_max': 80.0, 'yticks': [0, 5, 10, 15, 20, 40, 60, 80]},
            'cvd':    {'y_break': 30.0, 'k': 0.25, 'y_max': 90.0, 'yticks': [0, 10, 20, 30, 50, 70, 90]},
            'hf':     {'y_break': 15.0, 'k': 0.18, 'y_max': 65.0, 'yticks': [0, 5, 10, 15, 30, 45, 60]},
            'stroke': {'y_break': 20.0, 'k': 0.20, 'y_max': 70.0, 'yticks': [0, 5, 10, 15, 20, 40, 60]},
        }
        return cfg_map.get(event_key, None)

    def _plot_concordance_relationship_event_rate(self, df_policies: pd.DataFrame, event_col: str,
                                                 event_name: str, save_path: str = None,
                                                 prevalent_col: str = None, fallback_col: str = None,
                                                 plot_key: str = None, is_mortality: bool = False):
        event_key = 'death' if is_mortality else event_name.lower()
        if event_col not in df_policies.columns and (fallback_col is None or fallback_col not in df_policies.columns):
            print(f"\nSkipping {event_name} concordance plot: missing column {event_col}")
            return

        if save_path is None:
            base_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_mortality_path()))
            save_path = os.path.join(base_dir, f'concordance_relationship_{event_name.lower()}.png')
        save_path = ensure_dir(save_path)
        if plot_key is None:
            plot_key = f'concordance_relationship_{event_name.lower()}'

        print(f"\nGenerating concordance vs incident {event_name} plot...")

        total_patients_in_data = df_policies['patient_id'].nunique()
        df_concordance = self._resolve_patient_event_status(
            df_policies,
            event_key=event_key,
            event_col=event_col,
            prevalent_col=prevalent_col,
            fallback_col=fallback_col,
        )
        excluded_prevalent = int(df_concordance.attrs.get('excluded_prevalent', 0))
        filtered_patients = int(df_concordance.attrs.get('filtered_min_visits', 0))

        if len(df_concordance) == 0:
            print(f"Warning: insufficient at-risk patients for {event_name} concordance plot")
            return

        total_events = int(df_concordance['event'].sum())
        total_patients = int(len(df_concordance))
        event_rate = (total_events / total_patients * 100.0) if total_patients > 0 else 0.0

        print(f"\n{event_name} incident risk-set summary:")
        print(f"  Total patients in dataset: {total_patients_in_data}")
        print(f"  Excluded baseline-prevalent patients: {excluded_prevalent}")
        print(f"  Filtered patients (<{self.min_visits_for_concordance} transitions): {filtered_patients}")
        print(f"  At-risk cohort size: {total_patients}")
        print(f"  Incident {event_name} events: {total_events} ({event_rate:.2f}%)")

        if total_events == 0:
            print(f"\nWarning: zero incident {event_name} events in risk set; skipping plot")
            return

        all_res = self._compute_binned_event_curves(df_concordance, 'concordance_proportion')
        if len(all_res['x']) == 0:
            print("Warning: no valid data points available for plotting")
            return

        df_act_map = self._compute_active_rx_concordance(df_policies)
        df_act_ev = df_concordance.merge(df_act_map, on='patient_id', how='inner')
        act_res = self._compute_binned_event_curves(df_act_ev, 'active_concordance_proportion') if len(df_act_ev) > 0 else {'x': []}

        fig, ax = plt.subplots(figsize=(8.2, 5.6))
        ylabel = 'Incident mortality rate (stage-std, %)' if is_mortality else f'Incident {event_name} rate (stage-std, %)'
        self._fit_and_render_event_scatter_panel(
            ax=ax, df_concordance=df_concordance, df_act_ev=df_act_ev,
            all_res=all_res, act_res=act_res, ylabel=ylabel, title=None,
            outcome_color='#4c78a8', min_point_n=5,
            y_compress_cfg=self._get_event_y_compress_cfg(event_key),
        )
        plt.tight_layout(h_pad=1.6)
        save_plot(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved concordance vs incident {event_name} plot to: {save_path}")
        for b, tc, ec, sr, ss, cr in zip(
            all_res['bins'], all_res['counts'], all_res['events'],
            all_res['std_rate'], all_res['std_sem'], all_res['crude_rate']
        ):
            print(f"    [All]       {b}: at-risk={tc}, incident={ec}, stage-std={sr:.2f}% ± {1.96*ss:.2f}%, crude={cr:.2f}%")
        if len(act_res['x']) > 0:
            for b, tc, ec, sr, ss, cr in zip(
                act_res['bins'], act_res['counts'], act_res['events'],
                act_res['std_rate'], act_res['std_sem'], act_res['crude_rate']
            ):
                print(f"    [Active-Rx] {b}: at-risk={tc}, incident={ec}, stage-std={sr:.2f}% ± {1.96*ss:.2f}%, crude={cr:.2f}%")

        series_std = 'mortality_rate_stage_std_pct' if is_mortality else 'event_rate_stage_std_pct'
        series_crude = 'mortality_rate_crude_pct' if is_mortality else 'event_rate_crude_pct'
        series_act_std = 'mortality_rate_active_rx_stage_std_pct' if is_mortality else 'event_rate_active_rx_stage_std_pct'
        series_act_crude = 'mortality_rate_active_rx_crude_pct' if is_mortality else 'event_rate_active_rx_crude_pct'
        count_kw_all = {'deaths': all_res['events']} if is_mortality else {'events': all_res['events']}
        self._append_concordance_xy(
            plot_key=plot_key, series_key=series_std,
            x=all_res['x'], y=all_res['std_rate'], concordance_group=all_res['bins'],
            n=all_res['counts'], sem=all_res['std_sem'],
            ci95_half_width=[1.96 * s for s in all_res['std_sem']],
            **count_kw_all,
        )
        self._append_concordance_xy(
            plot_key=plot_key, series_key=series_crude,
            x=all_res['x'], y=all_res['crude_rate'], concordance_group=all_res['bins'],
            n=all_res['counts'], sem=all_res['crude_sem'],
            ci95_half_width=[1.96 * s for s in all_res['crude_sem']],
            **count_kw_all,
        )
        if len(act_res['x']) > 0:
            count_kw_act = {'deaths': act_res['events']} if is_mortality else {'events': act_res['events']}
            self._append_concordance_xy(
                plot_key=plot_key, series_key=series_act_std,
                x=act_res['x'], y=act_res['std_rate'], concordance_group=act_res['bins'],
                n=act_res['counts'], sem=act_res['std_sem'],
                ci95_half_width=[1.96 * s for s in act_res['std_sem']],
                **count_kw_act,
            )
            self._append_concordance_xy(
                plot_key=plot_key, series_key=series_act_crude,
                x=act_res['x'], y=act_res['crude_rate'], concordance_group=act_res['bins'],
                n=act_res['counts'], sem=act_res['crude_sem'],
                ci95_half_width=[1.96 * s for s in act_res['crude_sem']],
                **count_kw_act,
            )
        csv_path = self.export_concordance_plots_xy_csv()
        print(f"Updated concordance XY source CSV: {csv_path}")
        plt.close()

    def plot_combined_figure5_figure6(self, df_policies: pd.DataFrame, save_dir: str = None):
        """Execute plot combined figure5 figure6."""
        if save_dir is None:
            save_dir = self.results_dir if self.results_dir else os.path.dirname(
                self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_mortality_path())
            )
        df_act_map = self._compute_active_rx_concordance(df_policies)
        src_rows = []

        def _prep_panel(event_key, event_col, prevalent_col, fallback_col):
            df_ev = self._resolve_patient_event_status(
                df_policies, event_key=event_key, event_col=event_col,
                prevalent_col=prevalent_col, fallback_col=fallback_col,
            )
            all_r = self._compute_binned_event_curves(df_ev, 'concordance_proportion')
            df_act_e = df_ev.merge(df_act_map, on='patient_id', how='inner')
            act_r = self._compute_binned_event_curves(df_act_e, 'active_concordance_proportion') if len(df_act_e) > 0 else {'x': []}
            return df_ev, df_act_e, all_r, act_r

        def _collect_rows(endpoint_name, fit_res, all_r, act_r):
            for c_key in ['all', 'active_rx']:
                r = fit_res.get(c_key)
                if r is None:
                    continue
                for _, pr in r['pts_plot'].iterrows():
                    src_rows.append({
                        'endpoint': endpoint_name, 'cohort': r['cohort'], 'record_type': 'exact_scatter_point',
                        'x_concordance_pct': float(pr['x_exact']), 'n_patients': int(pr['n']),
                        'rate_stage_std_pct': round(float(pr['ev_adj']), 4),
                        'ci95_low': '', 'ci95_high': '',
                    })
                for i in range(len(r['x_grid'])):
                    src_rows.append({
                        'endpoint': endpoint_name, 'cohort': r['cohort'], 'record_type': 'linear_fitted_curve',
                        'x_concordance_pct': float(r['x_grid'][i]), 'n_patients': r['n_total'],
                        'rate_stage_std_pct': round(float(r['rate_hat'][i]), 4),
                        'ci95_low': round(float(r['rate_lo'][i]), 4),
                        'ci95_high': round(float(r['rate_hi'][i]), 4),
                    })
            for c_lbl, b_r in [('All', all_r), ('Active-Rx', act_r)]:
                if len(b_r.get('x', [])) == 0:
                    continue
                for x_v, n_v, y_v, se_v in zip(b_r['x'], b_r['counts'], b_r['std_rate'], b_r['std_sem']):
                    src_rows.append({
                        'endpoint': endpoint_name, 'cohort': c_lbl, 'record_type': 'binned_polyline',
                        'x_concordance_pct': float(x_v), 'n_patients': int(n_v),
                        'rate_stage_std_pct': round(float(y_v), 4),
                        'ci95_low': round(max(0.0, float(y_v - 1.96 * se_v)), 4),
                        'ci95_high': round(min(100.0, float(y_v + 1.96 * se_v)), 4),
                    })

        fig5, (ax5a, ax5b) = plt.subplots(2, 1, figsize=(8.2, 10.6))
        fig5_specs = [
            (ax5a, 'Mortality', 'death', 'next_death', None, 'next_death',
             '(a) All-cause mortality', 'Incident mortality rate (stage-std, %)'),
            (ax5b, 'KF', 'kf', 'incident_kf', 'baseline_prevalent_kf', 'next_kf',
             '(b) Kidney failure (KF)', 'Incident KF rate (stage-std, %)'),
        ]
        for ax_i, ep_name, ekey, ecol, pcol, fcol, ttl, ylab in fig5_specs:
            df_ev, df_act_e, all_r, act_r = _prep_panel(ekey, ecol, pcol, fcol)
            fit_r = self._fit_and_render_event_scatter_panel(
                ax=ax_i, df_concordance=df_ev, df_act_ev=df_act_e,
                all_res=all_r, act_res=act_r, ylabel=ylab, title=ttl,
                outcome_color='#4c78a8', min_point_n=5,
                y_compress_cfg=self._get_event_y_compress_cfg(ekey),
            )
            _collect_rows(ep_name, fit_r, all_r, act_r)
        plt.tight_layout(h_pad=1.6)
        fig5_path = ensure_dir(os.path.join(save_dir, 'Figure_5_mortality_kf_vs_concordance.png'))
        save_plot(fig5_path, dpi=300, bbox_inches='tight')
        plt.close(fig5)
        print(f"Saved multi-panel Figure 5 to: {fig5_path}")

        fig6, (ax6a, ax6b, ax6c) = plt.subplots(3, 1, figsize=(8.2, 15.2))
        fig6_specs = [
            (ax6a, 'CVD', 'cvd', 'incident_cvd', 'baseline_prevalent_cvd', 'next_cvd',
             '(a) Cardiovascular disease (CVD)', 'Incident CVD rate (stage-std, %)'),
            (ax6b, 'HF', 'hf', 'incident_hf', 'baseline_prevalent_hf', 'next_hf',
             '(b) Heart failure (HF)', 'Incident HF rate (stage-std, %)'),
            (ax6c, 'Stroke', 'stroke', 'incident_stroke', 'baseline_prevalent_stroke', 'next_stroke',
             '(c) Stroke', 'Incident Stroke rate (stage-std, %)'),
        ]
        for ax_i, ep_name, ekey, ecol, pcol, fcol, ttl, ylab in fig6_specs:
            df_ev, df_act_e, all_r, act_r = _prep_panel(ekey, ecol, pcol, fcol)
            fit_r = self._fit_and_render_event_scatter_panel(
                ax=ax_i, df_concordance=df_ev, df_act_ev=df_act_e,
                all_res=all_r, act_res=act_r, ylabel=ylab, title=ttl,
                outcome_color='#4c78a8', min_point_n=5,
                y_compress_cfg=self._get_event_y_compress_cfg(ekey),
            )
            _collect_rows(ep_name, fit_r, all_r, act_r)
        plt.tight_layout(h_pad=1.6)
        fig6_path = ensure_dir(os.path.join(save_dir, 'Figure_6_cvd_hf_stroke_vs_concordance.png'))
        save_plot(fig6_path, dpi=300, bbox_inches='tight')
        plt.close(fig6)
        print(f"Saved multi-panel Figure 6 to: {fig6_path}")

        src_csv = ensure_dir(os.path.join(save_dir, 'Figure_5_6_continuous_endpoints_fit_data.csv'))
        pd.DataFrame(src_rows).to_csv(src_csv, index=False, encoding='utf-8-sig')
        print(f"Saved Figures 5-6 continuous fit source data to: {src_csv}")

    def export_s4_active_concordance_summary(self, df_policies: pd.DataFrame, save_path: str = None) -> pd.DataFrame:
        """Execute export s4 active concordance summary."""
        base_dir = self.results_dir if self.results_dir else os.path.dirname(
            self._get_save_path(EvaluationOutputPaths.get_egfr_goal_results_path())
        )
        if save_path is None:
            save_path = os.path.join(base_dir, 'Supp_Table_S4_active_concordance_summary.csv')
        save_path = ensure_dir(save_path)
        print("\nExporting active-treatment concordance sensitivity summary (Supp_Table_S4_active_concordance_summary.csv)...")

        df_bf = self._build_patient_baseline_followup(df_policies).copy()
        df_bf = df_bf.dropna(subset=['baseline_egfr', 'final_egfr', 'baseline_stage_num', 'concordance_proportion'])
        df_bf = df_bf[(df_bf['baseline_egfr'] > 0) & (df_bf['final_egfr'] > 0)].copy()
        df_bf['primary_stage'] = df_bf['baseline_stage_num'].astype(int).map(lambda s: f'Stage {s}')
        df_bf['egfr_goal_hit'] = self._is_egfr_goal_achieved(df_bf['final_egfr'], df_bf['baseline_stage_num']).astype(int)

        df_act_map = self._compute_active_rx_concordance(df_policies)
        df_bf = df_bf.merge(df_act_map, on='patient_id', how='left')
        df_bf['active_total_visits'] = df_bf['active_total_visits'].fillna(0).astype(int)
        df_bf['active_concordant_visits'] = df_bf['active_concordant_visits'].fillna(0).astype(int)

        outcome_specs = [
            ('Mortality', 'death', 'next_death', None, 'next_death', True),
            ('KF', 'kf', 'incident_kf', 'baseline_prevalent_kf', 'next_kf', False),
            ('CVD', 'cvd', 'incident_cvd', 'baseline_prevalent_cvd', 'next_cvd', False),
            ('HF', 'hf', 'incident_hf', 'baseline_prevalent_hf', 'next_hf', False),
            ('Stroke', 'stroke', 'incident_stroke', 'baseline_prevalent_stroke', 'next_stroke', False),
        ]
        ev_tables = {}
        for name, ekey, ecol, pcol, fcol, is_m in outcome_specs:
            ev_df = self._resolve_patient_event_status(
                df_policies, event_key=ekey, event_col=ecol, prevalent_col=pcol, fallback_col=fcol
            )
            ev_tables[name] = ev_df

        rows = []

        df_80 = df_bf[df_bf['concordance_proportion'] > 80.0].copy()
        subgroups = [
            ('80-100% Active-Rx concordant (>=1 non-0==0 match)', df_80[df_80['active_concordant_visits'] >= 1]),
            ('80-100% Pure 0==0 concordant (0 active-Rx match)', df_80[df_80['active_concordant_visits'] == 0]),
        ]
        for label, sg in subgroups:
            n_sg = int(len(sg))
            pids_sg = set(sg['patient_id'])
            s1 = float((sg['baseline_stage_num'] == 1).mean() * 100.0) if n_sg > 0 else np.nan
            s2 = float((sg['baseline_stage_num'] == 2).mean() * 100.0) if n_sg > 0 else np.nan
            s3 = float((sg['baseline_stage_num'] == 3).mean() * 100.0) if n_sg > 0 else np.nan
            s4 = float((sg['baseline_stage_num'] >= 4).mean() * 100.0) if n_sg > 0 else np.nan
            rows.append({
                'part': 'Part1_80_100_Decomp', 'outcome': 'Baseline_Stage_Mix',
                'group': label, 'n_patients': n_sg, 'events_or_achieved': '',
                'crude_rate_or_mean': f'S1:{s1:.1f}% / S2:{s2:.1f}% / S3:{s3:.1f}% / S4:{s4:.1f}%' if n_sg > 0 else '',
                'stage_std_rate_or_mean': '', 'ci95_low': '', 'ci95_high': '',
                'diff_high_vs_low': '', 'diff_ci95': '', 'wald_p': '',
            })
            if n_sg > 0:
                g_hit = int(sg['egfr_goal_hit'].sum())
                rows.append({
                    'part': 'Part1_80_100_Decomp', 'outcome': 'Final_eGFR_Goal_PlanB',
                    'group': label, 'n_patients': n_sg, 'events_or_achieved': g_hit,
                    'crude_rate_or_mean': round(g_hit / n_sg * 100.0, 2),
                    'stage_std_rate_or_mean': '', 'ci95_low': '', 'ci95_high': '',
                    'diff_high_vs_low': '', 'diff_ci95': '', 'wald_p': '',
                })
                rows.append({
                    'part': 'Part1_80_100_Decomp', 'outcome': 'Final_eGFR_Mean',
                    'group': label, 'n_patients': n_sg, 'events_or_achieved': n_sg,
                    'crude_rate_or_mean': round(float(sg['final_egfr'].mean()), 2),
                    'stage_std_rate_or_mean': '', 'ci95_low': '', 'ci95_high': '',
                    'diff_high_vs_low': '', 'diff_ci95': '', 'wald_p': '',
                })
                for name, *_ in outcome_specs:
                    ev_sg = ev_tables[name][ev_tables[name]['patient_id'].isin(pids_sg)]
                    n_ev = int(len(ev_sg))
                    c_ev = int(ev_sg['event'].sum()) if n_ev > 0 else 0
                    rows.append({
                        'part': 'Part1_80_100_Decomp', 'outcome': f'Incident_{name}',
                        'group': label, 'n_patients': n_ev, 'events_or_achieved': c_ev,
                        'crude_rate_or_mean': round(c_ev / n_ev * 100.0, 2) if n_ev > 0 else '',
                        'stage_std_rate_or_mean': '', 'ci95_low': '', 'ci95_high': '',
                        'diff_high_vs_low': '', 'diff_ci95': '', 'wald_p': '',
                    })

        def _stage_std_group_stat(df_in, val_col, stage_col, group_col, group_order, is_binary=True):
            stages = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Stage 5']
            sc = df_in[df_in[stage_col].isin(stages)].groupby(stage_col)['patient_id'].nunique()
            tot_n = int(sc.sum())
            w_map = {s: sc.get(s, 0) / tot_n for s in stages} if tot_n > 0 else {}
            res = {}
            for g in group_order:
                sub = df_in[df_in[group_col] == g]
                n_g = int(len(sub))
                if n_g == 0 or tot_n == 0:
                    res[g] = {'n': 0, 'ev': 0, 'crude': np.nan, 'std': np.nan, 'se': np.nan}
                    continue
                ev_g = int(sub[val_col].sum()) if is_binary else n_g
                crude_g = float(sub[val_col].mean()) * (100.0 if is_binary else 1.0)
                num, var_num, w_sum = 0.0, 0.0, 0.0
                for s in stages:
                    w = w_map.get(s, 0.0)
                    if w == 0:
                        continue
                    s_vals = sub[sub[stage_col] == s][val_col].dropna()
                    n_s = len(s_vals)
                    if n_s == 0:
                        continue
                    if is_binary:
                        p_s = float(s_vals.mean())
                        num += w * p_s
                        var_num += (w ** 2) * (p_s * (1.0 - p_s) / n_s)
                    else:
                        m_s = float(s_vals.mean())
                        v_s = float(s_vals.var(ddof=1)) if n_s > 1 else 0.0
                        num += w * m_s
                        var_num += (w ** 2) * (v_s / n_s)
                    w_sum += w
                scale = 100.0 if is_binary else 1.0
                std_val = (num / w_sum * scale) if w_sum > 0 else np.nan
                se_val = (np.sqrt(var_num) / w_sum * scale) if w_sum > 0 else np.nan
                res[g] = {'n': n_g, 'ev': ev_g, 'crude': crude_g, 'std': std_val, 'se': se_val}
            return res

        def _append_part2_block(part_name, outcome_name, df_in, val_col, stage_col, bin_edges, bin_labels, low_lab, high_lab, is_binary=True):
            df_t = df_in.copy()
            df_t['_grp'] = pd.cut(df_t['active_concordance_proportion'], bins=bin_edges, labels=bin_labels, include_lowest=True)
            stats_map = _stage_std_group_stat(df_t, val_col, stage_col, '_grp', bin_labels, is_binary=is_binary)
            lo, hi = stats_map[low_lab], stats_map[high_lab]
            diff = hi['std'] - lo['std'] if (not pd.isna(hi['std']) and not pd.isna(lo['std'])) else np.nan
            se_d = np.sqrt(hi['se'] ** 2 + lo['se'] ** 2) if (not pd.isna(hi['se']) and not pd.isna(lo['se'])) else np.nan
            p_w = float(2.0 * (1.0 - stats.norm.cdf(abs(diff) / se_d))) if (not pd.isna(se_d) and se_d > 0) else np.nan
            for g in bin_labels:
                st = stats_map[g]
                ci_lo = st['std'] - 1.96 * st['se'] if not pd.isna(st['std']) else np.nan
                ci_hi = st['std'] + 1.96 * st['se'] if not pd.isna(st['std']) else np.nan
                is_hi = (g == high_lab)
                rows.append({
                    'part': part_name,
                    'outcome': outcome_name,
                    'group': g,
                    'n_patients': st['n'],
                    'events_or_achieved': st['ev'],
                    'crude_rate_or_mean': round(st['crude'], 2) if not pd.isna(st['crude']) else '',
                    'stage_std_rate_or_mean': round(st['std'], 2) if not pd.isna(st['std']) else '',
                    'ci95_low': round(ci_lo, 2) if not pd.isna(ci_lo) else '',
                    'ci95_high': round(ci_hi, 2) if not pd.isna(ci_hi) else '',
                    'diff_high_vs_low': round(diff, 2) if (is_hi and not pd.isna(diff)) else '',
                    'diff_ci95': f"[{diff - 1.96 * se_d:.2f}, {diff + 1.96 * se_d:.2f}]" if (is_hi and not pd.isna(se_d)) else '',
                    'wald_p': ("<0.001" if p_w < 0.001 else f"{p_w:.3f}") if (is_hi and not pd.isna(p_w)) else '',
                })

        df_act_bf = df_bf[df_bf['active_total_visits'] >= 1].copy()
        if len(df_act_bf) > 0:
            for pname, edges, labs, lo_l, hi_l in [
                ('Part2_ActiveRx_3Group', [-0.01, 33.3333, 66.6667, 100.0], ['Low (<=33%)', 'Medium (33-66%)', 'High (>66%)'], 'Low (<=33%)', 'High (>66%)'),
                ('Part2_ActiveRx_5Bin', [0, 20, 40, 60, 80, 100], ['0-20%', '20-40%', '40-60%', '60-80%', '80-100%'], '0-20%', '80-100%'),
            ]:
                _append_part2_block(pname, 'Final_eGFR_Goal_PlanB', df_act_bf, 'egfr_goal_hit', 'primary_stage', edges, labs, lo_l, hi_l, is_binary=True)
                _append_part2_block(pname, 'Final_eGFR_Mean', df_act_bf, 'final_egfr', 'primary_stage', edges, labs, lo_l, hi_l, is_binary=False)
                for name, *_ in outcome_specs:
                    ev_act = ev_tables[name].merge(df_act_map[['patient_id', 'active_concordance_proportion']], on='patient_id', how='inner')
                    if len(ev_act) > 0:
                        _append_part2_block(pname, f'Incident_{name}', ev_act, 'event', 'baseline_stage', edges, labs, lo_l, hi_l, is_binary=True)

        df_s4 = pd.DataFrame(rows)
        df_s4.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"Saved active-treatment concordance summary to: {save_path} ({len(df_s4)} rows)")
        return df_s4

    def plot_concordance_relationship_cvd(self, df_policies: pd.DataFrame, save_path: str = None):
        return self._plot_concordance_relationship_event_rate(
            df_policies, event_col='incident_cvd', event_name='CVD',
            prevalent_col='baseline_prevalent_cvd', fallback_col='next_cvd', save_path=save_path,
        )

    def plot_concordance_relationship_kf(self, df_policies: pd.DataFrame, save_path: str = None):
        return self._plot_concordance_relationship_event_rate(
            df_policies, event_col='incident_kf', event_name='KF',
            prevalent_col='baseline_prevalent_kf', fallback_col='next_kf', save_path=save_path,
        )

    def plot_concordance_relationship_hf(self, df_policies: pd.DataFrame, save_path: str = None):
        return self._plot_concordance_relationship_event_rate(
            df_policies, event_col='incident_hf', event_name='HF',
            prevalent_col='baseline_prevalent_hf', fallback_col='next_hf', save_path=save_path,
        )

    def plot_concordance_relationship_stroke(self, df_policies: pd.DataFrame, save_path: str = None):
        return self._plot_concordance_relationship_event_rate(
            df_policies, event_col='incident_stroke', event_name='Stroke',
            prevalent_col='baseline_prevalent_stroke', fallback_col='next_stroke', save_path=save_path,
        )

    def run_full_evaluation_from_policies(self, df_policies: pd.DataFrame):
        """Execute run full evaluation from policies."""
        print("=" * 60)
        print("CKD Offline CQL-DDQN Policy Evaluation & Visualization")
        if self.results_dir:
            print(f"Results directory: {self.results_dir}")
        print(f"Transition records: {len(df_policies)}, unique patients: {df_policies['patient_id'].nunique()}")
        print("=" * 60)
        self._concordance_xy_rows = []

        self.plot_treatment_policy_heatmaps(df_policies)
        
        self.plot_treatment_policy_by_stage_heatmaps(df_policies)
        
        self.plot_treatment_policy_baseline_heatmaps(df_policies)
        
        df_results = self.calculate_egfr_goal_achieving(df_policies)
        
        self.export_manuscript_table2(df_policies)
        
        self.plot_concordance_relationship(df_policies)
        self.plot_concordance_continuous_scatter_fit(df_policies)
        
        self.plot_concordance_relationship_mortality(df_policies)

        self.plot_concordance_relationship_cvd(df_policies)
        self.plot_concordance_relationship_kf(df_policies)
        self.plot_concordance_relationship_hf(df_policies)
        self.plot_concordance_relationship_stroke(df_policies)

        self.plot_concordance_relationship_by_stage(df_policies)
        self.export_egfr_average_levels_table_csv(df_policies)
        self.export_s4_active_concordance_summary(df_policies)
        self.plot_guideline_medication_use_by_concordance(df_policies)
        
        policy_analysis_path = self._get_save_path(EvaluationOutputPaths.get_policy_analysis_path())
        egfr_goal_results_path = self._get_save_path(EvaluationOutputPaths.get_egfr_goal_results_path())
        df_policies.to_csv(policy_analysis_path, index=False)
        df_results.to_csv(egfr_goal_results_path, index=False)
        
        print("\n" + "=" * 60)
        print("Evaluation completed!")
        print("=" * 60)
        print("\nGenerated artifacts:")
        print(f"  1. Policy heatmaps (by eGFR change): {self._get_save_path(EvaluationOutputPaths.get_treatment_policy_heatmaps_path())}")
        print(f"  2. Policy heatmaps (by CKD stage): {self._get_save_path(EvaluationOutputPaths.get_treatment_policy_by_stage_heatmaps_path())}")
        print(f"  3. Baseline policy heatmaps: {self._get_save_path(EvaluationOutputPaths.get_treatment_policy_baseline_heatmaps_path())}")
        print(f"  4. Manuscript Table 1: {os.path.join(self.results_dir or os.path.dirname(egfr_goal_results_path), 'Table_2.md')} / Table_2.csv")
        print(f"  5. Concordance vs eGFR outcomes (Figure 4): {self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_path())}")
        print(f"  6. Concordance vs mortality: {self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_mortality_path())}")
        mortality_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_mortality_path()))
        print(f"  7. Concordance vs incident endpoints (CVD/KF/HF/Stroke): {mortality_dir}/concordance_relationship_*.png")
        
        concordance_dir = os.path.dirname(self._get_save_path(EvaluationOutputPaths.get_concordance_relationship_path()))
        print(f"  8. Stage-stratified concordance plots: {concordance_dir}/concordance_relationship_*.png")
        print(f"  9. Stage-stratified summary report: {concordance_dir}/concordance_relationship_by_stage_report.md")
        print(f"  10. Policy transition analysis CSV: {policy_analysis_path}")
        print(f"  11. eGFR goal achievement CSV: {egfr_goal_results_path}")
        print(f"  12. Mean eGFR levels CSV: {self._get_save_path(EvaluationOutputPaths.get_egfr_average_results_path())}")
        print(f"  13. GDMT medication rate plot: {self._get_save_path(EvaluationOutputPaths.get_medication_concordance_path())}")
        return df_results

    def run_full_evaluation(self, num_episodes: int = 2000):
        """Execute run full evaluation."""
        df_policies = self.collect_treatment_policies(num_episodes)
        return self.run_full_evaluation_from_policies(df_policies)


def run_kfold_oof_evaluation(k_splits: int = 5, results_dir: str = None, per_fold_eval: bool = False):
    """Execute run kfold oof evaluation."""
    init_directories()
    processed_data_path = DataPaths.get_processed_data_path()
    features_file = DataPaths.get_features_list_path()
    bert_path = DataPaths.get_bert_embeddings_path()
    df = pd.read_csv(processed_data_path)
    with open(features_file, 'r', encoding='utf-8') as f:
        features_list = json.load(f).get('features', [])
    bert_embeddings = np.load(bert_path) if os.path.exists(bert_path) else None

    patient_ids = df['pid'].unique()
    gkf = GroupKFold(n_splits=k_splits)
    X = np.zeros(len(patient_ids))
    splits = list(gkf.split(X, groups=patient_ids))

    assign_path = TrainingOutputPaths.get_fold_assignments_path()
    if os.path.exists(assign_path):
        df_assign = pd.read_csv(assign_path)
        assign_map = dict(zip(df_assign['pid'], df_assign['fold']))
        for f_idx, (_, va_idx) in enumerate(splits, start=1):
            for pid in patient_ids[va_idx]:
                assert assign_map.get(pid) == f_idx, f"Fold assignment mismatch: pid={pid}, expected fold={f_idx}, got {assign_map.get(pid)}"
        print(f"Verified 100% alignment between {assign_path} and GroupKFold splits.")

    eval_root = results_dir if results_dir else BasePaths.get_evaluation_dir()
    oof_policy_dfs = []
    fold_summaries = []

    for fold_index, (train_idx, val_idx) in enumerate(splits, start=1):
        model_path = ModelPaths.get_fold_model_path(fold_index)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Missing fold {fold_index} checkpoint: {model_path}")

        train_pids = set(patient_ids[train_idx])
        val_pids = set(patient_ids[val_idx])
        assert len(train_pids & val_pids) == 0, f"Train/validation patient overlap detected in fold {fold_index}!"

        val_df_raw = df[df['pid'].isin(val_pids)].copy()
        proc_path = ModelPaths.get_fold_preprocessor_path(fold_index)
        if os.path.exists(proc_path):
            fold_proc = FoldFeatureProcessor.load(proc_path)
            val_df = fold_proc.transform(val_df_raw, bert_embeddings=bert_embeddings)
        else:
            val_df = val_df_raw

        print(f"\n" + "=" * 50)
        print(f"[OOF] Fold {fold_index}/{k_splits} | Held-out patients: {len(val_pids)} | Checkpoint: {model_path}")
        print("=" * 50)

        fold_dir = os.path.join(eval_root, f"fold_{fold_index}")
        fold_evaluator = CKDDRLEvaluator(
            model_path=model_path,
            df=val_df,
            min_visits_for_concordance=1,
            results_dir=fold_dir if per_fold_eval else None,
        )
        df_fold_pol = fold_evaluator.collect_treatment_policies(num_episodes=len(val_pids))
        df_fold_pol['fold'] = fold_index
        oof_policy_dfs.append(df_fold_pol)

        env_val = CKDPatientEnv(val_df, features_list)
        reward_res = evaluate_agent(env_val, fold_evaluator.agent, normalize_by_steps=True, once_per_patient=True)
        fold_goal = fold_evaluator.calculate_egfr_goal_achieving(df_fold_pol)

        fg = fold_goal.copy()
        fg['_stage_ffill'] = fg['CKD stage'].replace('', np.nan).ffill()
        all_rows = fg[fg['_stage_ffill'] == 'All']

        def _extract_rate(grp_name: str):
            sub = all_rows[all_rows['Model concordance'] == grp_name]
            if len(sub) == 0:
                return None
            val = sub['Final visits - Rate (%)'].values[0]
            try:
                return float(val) if str(val).strip() != '' else None
            except Exception:
                return None

        fold_summary = {
            'fold': fold_index,
            'model_path': model_path,
            'val_patients': int(len(val_pids)),
            'val_transitions': int(len(df_fold_pol)),
            'val_mean_reward': float(reward_res['mean_reward']),
            'val_std_reward': float(reward_res['std_reward']),
            'val_mean_predicted_q': float(reward_res.get('mean_predicted_q', 0.0)),
            'val_mean_physician_q': float(reward_res.get('mean_physician_q', 0.0)),
            'val_q_advantage': float(reward_res.get('q_advantage', 0.0)),
            'val_policy_concordance_pct': float(reward_res.get('policy_concordance_pct', 0.0)),
            'overall_low_goal_rate': _extract_rate('Low'),
            'overall_med_goal_rate': _extract_rate('Medium'),
            'overall_high_goal_rate': _extract_rate('High'),
        }
        fold_summaries.append(fold_summary)
        if per_fold_eval:
            ensure_dir(os.path.join(fold_dir, 'dummy.txt'))
            fold_evaluator.run_full_evaluation_from_policies(df_fold_pol)

    df_policies_oof = pd.concat(oof_policy_dfs, ignore_index=True)
    assert df_policies_oof['patient_id'].nunique() == len(patient_ids), (
        f"Incomplete OOF patient coverage: {df_policies_oof['patient_id'].nunique()} vs {len(patient_ids)}"
    )
    dup_cnt = int(df_policies_oof.duplicated(subset=['patient_id', 'visit_idx']).sum())
    assert dup_cnt == 0, f"Detected {dup_cnt} duplicate (patient_id, visit_idx) rows in OOF policy table!"
    print(f"\n[OOF Verified] Pooled 5-fold OOF evaluation: {df_policies_oof['patient_id'].nunique()} unique patients, "
          f"{len(df_policies_oof)} unique transitions (0 duplicates, 0 training leakage).")

    oof_evaluator = CKDDRLEvaluator(
        df=df,
        min_visits_for_concordance=1,
        results_dir=eval_root,
        skip_model_load=True,
    )
    oof_evaluator.run_full_evaluation_from_policies(df_policies_oof)

    summary_out = {
        'evaluation_mode': '5-fold_out_of_fold_pooled',
        'k_splits': int(k_splits),
        'total_patients': int(df_policies_oof['patient_id'].nunique()),
        'total_unique_transitions': int(len(df_policies_oof)),
        'duplicate_transitions': dup_cnt,
        'mean_val_reward_across_folds': float(np.mean([f['val_mean_reward'] for f in fold_summaries])),
        'std_val_reward_across_folds': float(np.std([f['val_mean_reward'] for f in fold_summaries], ddof=1)) if len(fold_summaries) > 1 else 0.0,
        'mean_val_q_advantage_across_folds': float(np.mean([f['val_q_advantage'] for f in fold_summaries])),
        'mean_val_concordance_pct_across_folds': float(np.mean([f['val_policy_concordance_pct'] for f in fold_summaries])),
        'folds': fold_summaries,
    }
    summary_path = ensure_dir(os.path.join(eval_root, 'oof_kfold_summary.json'))
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary_out, f, indent=2, ensure_ascii=False)
    print(f"Saved 5-fold OOF summary to: {summary_path}")
    return df_policies_oof, summary_out


def run_kfold_evaluation(k_splits: int = 5, num_episodes: int = None, eval_episodes: int = 2000, full_eval: bool = False):
    """Execute run kfold evaluation."""
    if num_episodes is None:
        num_episodes = Config.NUM_EPISODES
    init_directories()
    preprocessor = CKDDataPreprocessor()
    processed_data_path = DataPaths.get_processed_data_path()
    features_file = DataPaths.get_features_list_path()
    
    if os.path.exists(processed_data_path) and os.path.exists(features_file):
        df = pd.read_csv(processed_data_path)
        with open(features_file, 'r', encoding='utf-8') as f:
            features_data = json.load(f)
            features_list = features_data.get('features', [])
    else:
        raw_data_path = DataPaths.get_raw_data_path()
        df = preprocessor.load_data(raw_data_path)
        df, features_list = preprocessor.process_pipeline_single(df)
        processed_data_path = ensure_dir(processed_data_path)
        df.to_csv(processed_data_path, index=False)
        features_file = ensure_dir(features_file)
        with open(features_file, 'w', encoding='utf-8') as f:
            json.dump({'features': features_list, 'feature_count': len(features_list)}, 
                     f, indent=2, ensure_ascii=False)
    
    patient_ids = df['pid'].unique()
    gkf = GroupKFold(n_splits=k_splits)
    X = np.zeros(len(patient_ids))
    
    results = []
    fold_index = 0
    
    eval_root = BasePaths.get_evaluation_dir()
    
    for train_idx, val_idx in gkf.split(X, groups=patient_ids):
        fold_index += 1
        print(f"\n" + "="*40)
        print(f"Starting fold {fold_index}/{k_splits}")
        print("="*40)
        
        train_pids = set(patient_ids[train_idx])
        val_pids = set(patient_ids[val_idx])
        
        train_df = df[df['pid'].isin(train_pids)].copy()
        val_df = df[df['pid'].isin(val_pids)].copy()
        
        env_train = CKDPatientEnv(train_df, features_list)
        agent = DQNAgent(env_train.state_dim, Config.NUM_ACTIONS)
        episode_rewards, episode_losses, episode_epsilons, episode_steps_list = train_dqn(env_train, agent, num_episodes)
        
        env_val = CKDPatientEnv(val_df, features_list)
        eval_res = evaluate_agent(env_val, agent, num_episodes=eval_episodes, normalize_by_steps=True)
        
        if full_eval:
            fold_results_dir = os.path.join(eval_root, f"fold_{fold_index}")
            ensure_dir(os.path.join(fold_results_dir, "dummy.txt"))
            
            fold_evaluator = CKDDRLEvaluator(
                agent=agent, 
                df=val_df, 
                results_dir=fold_results_dir
            )
            fold_evaluator.run_full_evaluation(num_episodes=eval_episodes)
        
        results.append({
            'fold': fold_index,
            'train_patients': int(len(train_pids)),
            'val_patients': int(len(val_pids)),
            'mean_reward': float(eval_res['mean_reward']),
            'std_reward': float(eval_res['std_reward']),
            'min_reward': float(eval_res['min_reward']),
            'max_reward': float(eval_res['max_reward']),
            'mean_episode_length': float(eval_res.get('mean_episode_length') or 0.0),
            'final_100_train_mean_reward': float(np.mean(episode_rewards[-100:])) if len(episode_rewards) >= 100 else float(np.mean(episode_rewards)),
        })
    
    summary = {
        'k_splits': k_splits,
        'fold_count': len(results),
        'mean_of_means': float(np.mean([r['mean_reward'] for r in results])),
        'mean_std': float(np.mean([r['std_reward'] for r in results])),
        'min_mean_reward': float(np.min([r['mean_reward'] for r in results])),
        'max_mean_reward': float(np.max([r['mean_reward'] for r in results])),
    }
    
    out_path = ensure_dir(os.path.join(eval_root, 'kfold_evaluation.json'))
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump({'summary': summary, 'folds': results}, f, indent=2, ensure_ascii=False)
    
    print(f"\nCross-validation evaluation completed! Saved summary to: {out_path}")

def eva(kfold: int = 5, episodes: int = None, eval_episodes: int = 10000, full_eval: bool = False,
        per_fold_eval: bool = False, results_dir: str = None):
    """Execute eva."""
    set_seed(Config.SEED)

    if kfold >= 2:
        fold_models_ready = all(
            os.path.exists(ModelPaths.get_fold_model_path(i)) for i in range(1, kfold + 1)
        )
        if fold_models_ready:
            run_kfold_oof_evaluation(
                k_splits=kfold,
                results_dir=results_dir,
                per_fold_eval=per_fold_eval,
            )
        else:
            run_kfold_evaluation(
                k_splits=kfold,
                num_episodes=episodes,
                eval_episodes=eval_episodes,
                full_eval=full_eval,
            )
    else:
        evaluator = CKDDRLEvaluator(min_visits_for_concordance=1, results_dir=results_dir)
        evaluator.run_full_evaluation(num_episodes=eval_episodes)

def main():
    """Execute main."""
    import argparse
    parser = argparse.ArgumentParser(description="CKD offline CQL-DDQN evaluation & visualization (5-fold OOF by default)")
    parser.add_argument('--kfold', type=int, default=5, help='Number of CV folds (>=2 enables 5-fold OOF; 0 evaluates single checkpoint)')
    parser.add_argument('--episodes', type=int, default=10000, help='Number of training gradient steps per fold')
    parser.add_argument('--eval_episodes', type=int, default=10000, help='Number of evaluation episodes')
    parser.add_argument('--full_eval', action='store_true', default=True, help='Generate full evaluation tables and figures')
    parser.add_argument('--per_fold_eval', action='store_true', default=False, help='Also export per-fold evaluation subdirectories')
    parser.add_argument('--project_root', type=str, default=None, help='Override BasePaths.PROJECT_ROOT')
    parser.add_argument('--results_dir', type=str, default=None, help='Override evaluation output directory')
    
    args = parser.parse_args()
    if args.project_root:
        BasePaths.PROJECT_ROOT = args.project_root
    
    eva(
        kfold=args.kfold, 
        episodes=args.episodes, 
        eval_episodes=args.eval_episodes,
        full_eval=args.full_eval,
        per_fold_eval=args.per_fold_eval,
        results_dir=args.results_dir,
    )


if __name__ == "__main__":
    main()
