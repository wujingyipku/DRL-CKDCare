"""
Five-fold out-of-fold KDIGO 2024 guideline-directed medical therapy (GDMT) concordance evaluator.
Evaluates model recommendations and observed physician prescriptions without circular reward shaping.
"""

import argparse
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
try:
    from sklearn.model_selection import GroupKFold
except Exception:
    class GroupKFold:
        def __init__(self, n_splits: int = 5):
            self.n_splits = int(n_splits)

        def split(self, X, y=None, groups=None):
            groups = np.asarray(groups)
            unique_groups = np.unique(groups)
            folds = [set() for _ in range(self.n_splits)]
            for i, g in enumerate(unique_groups):
                folds[i % self.n_splits].add(g)
            all_idx = np.arange(len(groups))
            for i in range(self.n_splits):
                test_mask = np.isin(groups, list(folds[i]))
                yield all_idx[~test_mask], all_idx[test_mask]

from CKD_DRL_Model import Config, CKDPatientEnv, DQNAgent, set_seed
from data_preprocessing import FoldFeatureProcessor
from config import (
    BasePaths, DataPaths, ModelPaths, EvaluationOutputPaths, TrainingOutputPaths,
    ensure_dir, init_directories,
)


class CDKGuidelineEvaluator:
    """KDIGO 2024 GDMT concordance evaluator."""

    def __init__(self, model_path: str = None, data_path: str = None, df: pd.DataFrame = None,
                 features_list: List[str] = None, skip_model_load: bool = False):
        init_directories()
        self.model_path = model_path or ModelPaths.get_trained_model_path()
        self.data_path = data_path or DataPaths.get_processed_data_path()

        if df is not None:
            self.df = df.copy()
        else:
            self.df = pd.read_csv(self.data_path)

        if features_list is not None:
            self.features_list = list(features_list)
        else:
            features_file = DataPaths.get_features_list_path()
            with open(features_file, 'r', encoding='utf-8') as f:
                self.features_list = json.load(f).get('features', [])

        if skip_model_load:
            self.env = None
            self.agent = None
        else:
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")
            self.env = CKDPatientEnv(self.df, self.features_list)
            Config.STATE_DIM = self.env.state_dim
            self.agent = DQNAgent(Config.STATE_DIM, Config.NUM_ACTIONS)
            self.agent.load(self.model_path)
            print(f"Loaded checkpoint: {self.model_path}")

    @staticmethod
    def decode_action(action: int) -> Dict[str, int]:
        """Decode discrete action index (0..7): MRA(bit0), SGLT2i(bit1), RASi(bit2)."""
        mra = int((action & 1) > 0)
        sglt2i = int((action & 2) > 0)
        rasi = int((action & 4) > 0)
        return {
            'mra': mra,
            'sglt2i': sglt2i,
            'rasi': rasi,
            'drug_count': mra + sglt2i + rasi,
        }

    @staticmethod
    def get_ckd_stage(egfr: float) -> str:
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
        return 'Stage 5'

    @staticmethod
    def get_albuminuria_level(dipstick_grade: float) -> str:
        """Map semi-quantitative reagent-strip proteinuria grade to KDIGO A1/A2/A3 categories."""
        if pd.isna(dipstick_grade):
            return 'Unknown'
        g = float(dipstick_grade)
        if g < 1.0:
            return 'A1'
        elif g < 2.0:
            return 'A2'
        return 'A3'

    def collect_treatment_policies_once_per_patient(self) -> pd.DataFrame:
        """Evaluate each patient trajectory once without resampling."""
        self.agent.q_network.eval()
        records = []

        for pid in self.env.patient_ids:
            states = self.env.patient_states[pid]
            rows = self.env.patient_rows[pid]
            T = len(rows)
            if T < 2:
                continue

            with torch.no_grad():
                s_tensor = torch.from_numpy(states[:-1]).to(self.agent.device)
                q_mat = self.agent.q_network(s_tensor).cpu().numpy()
                dqn_actions = np.argmax(q_mat, axis=1)

            rasi_seen = 0
            for visit_idx in range(T - 1):
                cur = rows[visit_idx]
                nxt = rows[visit_idx + 1]

                egfr = cur.get('egfr', np.nan)
                next_egfr = nxt.get('egfr', np.nan)
                egfr_delta = (next_egfr - egfr) / egfr if (not pd.isna(egfr) and not pd.isna(next_egfr) and egfr > 0) else np.nan

                # Prefer pre-imputation observed dipstick proteinuria and serum potassium
                dip_raw = cur.get('proteinuria_dipstick_grade_raw', np.nan)
                dip_val = dip_raw if not pd.isna(dip_raw) else cur.get('proteinuria_dipstick_grade', np.nan)
                k_val = cur.get('k_raw', np.nan)
                if pd.isna(k_val):
                    k_val = cur.get('k', np.nan)

                dm = int(cur.get('dm', 0) or 0)
                # Use strictly pre-visit causal heart failure indicator
                hf_val = int(cur.get('prior_hf', cur.get('hf', 0)) or 0)

                phys_mra = int(cur.get('drug_mra', 0) or 0)
                phys_sglt2i = int(cur.get('drug_sglt2i', 0) or 0)
                phys_rasi = int(cur.get('drug_rasi', 0) or 0)
                phys_rasi_hist = int(cur.get('history_rasi', rasi_seen) or 0)

                dqn_a = int(dqn_actions[visit_idx])
                dec = self.decode_action(dqn_a)

                records.append({
                    'patient_id': pid,
                    'visit_idx': visit_idx,
                    'egfr': float(egfr) if not pd.isna(egfr) else np.nan,
                    'next_egfr': float(next_egfr) if not pd.isna(next_egfr) else np.nan,
                    'egfr_delta': float(egfr_delta) if not pd.isna(egfr_delta) else np.nan,
                    'ckd_stage': self.get_ckd_stage(egfr),
                    'albuminuria_level': self.get_albuminuria_level(dip_val),
                    'diabetes': dm,
                    'ualb': int(cur.get('ualb', 0) or 0),
                    'proteinuria_dipstick_grade': float(dip_val) if not pd.isna(dip_val) else np.nan,
                    'hf': hf_val,
                    'k': float(k_val) if not pd.isna(k_val) else np.nan,
                    'physician_mra': phys_mra,
                    'physician_sglt2i': phys_sglt2i,
                    'physician_rasi': phys_rasi,
                    'physician_rasi_history': phys_rasi_hist,
                    'physician_drug_count': phys_mra + phys_sglt2i + phys_rasi,
                    'dqn_action': dqn_a,
                    'dqn_mra': dec['mra'],
                    'dqn_sglt2i': dec['sglt2i'],
                    'dqn_rasi': dec['rasi'],
                    'dqn_drug_count': dec['drug_count'],
                    'death': int(cur.get('death', 0) or 0),
                    'next_death': int(nxt.get('death', 0) or 0),
                })

                rasi_seen = max(rasi_seen, phys_rasi)

        self.agent.q_network.train()
        return pd.DataFrame(records)

    def evaluate_ras_guideline(self, df_policies: pd.DataFrame) -> Dict:
        results = {
            'recommendations': {
                '3.6.1': 'eGFR ≥15 ml/min/1.73m²; proteinuria ≥1+ on dipstick testing.',
                '3.6.2': 'without T2D; eGFR ≥15 ml/min/1.73m²; proteinuria ≥1+ on dipstick testing.',
                '3.6.3': 'with T2D; eGFR ≥15 ml/min/1.73m²; proteinuria ≥1+ on dipstick testing.',
            },
            'evaluation': {},
        }

        subsets = {
            '3.6.1': (
                df_policies[(df_policies['egfr'] >= 15) & (df_policies['proteinuria_dipstick_grade'] >= 1)],
                "egfr>=15 & dipstick>=1+",
            ),
            '3.6.2': (
                df_policies[(df_policies['diabetes'] == 0) & (df_policies['egfr'] >= 15) & (df_policies['proteinuria_dipstick_grade'] >= 1)],
                "dm==0 & egfr>=15 & dipstick>=1+",
            ),
            '3.6.3': (
                df_policies[(df_policies['diabetes'] == 1) & (df_policies['egfr'] >= 15) & (df_policies['proteinuria_dipstick_grade'] >= 1)],
                "dm==1 & egfr>=15 & dipstick>=1+",
            ),
        }
        for rec_id, (sub, cond) in subsets.items():
            if len(sub) > 0:
                results['evaluation'][rec_id] = {
                    'n': int(len(sub)),
                    'dqn_ras_usage': float(sub['dqn_rasi'].mean() * 100.0),
                    'physician_ras_usage': float(sub['physician_rasi'].mean() * 100.0),
                    'guideline_compliance': float(sub['dqn_rasi'].mean() * 100.0),
                    'condition': cond,
                }
        return results

    def evaluate_sglt2i_guideline(self, df_policies: pd.DataFrame) -> Dict:
        results = {
            'recommendations': {
                '3.7.1': 'with T2D; eGFR ≥20 ml/min/1.73m².',
                '3.7.2': 'eGFR ≥20 ml/min/1.73m²; proteinuria ≥2+ on dipstick testing or prior heart failure.',
                '3.7.3': 'eGFR 20–45 ml/min/1.73m²; proteinuria ≤1+ on dipstick testing.',
                '3.7.ALL': 'Union of indications 3.7.1–3.7.3.',
            },
            'evaluation': {},
        }

        m371 = (df_policies['diabetes'] == 1) & (df_policies['egfr'] >= 20)
        m372 = (df_policies['egfr'] >= 20) & ((df_policies['proteinuria_dipstick_grade'] >= 2) | (df_policies['hf'] == 1))
        m373 = (df_policies['egfr'] >= 20) & (df_policies['egfr'] <= 45) & (df_policies['proteinuria_dipstick_grade'] <= 1)
        m_all = m371 | m372 | m373

        for rec_id, (mask, cond) in [
            ('3.7.1', (m371, "dm==1 & egfr>=20")),
            ('3.7.2', (m372, "egfr>=20 & (dipstick>=2+ | prior_hf==1)")),
            ('3.7.3', (m373, "20<=egfr<=45 & dipstick<=1+")),
            ('3.7.ALL', (m_all, "3.7.1 | 3.7.2 | 3.7.3")),
        ]:
            sub = df_policies[mask]
            if len(sub) > 0:
                results['evaluation'][rec_id] = {
                    'n': int(len(sub)),
                    'dqn_sglt2i_usage': float(sub['dqn_sglt2i'].mean() * 100.0),
                    'physician_sglt2i_usage': float(sub['physician_sglt2i'].mean() * 100.0),
                    'guideline_compliance': float(sub['dqn_sglt2i'].mean() * 100.0),
                    'condition': cond,
                }
        return results

    def evaluate_mra_guideline(self, df_policies: pd.DataFrame) -> Dict:
        results = {
            'recommendations': {
                'MRA': 'with T2D; eGFR >25 ml/min/1.73m²; measured serum K 3.5–5.0 mmol/L; proteinuria ≥1+ after prior RASi.',
            },
            'evaluation': {},
        }
        # Require measured serum potassium in [3.5, 5.0] mmol/L and prior RASi history
        mask_mra = (
            (df_policies['diabetes'] == 1) &
            (df_policies['egfr'] > 25) &
            (df_policies['k'].notna()) &
            (df_policies['k'] >= 3.5) & (df_policies['k'] <= 5.0) &
            (df_policies['proteinuria_dipstick_grade'] >= 1) &
            (df_policies['physician_rasi_history'] == 1)
        )
        sub = df_policies[mask_mra]
        if len(sub) > 0:
            results['evaluation']['MRA'] = {
                'n': int(len(sub)),
                'dqn_mra_usage': float(sub['dqn_mra'].mean() * 100.0),
                'physician_mra_usage': float(sub['physician_mra'].mean() * 100.0),
                'guideline_compliance': float(sub['dqn_mra'].mean() * 100.0),
                'condition': "dm==1 & egfr>25 & 3.5<=k<=5.0 & dipstick>=1+ & history_rasi==1",
            }
        return results

    def evaluate_any_population_summary(self, df_policies: pd.DataFrame) -> Dict:
        ras_mask = (df_policies['egfr'] >= 15) & (df_policies['proteinuria_dipstick_grade'] >= 1)
        sglt2_mask = (
            ((df_policies['diabetes'] == 1) & (df_policies['egfr'] >= 20)) |
            ((df_policies['egfr'] >= 20) & ((df_policies['proteinuria_dipstick_grade'] >= 2) | (df_policies['hf'] == 1))) |
            ((df_policies['egfr'] >= 20) & (df_policies['egfr'] <= 45) & (df_policies['proteinuria_dipstick_grade'] <= 1))
        )
        mra_mask = (
            (df_policies['diabetes'] == 1) &
            (df_policies['egfr'] > 25) &
            (df_policies['k'].notna()) &
            (df_policies['k'] >= 3.5) & (df_policies['k'] <= 5.0) &
            (df_policies['proteinuria_dipstick_grade'] >= 1) &
            (df_policies['physician_rasi_history'] == 1)
        )

        any_mask = ras_mask | sglt2_mask | mra_mask
        sub = df_policies[any_mask]
        results = {
            'recommendations': {
                'ANY': 'Union of any KDIGO 2024 RASi / SGLT2i / MRA indication (reports any-indicated and full adherence).',
            },
            'evaluation': {},
        }
        if len(sub) > 0:
            r_m = ras_mask.loc[sub.index]
            s_m = sglt2_mask.loc[sub.index]
            m_m = mra_mask.loc[sub.index]

            dqn_any = (r_m & (sub['dqn_rasi'] == 1)) | (s_m & (sub['dqn_sglt2i'] == 1)) | (m_m & (sub['dqn_mra'] == 1))
            phys_any = (r_m & (sub['physician_rasi'] == 1)) | (s_m & (sub['physician_sglt2i'] == 1)) | (m_m & (sub['physician_mra'] == 1))

            dqn_full = ((~r_m) | (sub['dqn_rasi'] == 1)) & ((~s_m) | (sub['dqn_sglt2i'] == 1)) & ((~m_m) | (sub['dqn_mra'] == 1))
            phys_full = ((~r_m) | (sub['physician_rasi'] == 1)) & ((~s_m) | (sub['physician_sglt2i'] == 1)) & ((~m_m) | (sub['physician_mra'] == 1))

            results['evaluation']['ANY'] = {
                'n': int(len(sub)),
                'dqn_total_usage': float(dqn_any.mean() * 100.0),
                'physician_total_usage': float(phys_any.mean() * 100.0),
                'dqn_total_usage_times_n': int(dqn_any.sum()),
                'physician_total_usage_times_n': int(phys_any.sum()),
                'dqn_full_adherence': float(dqn_full.mean() * 100.0),
                'physician_full_adherence': float(phys_full.mean() * 100.0),
                'dqn_full_adherence_n': int(dqn_full.sum()),
                'physician_full_adherence_n': int(phys_full.sum()),
                'condition': "(RASi | SGLT2i | MRA)",
            }
        return results

    def generate_cdk_guideline_report(self, evaluation_results: Dict, df_policies: pd.DataFrame, save_dir: str = None) -> Dict:
        if save_dir is None:
            save_dir = EvaluationOutputPaths.get_cdk_guideline_path()
        report_path = os.path.join(save_dir, 'cdk_guideline_evaluation_report.md')
        ensure_dir(report_path)

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# KDIGO 2024 GDMT Concordance Evaluation Report (5-Fold Out-of-Fold)\n\n")
            f.write(f"## Generated\n{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("## Cohort Summary\n\n")
            f.write(f"- Unique patients: {df_policies['patient_id'].nunique()}\n")
            f.write(f"- Unique decision transitions: {len(df_policies)}\n")
            f.write(f"- Patients with terminal death: {df_policies[df_policies['next_death'] == 1]['patient_id'].nunique()}\n\n")

            sections = [
                ("## 1. RASi Concordance (KDIGO 3.6)", 'ras', 'dqn_ras_usage', 'physician_ras_usage', 'RASi concordance'),
                ("## 2. SGLT2i Concordance (KDIGO 3.7)", 'sglt2i', 'dqn_sglt2i_usage', 'physician_sglt2i_usage', 'SGLT2i concordance'),
                ("## 3. MRA Concordance", 'mra', 'dqn_mra_usage', 'physician_mra_usage', 'MRA concordance'),
            ]
            for title, key, dk, pk, label in sections:
                f.write(f"{title}\n\n")
                sec = evaluation_results.get(key, {})
                for rec_id, rec_text in sec.get('recommendations', {}).items():
                    f.write(f"### {rec_id}: {rec_text}\n\n")
                    ev = sec.get('evaluation', {}).get(rec_id, {})
                    if ev:
                        f.write(f"condition: `{ev['condition']}`\n\n")
                        f.write("| Metric | CQL-DDQN | Physician |\n|------|-----|------|\n")
                        f.write(f"| {label} | {ev[dk]:.2f}% | {ev[pk]:.2f}% |\n")
                        f.write(f"| Eligible visits | {ev['n']} | {ev['n']} |\n")
                        f.write(f"| Concordant visits | {round(ev[dk] / 100.0 * ev['n'])} | {round(ev[pk] / 100.0 * ev['n'])} |\n\n")

            f.write("## 4. Any-Indicated Population Summary\n\n")
            ev_any = evaluation_results.get('any_population', {}).get('evaluation', {}).get('ANY', {})
            if ev_any:
                f.write(f"condition: `{ev_any['condition']}`\n\n")
                f.write("| Metric | CQL-DDQN | Physician |\n|------|-----|------|\n")
                f.write(f"| Eligible visits | {ev_any['n']} | {ev_any['n']} |\n")
                f.write(f"| Any-indicated concordance | {ev_any['dqn_total_usage']:.2f}% ({ev_any['dqn_total_usage_times_n']}) | {ev_any['physician_total_usage']:.2f}% ({ev_any['physician_total_usage_times_n']}) |\n")
                f.write(f"| Full multi-class concordance | {ev_any['dqn_full_adherence']:.2f}% ({ev_any['dqn_full_adherence_n']}) | {ev_any['physician_full_adherence']:.2f}% ({ev_any['physician_full_adherence_n']}) |\n\n")

        json_path = os.path.join(save_dir, 'cdk_guideline_evaluation_summary.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(evaluation_results, f, indent=2, ensure_ascii=False)
        print(f"Saved KDIGO 2024 GDMT evaluation report to: {report_path}")
        return {'report_path': report_path, 'json_path': json_path}

    def evaluate_from_policies(self, df_policies: pd.DataFrame, save_dir: str = None) -> Dict:
        evaluation_results = {
            'ras': self.evaluate_ras_guideline(df_policies),
            'sglt2i': self.evaluate_sglt2i_guideline(df_policies),
            'mra': self.evaluate_mra_guideline(df_policies),
            'any_population': self.evaluate_any_population_summary(df_policies),
        }
        self.generate_cdk_guideline_report(evaluation_results, df_policies, save_dir=save_dir)
        return evaluation_results


def run_oof_guideline_evaluation(k_splits: int = 5, save_dir: str = None) -> Dict:
    """Run strict five-fold out-of-fold KDIGO 2024 GDMT evaluation."""
    init_directories()
    set_seed(Config.SEED)

    df = pd.read_csv(DataPaths.get_processed_data_path())
    with open(DataPaths.get_features_list_path(), 'r', encoding='utf-8') as f:
        features_list = json.load(f).get('features', [])
    bert_path = DataPaths.get_bert_embeddings_path()
    bert_embeddings = np.load(bert_path) if os.path.exists(bert_path) else None

    patient_ids = df['pid'].unique()
    gkf = GroupKFold(n_splits=k_splits)
    splits = list(gkf.split(np.zeros(len(patient_ids)), groups=patient_ids))

    assign_path = TrainingOutputPaths.get_fold_assignments_path()
    if os.path.exists(assign_path):
        df_assign = pd.read_csv(assign_path)
        assign_map = dict(zip(df_assign['pid'], df_assign['fold']))
        for f_idx, (_, va_idx) in enumerate(splits, start=1):
            for pid in patient_ids[va_idx]:
                assert assign_map.get(pid) == f_idx, f"Fold assignment mismatch: pid={pid}"

    oof_dfs = []
    for fold_index, (_, val_idx) in enumerate(splits, start=1):
        model_path = ModelPaths.get_fold_model_path(fold_index)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Missing fold {fold_index} checkpoint: {model_path}")

        val_pids = set(patient_ids[val_idx])
        val_df_raw = df[df['pid'].isin(val_pids)].copy()
        proc_path = ModelPaths.get_fold_preprocessor_path(fold_index)
        if os.path.exists(proc_path):
            fold_proc = FoldFeatureProcessor.load(proc_path)
            val_df = fold_proc.transform(val_df_raw, bert_embeddings=bert_embeddings)
        else:
            val_df = val_df_raw

        ev = CDKGuidelineEvaluator(model_path=model_path, df=val_df, features_list=features_list)
        df_fold = ev.collect_treatment_policies_once_per_patient()
        df_fold['fold'] = fold_index
        oof_dfs.append(df_fold)

    df_oof = pd.concat(oof_dfs, ignore_index=True)
    assert df_oof['patient_id'].nunique() == len(patient_ids), "Incomplete OOF patient coverage"
    assert int(df_oof.duplicated(subset=['patient_id', 'visit_idx']).sum()) == 0, "Duplicate OOF transitions detected"

    summary_ev = CDKGuidelineEvaluator(df=df, features_list=features_list, skip_model_load=True)
    return summary_ev.evaluate_from_policies(df_oof, save_dir=save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="KDIGO 2024 GDMT concordance evaluation (5-fold OOF by default)")
    parser.add_argument('--kfold', type=int, default=5, help='Number of CV folds (>=2 for OOF; 0 for single checkpoint)')
    parser.add_argument('--project_root', type=str, default=None, help='Override BasePaths.PROJECT_ROOT')
    args = parser.parse_args()
    if args.project_root:
        BasePaths.PROJECT_ROOT = args.project_root

    if args.kfold and args.kfold >= 2:
        run_oof_guideline_evaluation(k_splits=args.kfold)
    else:
        ev = CDKGuidelineEvaluator()
        df_pol = ev.collect_treatment_policies_once_per_patient()
        ev.evaluate_from_policies(df_pol)
