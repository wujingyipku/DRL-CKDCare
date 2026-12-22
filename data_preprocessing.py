"""
Causal longitudinal EHR preprocessing and fold-isolated feature standardization module.
Constructs leak-free pre-decision states using physiological plausibility bounds,
within-patient last-observation-carried-forward (LOCF), frozen Chinese BERT embeddings,
and training-fold-isolated median imputation, Z-score scaling, and 64-component PCA.
"""

import os
import pickle
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

BERT_AVAILABLE = True
try:
    from transformers import BertTokenizer, BertModel
    import torch
    BERT_AVAILABLE = True
except (ImportError, Exception):
    BERT_AVAILABLE = False


class ClinicalRanges:
    """Physiological plausibility bounds and continuous feature definitions."""

    KEY_INDICATORS = {
        'sbp': (90, 140),
        'dbp': (60, 90),
        'k': (3.5, 5.5),
    }

    # Reference intervals (retained for descriptive reference only; not used for clipping)
    NORMAL_RANGES = {
        'alb': (35, 55),
        'k': (3.5, 5.5),
        'na': (135, 145),
        'ca': (2.1, 2.6),
        'p': (0.8, 1.5),
        'glu': (3.9, 6.1),
        'hba1c': (4.0, 6.0),
        'sbp': (90, 140),
        'dbp': (60, 90),
        'tg': (0.45, 1.7),
        'tc': (3.1, 5.7),
        'LDL.C': (0, 3.4),
        'HDL.C': (1.0, 2.0),
        'hb': (120, 160),
        'alt': (0, 40),
        'ast': (0, 40),
        'alp': (40, 150),
        'tbil': (3.4, 20.5),
        'pth': (15, 65),
    }

    # Physiological plausibility bounds preserving clinically meaningful abnormalities
    PHYSIOLOGICAL_RANGES = {
        'egfr': (1.0, 200.0),
        'alb': (10.0, 65.0),
        'k': (1.5, 8.5),
        'na': (110.0, 175.0),
        'ca': (1.0, 4.0),
        'p': (0.3, 4.0),
        'glu': (1.5, 35.0),
        'hba1c': (3.5, 20.0),
        'sbp': (60.0, 240.0),
        'dbp': (30.0, 140.0),
        'tg': (0.1, 30.0),
        'tc': (0.5, 20.0),
        'LDL.C': (0.1, 15.0),
        'HDL.C': (0.1, 5.0),
        'hb': (30.0, 220.0),
        'alt': (0.0, 1000.0),
        'ast': (0.0, 1000.0),
        'alp': (10.0, 1500.0),
        'tbil': (0.5, 400.0),
        'pth': (1.0, 2500.0),
        'bmi': (12.0, 60.0),
        'age': (18.0, 100.0),
    }

    # Continuous features standardized within each training fold (*_z)
    CONTINUOUS_SCALE_COLS = [
        'egfr', 'alb',
        'k', 'na', 'ca', 'p',
        'glu', 'hba1c',
        'sbp', 'dbp',
        'hb', 'tg', 'tc', 'LDL.C', 'HDL.C',
        'alt', 'ast', 'alp', 'tbil', 'pth',
        'age', 'bmi', 'ckd_duration',
        'number', 'days_since_last', 'days_since_first',
        'claim_length',
    ]

    CLINICAL_FILL_VALUES = {
        'sbp': 120.0,
        'dbp': 75.0,
        'k': 4.2,
    }


class FoldFeatureProcessor:
    """
    Fold-isolated feature transformer preventing cross-fold data leakage:
    fits training-fold medians, Z-score parameters, and 64-component BERT PCA.
    """

    def __init__(self, continuous_cols: List[str] = None, bert_pca_dim: int = 64, random_state: int = 42):
        self.continuous_cols = list(continuous_cols) if continuous_cols is not None else list(ClinicalRanges.CONTINUOUS_SCALE_COLS)
        self.bert_pca_dim = int(bert_pca_dim)
        self.random_state = int(random_state)
        self.medians_: Dict[str, float] = {}
        self.means_: Dict[str, float] = {}
        self.stds_: Dict[str, float] = {}
        self.pca_: Optional[PCA] = None
        self.bert_out_dim_: int = 0
        self.fitted_ = False

    def fit(self, train_df: pd.DataFrame, bert_embeddings: Optional[np.ndarray] = None) -> 'FoldFeatureProcessor':
        self.medians_ = {}
        self.means_ = {}
        self.stds_ = {}

        for col in self.continuous_cols:
            if col not in train_df.columns:
                continue
            s = pd.to_numeric(train_df[col], errors='coerce')
            med = float(s.median()) if s.notna().any() else float(ClinicalRanges.CLINICAL_FILL_VALUES.get(col, 0.0))
            if np.isnan(med):
                med = 0.0
            s_filled = s.fillna(med)
            mean_val = float(s_filled.mean())
            std_val = float(s_filled.std(ddof=0))
            if np.isnan(std_val) or std_val < 1e-8:
                std_val = 1.0
            self.medians_[col] = med
            self.means_[col] = mean_val
            self.stds_[col] = std_val

        self.pca_ = None
        self.bert_out_dim_ = 0
        if bert_embeddings is not None and '_row_id' in train_df.columns:
            row_ids = train_df['_row_id'].astype(int).to_numpy()
            train_emb = bert_embeddings[row_ids]
            n_samples, raw_dim = train_emb.shape
            n_comp = min(self.bert_pca_dim, raw_dim, max(1, n_samples - 1))
            if n_comp < raw_dim:
                self.pca_ = PCA(n_components=n_comp, random_state=self.random_state)
                self.pca_.fit(train_emb)
                self.bert_out_dim_ = n_comp
            else:
                self.bert_out_dim_ = raw_dim

        self.fitted_ = True
        return self

    def transform(self, df: pd.DataFrame, bert_embeddings: Optional[np.ndarray] = None) -> pd.DataFrame:
        if not self.fitted_:
            raise RuntimeError("FoldFeatureProcessor has not been fitted.")

        out = df.copy()
        for col, med in self.medians_.items():
            if col not in out.columns:
                out[f'{col}_z'] = 0.0
                continue
            s = pd.to_numeric(out[col], errors='coerce').fillna(med)
            z = (s - self.means_[col]) / self.stds_[col]
            out[f'{col}_z'] = z.clip(-8.0, 8.0)

        if bert_embeddings is not None and '_row_id' in out.columns and self.bert_out_dim_ > 0:
            row_ids = out['_row_id'].astype(int).to_numpy()
            emb = bert_embeddings[row_ids]
            reduced = self.pca_.transform(emb) if self.pca_ is not None else emb
            bert_cols = {f'claim_bert_{i}': reduced[:, i] for i in range(reduced.shape[1])}
            out = pd.concat([out.reset_index(drop=True), pd.DataFrame(bert_cols)], axis=1)

        return out

    def fit_transform(self, train_df: pd.DataFrame, bert_embeddings: Optional[np.ndarray] = None) -> pd.DataFrame:
        self.fit(train_df, bert_embeddings=bert_embeddings)
        return self.transform(train_df, bert_embeddings=bert_embeddings)

    def save(self, filepath: str):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, filepath: str) -> 'FoldFeatureProcessor':
        with open(filepath, 'rb') as f:
            return pickle.load(f)


class CKDDataPreprocessor:
    """Causal longitudinal CKD EHR preprocessor."""

    def __init__(self, filter_post_ckd_date: bool = False):
        self.clinical_ranges = ClinicalRanges()
        self.filter_post_ckd_date = bool(filter_post_ckd_date)
        self.feature_stats = {}
        self.missing_flags = {}
        self.bert_embeddings_: Optional[np.ndarray] = None

    def load_data(self, filepath: str) -> pd.DataFrame:
        print(f"Loading data: {filepath}")
        df = pd.read_csv(filepath)
        print(f"Input shape: {df.shape}")
        return df

    def ensure_datetime(self, df: pd.DataFrame, date_col: str = 'cre_date') -> pd.DataFrame:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        return df

    def process_basic_info(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n[Step 0] Processing demographic and lifestyle variables...")
        df = df.copy()

        if 'sex' in df.columns:
            if df['sex'].dtype == 'object':
                # Standard sex label mapping including Chinese EHR strings ('\u7537\u6027'/'\u5973\u6027')
                sex_mapping = {
                    '\u7537\u6027': 0, '\u5973\u6027': 1, '\u7537': 0, '\u5973': 1,
                    'male': 0, 'female': 1, 'm': 0, 'f': 1,
                    '0': 0, '1': 1, '2': 1,
                }
                df['sex'] = df['sex'].astype(str).str.strip().str.lower().map(sex_mapping)
            df['sex'] = pd.to_numeric(df['sex'], errors='coerce')
            if df['sex'].notna().any() and set(df['sex'].dropna().unique()).issubset({1.0, 2.0}):
                df['sex'] = (df['sex'] == 2.0).astype(float)
            df['sex_missing'] = df['sex'].isna().astype(int)
            df['sex'] = df['sex'].fillna(0).astype(int).clip(0, 1)
            print(f"  sex encoded as 0=male, 1=female (female={df['sex'].mean()*100:.1f}%)")

        if 'age' in df.columns:
            df['age'] = pd.to_numeric(df['age'], errors='coerce').clip(lower=18.0, upper=100.0)

        for bin_col in ['smoking', 'alcohol']:
            if bin_col in df.columns:
                df[bin_col] = pd.to_numeric(df[bin_col], errors='coerce').fillna(0).astype(int).clip(0, 1)

        return df

    def process_diagnosis_vars(self, df: pd.DataFrame) -> pd.DataFrame:
        """Construct strictly causal pre-visit comorbidity indicators (event_date <= cre_date)."""
        print("\n[Step 0.5] Constructing causal pre-visit comorbidity indicators...")
        df = df.copy()
        df = self.ensure_datetime(df, 'cre_date')

        if 'ckd' in df.columns:
            df['ckd'] = pd.to_numeric(df['ckd'], errors='coerce').fillna(1).astype(int).clip(0, 1)

        if 'ckd_date' in df.columns:
            df['ckd_date'] = pd.to_datetime(df['ckd_date'], errors='coerce')
            df['ckd_duration'] = ((df['cre_date'] - df['ckd_date']).dt.days / 365.25).fillna(0.0).clip(0.0, 30.0)

        for var in ['ht', 'dm', 'cvd', 'kf', 'hf', 'stroke', 'death']:
            if var in df.columns:
                df[var] = pd.to_numeric(df[var], errors='coerce').fillna(0).astype(int).clip(0, 1)

        # Construct pre-visit comorbidity flags without future event leakage
        for ev, dcol in [('cvd', 'cvd_date'), ('hf', 'hf_date'), ('stroke', 'stroke_date'), ('kf', 'kf_date')]:
            if ev in df.columns and dcol in df.columns:
                df[dcol] = pd.to_datetime(df[dcol], errors='coerce')
                df[f'prior_{ev}'] = ((df[ev] == 1) & df[dcol].notna() & df['cre_date'].notna() & (df[dcol] <= df['cre_date'])).astype(int)
                print(f"  prior_{ev}: pre-visit positive visits={int(df[f'prior_{ev}'].sum())} (ever positive={int(df[ev].sum())})")
            else:
                df[f'prior_{ev}'] = 0

        if 'death_date' in df.columns:
            df['death_date'] = pd.to_datetime(df['death_date'], errors='coerce')
            df['after_death'] = (df['death_date'].notna() & df['cre_date'].notna() & (df['cre_date'] > df['death_date'])).astype(int)
            n_after = int(df['after_death'].sum())
            if n_after > 0:
                print(f"  Removed records dated after death_date: {n_after}")
                df = df[df['after_death'] == 0].copy()
        else:
            df['after_death'] = 0

        return df

    def align_to_cre_date(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n[Step 1] Sorting longitudinal visits by (pid, cre_date)...")
        df = self.ensure_datetime(df, 'cre_date')
        df = df.sort_values(['pid', 'cre_date']).reset_index(drop=True)
        df['number'] = df.groupby('pid').cumcount() + 1
        print(f"  Patients: {df['pid'].nunique()} | Visits: {len(df)}")
        return df

    def create_ckd_stage(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n[Step 1.5] Assigning KDIGO eGFR stages...")
        df = df.copy()
        df['egfr'] = pd.to_numeric(df['egfr'], errors='coerce')

        def get_ckd_stage(egfr):
            if pd.isna(egfr):
                return np.nan
            if egfr >= 90:
                return 1
            elif egfr >= 60:
                return 2
            elif egfr >= 30:
                return 3
            elif egfr >= 15:
                return 4
            else:
                return 5

        df['ckd_stage'] = df['egfr'].apply(get_ckd_stage)
        return df

    def filter_data_by_date_and_count(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n[Step 2] Applying longitudinal visit-count eligibility filter...")
        df = df.copy()
        orig_rows, orig_pids = len(df), df['pid'].nunique()

        if self.filter_post_ckd_date and 'ckd_date' in df.columns:
            valid_mask = df['cre_date'].notna() & df['ckd_date'].notna()
            df = df[(~valid_mask) | (df['cre_date'] >= df['ckd_date'])].copy()
            print(f"  Applied cre_date >= ckd_date: {orig_rows} -> {len(df)} rows, {orig_pids} -> {df['pid'].nunique()} patients")

        cre_count = df.groupby('pid').size()
        valid_pids = cre_count[cre_count >= 2].index
        df = df[df['pid'].isin(valid_pids)].copy()
        print(f"  Retained >=2 visits: {len(df)} rows, {df['pid'].nunique()} patients")
        return df

    def filter_patients_first_visit_stage5(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n[Step 2.5] Excluding patients presenting at CKD Stage 5 at index visit...")
        df = df.copy()
        df = self.ensure_datetime(df, 'cre_date')
        df = df.sort_values(['pid', 'cre_date']).reset_index(drop=True)
        df['ckd_stage'] = pd.to_numeric(df['ckd_stage'], errors='coerce')

        orig_pids = int(df['pid'].nunique())
        first_visits = df.groupby('pid', as_index=False).head(1)
        stage5_pids = first_visits.loc[first_visits['ckd_stage'] == 5, 'pid'].unique()
        df = df[~df['pid'].isin(stage5_pids)].copy()
        df = df.sort_values(['pid', 'cre_date']).reset_index(drop=True)
        df['number'] = df.groupby('pid').cumcount() + 1
        print(f"  Excluded index Stage 5: {len(stage5_pids)} patients | Remaining: {df['pid'].nunique()} patients, {len(df)} visits")
        return df

    def extract_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n[Step 3] Extracting inter-visit temporal features...")
        df = df.copy()
        df = self.ensure_datetime(df, 'cre_date')
        df = df.sort_values(['pid', 'cre_date']).reset_index(drop=True)

        df['days_since_last'] = df.groupby('pid')['cre_date'].diff().dt.days.fillna(0).clip(lower=0)
        first_dates = df.groupby('pid')['cre_date'].transform('min')
        df['days_since_first'] = (df['cre_date'] - first_dates).dt.days.fillna(0).clip(lower=0)
        df['within_6months'] = (df['days_since_last'] <= 180).astype(int)

        print(f"  Mean inter-visit interval: {df['days_since_last'].mean():.2f} days")
        return df

    def add_medication_history_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute strictly within-patient lagged cumulative medication history prior to visit t."""
        print("\n[Step 3.5] Computing lagged within-patient medication history...")
        df = df.copy()
        df = self.ensure_datetime(df, 'cre_date')
        df = df.sort_values(['pid', 'cre_date']).reset_index(drop=True)

        for col in ['drug_rasi', 'drug_sglt2i', 'drug_mra']:
            if col not in df.columns:
                continue
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).clip(lower=0, upper=1).astype(int)
            hist = df.groupby('pid')[col].transform(lambda x: x.cummax().shift(1).fillna(0)).astype(int)
            df[f'history_{col.replace("drug_", "")}'] = hist

        first_rows = df.groupby('pid', as_index=False).head(1)
        for hcol in ['history_rasi', 'history_sglt2i', 'history_mra']:
            if hcol in first_rows.columns:
                assert int(first_rows[hcol].sum()) == 0, f"Non-zero index-visit {hcol} leakage detected!"
        print("  Verified zero index-visit medication history across all patients.")
        return df

    def clean_mismatched_units(self, df: pd.DataFrame) -> pd.DataFrame:
        """Set laboratory values with mismatched measurement units to NaN."""
        print("\n[Step 4] Harmonizing laboratory measurement units...")
        df = df.copy()
        unit_rules = {
            'alb': ('unit_alb', {'g/l'}),
            'ca': ('unit_ca', {'mmol/l'}),
            'p': ('unit_p', {'mmol/l'}),
            'hb': ('unit_hb', {'g/l'}),
            'k': ('unit_k', {'mmol/l'}),
            'glu': ('unit_glu', {'mmol/l'}),
        }
        for val_col, (ucol, valid_units) in unit_rules.items():
            if val_col in df.columns and ucol in df.columns:
                u_norm = df[ucol].astype(str).str.strip().str.lower()
                bad_mask = df[ucol].notna() & (~u_norm.isin(valid_units))
                n_bad = int(bad_mask.sum())
                if n_bad > 0:
                    df.loc[bad_mask, val_col] = np.nan
                    print(f"  {val_col}: set {n_bad} mismatched-unit entries ({ucol}) to NaN")
        return df

    def process_creatinine_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'cre' in df.columns:
            df['cre'] = pd.to_numeric(df['cre'], errors='coerce')
            if 'unit' in df.columns:
                umol_mask = df['unit'].astype(str).str.contains('umol', case=False, na=False)
                mgdl_mask = df['unit'].astype(str).str.contains('mg', case=False, na=False)
                other_mask = ~(umol_mask | mgdl_mask)
                df.loc[umol_mask, 'cre_mgdl'] = df.loc[umol_mask, 'cre'] / 88.4
                df.loc[mgdl_mask, 'cre_mgdl'] = df.loc[mgdl_mask, 'cre']
                df.loc[other_mask, 'cre_mgdl'] = df.loc[other_mask, 'cre'] / 88.4
            else:
                df['cre_mgdl'] = df['cre'] / 88.4
        return df

    def _parse_proteinuria_dipstick_grade(self, series: pd.Series) -> pd.Series:
        if series is None:
            return series

        def parse_grade(x):
            if pd.isna(x):
                return np.nan
            if isinstance(x, (int, float, np.integer, np.floating)):
                v = float(x)
                if pd.isna(v):
                    return np.nan
                return 0.0 if v <= 0 else 1.0

            t = str(x).strip()
            if t == '':
                return np.nan
            t = (
                t.replace('\uff0b', '+')
                .replace('\ufe62', '+')
                .replace('\u2014', '-')
                .replace('\uff0d', '-')
                .replace('\u00b1', '+-')
            )
            tl = t.lower().replace(' ', '')
            # Negative / trace urinalysis reagent-strip strings (including Chinese EHR terms)
            if tl in {'-', 'neg', 'negative', '\u9634\u6027', '\u65e0', '\u65e0\u86cb\u767d\u5c3f', '\u65e0\u86cb\u767d', '0', '0.0', '0.00', 'none'}:
                return 0.0
            if tl in {'+-', '+/-', 'trace', 'tr', '\u5f31\u9633', '\u53ef\u7591', '\u5fae\u91cf', '\u7591'}:
                return 0.5
            if tl.endswith('+') and tl[:-1].isdigit():
                return float(max(0, int(tl[:-1])))
            plus_count = tl.count('+')
            if plus_count > 0:
                return float(plus_count)
            try:
                v = float(tl)
                if pd.isna(v):
                    return np.nan
                return 0.0 if v <= 0 else 1.0
            except Exception:
                return np.nan

        return series.map(parse_grade)

    def _convert_ualb_to_binary(self, series: pd.Series) -> pd.Series:
        if series is None:
            return series

        def convert_value(x):
            if pd.isna(x):
                return np.nan
            if isinstance(x, (int, float, np.integer, np.floating)):
                v = float(x)
                return np.nan if pd.isna(v) else (1 if v > 0 else 0)
            t = str(x).strip()
            if t == '':
                return np.nan
            t = t.replace('\uff0b', '+').replace('\ufe62', '+').replace('\u2014', '-').replace('\uff0d', '-')
            tl = t.lower().replace(' ', '')
            if tl in {'-', 'neg', 'negative', '\u9634\u6027', '\u65e0', '\u65e0\u86cb\u767d\u5c3f', '\u65e0\u86cb\u767d', '0', '0.0', '0.00', 'none'}:
                return 0
            if tl in {'±', '+/-', '+-', 'trace', 'tr', '\u5f31\u9633', '\u53ef\u7591', '\u5fae\u91cf', '\u7591'} or '+' in tl:
                return 1
            try:
                v = float(tl)
                return np.nan if pd.isna(v) else (1 if v > 0 else 0)
            except Exception:
                return np.nan

        return series.map(convert_value)

    def process_other_physiological_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply physiological plausibility bounds and within-patient causal LOCF imputation."""
        print("\n[Step 5] Applying physiological bounds and within-patient LOCF...")
        df = df.copy()
        df = df.sort_values(['pid', 'cre_date']).reset_index(drop=True)

        if 'height' in df.columns and 'weight' in df.columns:
            h = pd.to_numeric(df['height'], errors='coerce')
            w = pd.to_numeric(df['weight'], errors='coerce')
            h = h.where((h >= 100) & (h <= 250), np.nan)
            w = w.where((w >= 30) & (w <= 200), np.nan)
            calc_bmi = w / ((h / 100.0) ** 2)
            if 'bmi' in df.columns:
                df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce').fillna(calc_bmi)
            else:
                df['bmi'] = calc_bmi

        # Preserve pre-imputation serum potassium for KDIGO eligibility and safety audits
        if 'k' in df.columns:
            df['k_raw'] = pd.to_numeric(df['k'], errors='coerce')

        for col, (low, high) in self.clinical_ranges.PHYSIOLOGICAL_RANGES.items():
            if col not in df.columns:
                continue
            df[col] = pd.to_numeric(df[col], errors='coerce')
            n_clip = int(((df[col] < low) | (df[col] > high)).sum())
            df[col] = df[col].clip(lower=low, upper=high)
            if col not in {'egfr', 'age'}:
                df[f'{col}_missing'] = df[col].isna().astype(int)
            df[col] = df.groupby('pid')[col].ffill()
            if n_clip > 0:
                print(f"  {col}: clipped {n_clip} values outside [{low}, {high}], missing after LOCF={int(df[col].isna().sum())}")

        for liver_col in ['alt', 'ast']:
            if liver_col in df.columns:
                df[f'{liver_col}_abnormal'] = (df[liver_col] > 40.0).fillna(False).astype(int)

        if 'ualb' in df.columns:
            raw_ualb = df['ualb'].copy()
            dipstick_raw = self._parse_proteinuria_dipstick_grade(raw_ualb)
            df['proteinuria_dipstick_grade_raw'] = dipstick_raw
            df['ualb_missing'] = dipstick_raw.isna().astype(int)
            df['proteinuria_dipstick_grade'] = (
                df.groupby('pid')['proteinuria_dipstick_grade_raw'].ffill().fillna(0.0).clip(0.0, 4.0)
            )
            ualb_bin_raw = self._convert_ualb_to_binary(raw_ualb)
            df['_ualb_bin_raw'] = pd.to_numeric(ualb_bin_raw, errors='coerce')
            df['ualb'] = df.groupby('pid')['_ualb_bin_raw'].ffill().fillna(0).astype(int).clip(0, 1)
            df = df.drop(columns=['_ualb_bin_raw'])
            print(f"  UALB causal LOCF completed (positive={int(df['ualb'].sum())}, {df['ualb'].mean()*100:.1f}%)")

        return df

    def encode_categorical_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """Encode discrete visit-count bins and chief-complaint symptom flags without action or future leakage."""
        print("\n[Step 6] Encoding discrete and chief-complaint keyword features...")
        df = df.copy()
        encoded_features: List[str] = []

        if 'number' in df.columns:
            df['number_bin'] = pd.cut(
                df['number'],
                bins=[0, 1, 3, 5, 10, np.inf],
                labels=[0, 1, 2, 3, 4],
                right=True,
            ).astype(int)
            encoded_features.append('number_bin')

        if 'claim' in df.columns:
            claim_str = df['claim'].fillna('').astype(str)
            df['claim_length'] = claim_str.str.len()
            # Match Chinese chief-complaint terms for proteinuria, creatinine/renal function, hypertension, and edema
            df['claim_has_protein'] = claim_str.str.contains('\u86cb\u767d|\u5c3f\u86cb\u767d|\u86cb\u767d\u5c3f', na=False).astype(int)
            df['claim_has_creatinine'] = claim_str.str.contains('\u808c\u9150|\u80be\u529f\u80fd|\u80be\u529f', na=False).astype(int)
            df['claim_has_hypertension'] = claim_str.str.contains('\u9ad8\u8840\u538b|\u8840\u538b', na=False).astype(int)
            df['claim_has_edema'] = claim_str.str.contains('\u6c34\u80bf|\u6d6e\u80bf', na=False).astype(int)
            encoded_features.extend([
                'claim_has_protein', 'claim_has_creatinine',
                'claim_has_hypertension', 'claim_has_edema',
            ])

        return df, encoded_features

    def unify_and_remove_unit_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        print("\n[Step 7] Dropping auxiliary unit columns...")
        df = df.copy()
        unit_cols = [c for c in df.columns if str(c).lower() == 'unit' or str(c).lower().startswith('unit_')]
        if unit_cols:
            df = df.drop(columns=unit_cols)
            print(f"  Dropped {len(unit_cols)} unit columns")
        return df

    def extract_frozen_bert_embeddings(
        self,
        df: pd.DataFrame,
        bert_model_name: str,
        bert_dim: int = 768,
        save_path: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """Extract 768-D mean-pooled embeddings from frozen BERT (PCA is deferred to training folds)."""
        print("\n[Step 8] Extracting frozen 768-D BERT embeddings...")
        if 'claim' not in df.columns or not BERT_AVAILABLE:
            print("  Skipping BERT extraction: missing 'claim' column or transformers unavailable")
            return None

        try:
            abs_path = os.path.abspath(bert_model_name) if os.path.exists(bert_model_name) else bert_model_name
            local_only = os.path.isdir(abs_path)
            tokenizer = BertTokenizer.from_pretrained(abs_path, local_files_only=local_only)
            safetensors_file = os.path.join(abs_path, 'model.safetensors') if os.path.isdir(abs_path) else ''
            if safetensors_file and os.path.exists(safetensors_file) and not os.path.exists(os.path.join(abs_path, 'pytorch_model.bin')):
                try:
                    model = BertModel.from_pretrained(abs_path, local_files_only=local_only, use_safetensors=True)
                except Exception:
                    from transformers import BertConfig
                    from safetensors.numpy import load_file as load_safetensors_np
                    cfg = BertConfig.from_pretrained(abs_path, local_files_only=local_only)
                    model = BertModel(cfg)
                    np_dict = load_safetensors_np(safetensors_file)
                    cleaned = {
                        (k[5:] if k.startswith('bert.') else k): torch.from_numpy(np.array(v))
                        for k, v in np_dict.items()
                    }
                    model.load_state_dict(cleaned, strict=False)
            else:
                model = BertModel.from_pretrained(abs_path, local_files_only=local_only)
            model.eval()
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = model.to(device)
            print(f"  Loaded frozen BERT ({abs_path}), device={device}")
        except Exception as e:
            print(f"  Warning: failed to load BERT, skipping text embedding extraction: {e}")
            return None

        texts = df['claim'].fillna('').astype(str).tolist()
        batch_size = 64
        all_embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                encoded = tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors='pt',
                )
                encoded = {k: v.to(device) for k, v in encoded.items()}
                outputs = model(**encoded)
                mask = encoded['attention_mask'].unsqueeze(-1).float()
                pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                all_embs.append(pooled.cpu().numpy().astype(np.float32))
                if (i // batch_size + 1) % 50 == 0:
                    print(f"    Encoded {min(i + batch_size, len(texts))}/{len(texts)} chief complaints")

        embeddings = np.vstack(all_embs)
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.save(save_path, embeddings)
            print(f"  Saved {embeddings.shape} BERT embeddings to: {save_path}")
        return embeddings

    def prepare_final_features(self, df: pd.DataFrame, include_bert_pca_names: bool = True, bert_pca_dim: int = 64) -> Tuple[pd.DataFrame, List[str]]:
        """Assemble the leak-free 135-channel pre-decision state feature list."""
        print("\n[Step 9] Assembling leak-free state feature list...")
        z_features = [f'{c}_z' for c in self.clinical_ranges.CONTINUOUS_SCALE_COLS if c in df.columns]

        binary_and_causal = [
            'sex', 'smoking', 'alcohol',
            'ht', 'dm',
            'prior_cvd', 'prior_hf', 'prior_stroke', 'prior_kf',
            'history_rasi', 'history_sglt2i', 'history_mra',
            'ualb', 'proteinuria_dipstick_grade',
            'within_6months', 'alt_abnormal', 'ast_abnormal',
            'number_bin',
            'claim_has_protein', 'claim_has_creatinine', 'claim_has_hypertension', 'claim_has_edema',
        ]
        binary_and_causal = [c for c in binary_and_causal if c in df.columns]

        missing_features = sorted([c for c in df.columns if c.endswith('_missing')])

        bert_features = [f'claim_bert_{i}' for i in range(bert_pca_dim)] if include_bert_pca_names else []

        all_features = list(dict.fromkeys(z_features + binary_and_causal + missing_features + bert_features))

        # Guard against same-visit action or future-outcome leakage in state space
        forbidden = {
            'drug_mra', 'drug_sglt2i', 'drug_rasi', 'drug_glp1ra',
            'drug_mra_0', 'drug_mra_1', 'drug_sglt2i_0', 'drug_sglt2i_1', 'drug_rasi_0', 'drug_rasi_1',
            'cvd', 'kf', 'hf', 'stroke', 'death', 'after_death',
            'cvd_0', 'cvd_1', 'kf_0', 'kf_1', 'hf_0', 'hf_1', 'stroke_0', 'stroke_1',
            'bun', 'bun_z', 'bun_norm',
        }
        leaked = forbidden.intersection(all_features)
        assert len(leaked) == 0, f"Forbidden or leaked features detected in state space: {leaked}"

        print(f"  Final state dimension: {len(all_features)} "
              f"(z_continuous={len(z_features)}, causal_binary={len(binary_and_causal)}, "
              f"missing_masks={len(missing_features)}, bert_pca={len(bert_features)})")
        return df, all_features

    def process_pipeline_single(self, df: pd.DataFrame, save_bert_path: Optional[str] = None) -> Tuple[pd.DataFrame, List[str]]:
        print("=" * 60)
        print("CKD Longitudinal EHR Causal Preprocessing Pipeline")
        print("=" * 60)

        df = self.process_basic_info(df)
        df = self.process_diagnosis_vars(df)
        df = self.align_to_cre_date(df)
        df = self.create_ckd_stage(df)

        df = self.filter_data_by_date_and_count(df)
        df = self.filter_patients_first_visit_stage5(df)
        df = df.sort_values(['pid', 'cre_date']).reset_index(drop=True)
        df['_row_id'] = np.arange(len(df), dtype=int)

        df = self.extract_temporal_features(df)
        df = self.add_medication_history_features(df)
        df = self.clean_mismatched_units(df)
        df = self.process_creatinine_indicators(df)
        df = self.process_other_physiological_indicators(df)
        df, _ = self.encode_categorical_features(df)
        df = self.unify_and_remove_unit_columns(df)

        from config import ModelPaths, DataPaths
        bert_save = save_bert_path or DataPaths.get_bert_embeddings_path()
        self.bert_embeddings_ = self.extract_frozen_bert_embeddings(
            df,
            bert_model_name=ModelPaths.get_bert_model_path(),
            save_path=bert_save,
        )

        has_bert = self.bert_embeddings_ is not None
        df, final_features = self.prepare_final_features(df, include_bert_pca_names=has_bert, bert_pca_dim=64)

        print("\n" + "=" * 60)
        print(f"Preprocessing completed! Shape: {df.shape}, patients: {df['pid'].nunique()}, features: {len(final_features)}")
        print("=" * 60)
        return df, final_features


def main():
    import argparse
    import json
    from config import (
        BasePaths, DataPaths, DataProcessingOutputPaths, ensure_dir, init_directories
    )

    parser = argparse.ArgumentParser(description="Causal leak-free longitudinal CKD EHR preprocessing")
    parser.add_argument('--project_root', type=str, default=None, help='Override BasePaths.PROJECT_ROOT')
    parser.add_argument('--filter_post_ckd_date', action='store_true', default=False, help='Filter visits to cre_date >= ckd_date')
    args = parser.parse_args()
    if args.project_root:
        BasePaths.PROJECT_ROOT = args.project_root

    init_directories()
    preprocessor = CKDDataPreprocessor(filter_post_ckd_date=args.filter_post_ckd_date)
    raw_data_path = DataPaths.get_raw_data_path()
    df = preprocessor.load_data(raw_data_path)
    df_processed, features = preprocessor.process_pipeline_single(df)

    output_path = ensure_dir(DataProcessingOutputPaths.get_processed_data_output_path())
    df_processed.to_csv(output_path, index=False)
    print(f"\nSaved preprocessed dataset to: {output_path}")

    features_output_path = ensure_dir(DataProcessingOutputPaths.get_features_list_output_path())
    with open(features_output_path, 'w', encoding='utf-8') as f:
        json.dump({'features': features, 'feature_count': len(features)}, f, indent=2, ensure_ascii=False)
    print(f"Saved state feature list to: {features_output_path}")


if __name__ == "__main__":
    main()
