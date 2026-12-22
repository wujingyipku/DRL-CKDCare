# Data availability

Person-level electronic health record (EHR) microdata are **not included** in this repository due to patient privacy and institutional ethical restrictions (IRB approval `2024R480-001`). Upstream raw hospital database cleaning scripts and source extracts are likewise omitted from this public release. Further enquiries regarding controlled academic access may be directed to the corresponding author in accordance with institutional governance policies.

## Expected longitudinal cohort schema (`data/data.csv`)

When running `data_preprocessing.py` and `train_ckd_drl.py` on an authorized local longitudinal CKD cohort, place the de-identified visit-level table at `data/data.csv` (or override the directory via `CKD_DATA_DIR`). Each row represents a clinical serum creatinine visit (`pid`, `cre_date`) with:

- **Demographics & lifestyle**: `age`, `sex`, `bmi`, `smoking`, `alcohol`
- **Comorbidities & endpoint dates**: `ht`, `dm`, `ckd_date`, `death`, `death_date`, `kf_date`, `cvd_date`, `hf_date`, `stroke_date` (used to construct strictly causal pre-visit `prior_*` indicators where `event_date <= cre_date` and post-decision interval incident endpoints)
- **Laboratory & vital measurements**: `egfr`, `cre`, `ualb`, `alb`, `k`, `na`, `ca`, `p`, `glu`, `hba1c`, `sbp`, `dbp`, `hb`, `tg`, `tc`, `LDL.C`, `HDL.C`, `alt`, `ast`, `alp`, `tbil`, `pth`
- **Chief-complaint text**: `claim` (encoded by frozen `bert-base-chinese` into 768-D embeddings and reduced via fold-isolated 64-D PCA)
- **Target drug prescriptions**: `drug_mra`, `drug_sglt2i`, `drug_rasi` (used strictly to encode observed physician actions `0..7` and lagged within-patient `history_*`, never exposed in state `s_t`)

## Fold-isolated preprocessing and checkpoint artifacts

Only aggregate structural and model artifacts containing **zero** patient-level records or identifiers are shipped in this repository:

| File | Path | Shipped |
|---|---|---|
| Causal zero-leakage visit table | `output/processed/ckd_drl_processed.csv` | No (person-level) |
| Frozen `bert-base-chinese` 768-D visit embeddings | `output/processed/claim_bert_raw768.npy` | No (person-level) |
| Canonical 135-channel state feature specification | `output/processed/features_list.json` | **Yes** |
| Fold-isolated medians, Z-score scalers & 64-D PCA (`k = 1..5`) | `models/fold_{1..5}/fold_preprocessor.pkl` | **Yes** |
| Five-fold CQL-DDQN checkpoints (`k = 1..5`) | `models/fold_{1..5}/ckd_dqn_model.pth` | **Yes** |

## Synthetic demonstration data

To evaluate the five released checkpoints and fold-isolated preprocessors out of the box without patient microdata, `demo_inference.py` synthesizes three clinical CKD vignettes in memory (spanning routine missingness masks, fold-median imputation, Z-score scaling, 64-D PCA projection, and pre-imputation `K` / `SBP` / `eGFR` safety checks) and writes predictions to:

```text
output/evaluation/demo_predictions.csv
```
