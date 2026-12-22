# Analysis code for "Offline deep reinforcement learning of dynamic treatment policies for chronic kidney disease from retrospective longitudinal electronic health records"

The dynamic chronic kidney disease (CKD) treatment recommendation framework was developed based on an offline Conservative Double Deep Q-Network (CQL-DDQN) architecture, comprising four functional components: a leak-free causal pre-decision state representation pipeline with fold-isolated standardization and 64-component Chinese BERT-PCA (135 channels), a three-layer LayerNorm multilayer perceptron Q-network regularized against out-of-distribution action extrapolation (α_CQL = 0.08) across eight discrete cardiorenal drug combinations (renin–angiotensin system inhibitors [RASi], sodium–glucose cotransporter-2 inhibitors [SGLT2i], and mineralocorticoid receptor antagonists [MRA]), a zero-circularity pure clinical outcome reward function, and a deployment-time Hard Safety Shield masking physiologically contraindicated regimens. The model was trained and evaluated via patient-grouped five-fold out-of-fold (OOF) cross-validation using retrospective longitudinal electronic health records (EHRs) from a municipal healthcare network (3,869 patients; 22,875 clinical visits; 19,006 unique decision transitions) and further assessed on a temporal forward split (2020–2023 training to 2024–2025 testing). Policy performance was evaluated across three complementary dimensions: zero-circularity concordance with KDIGO 2024 guideline-directed medical therapy (GDMT), independent off-policy evaluation (fitted Q evaluation [MSE-FQE] and clipped weighted doubly robust [WDR] value estimation across 11 benchmark policies), and baseline-stage-standardized and multivariable competing-risk associations with short-term kidney function (stage-specific eGFR goal achievement and final eGFR) and incident long-term clinical endpoints (all-cause mortality, kidney failure [KF], cardiovascular disease [CVD], heart failure [HF], and stroke).

## Overview

This repository contains the **core offline CQL-DDQN model code, the five-fold pretrained checkpoints** (`models/fold_{1..5}/ckd_dqn_model.pth`), **the fold-isolated feature preprocessors** (`models/fold_{1..5}/fold_preprocessor.pkl`), the canonical 135-channel state specification (`output/processed/features_list.json`), the out-of-fold evaluation and plotting pipeline for manuscript Table 1 and Figures 2–6, and the off-policy evaluation, multivariable survival, ablation, and sensitivity analysis suite under `supplementary_analyses/scripts/`. Upstream raw EHR database cleaning scripts and person-level microdata are not part of this release. See [`data/README.md`](data/README.md).

## Data availability

Person-level EHR microdata (`data/data.csv`, `output/processed/ckd_drl_processed.csv`, and visit-level chief-complaint embeddings `output/processed/claim_bert_raw768.npy`) are **not included** in this repository due to patient privacy and institutional ethical restrictions (IRB approval `2024R480-001`). Synthetic clinical vignettes used to test the released five-fold checkpoints and fold-isolated preprocessors out of the box are constructed directly by `demo_inference.py`. See [`data/README.md`](data/README.md).

Aggregate five-fold training and out-of-fold validation summaries are included under `output/training/training_kfold.json`, `output/training/training_fold_{1..5}_summary.json`, and `output/evaluation/oof_kfold_summary.json`. They hold fold-level sample counts, clinical step rewards, mean Q-value advantages over observed physician prescriptions, action concordance rates, and stage-standardized eGFR goal-achieving rates. They do not contain patient identifiers.

## Requirements and how to run

- Python 3.8+ with the packages in `requirements.txt` (`torch`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `transformers`, `statsmodels`, `lifelines`, `matplotlib`, `seaborn`), plus R 4.0+ (`survival` package) when running Fine–Gray competing-risk survival scripts.

```bash
pip install -r requirements.txt
python demo_inference.py --device cuda
```

`demo_inference.py` loads `output/processed/features_list.json`, the five fold-isolated preprocessors (`models/fold_{1..5}/fold_preprocessor.pkl`), and the five pretrained checkpoints (`models/fold_{1..5}/ckd_dqn_model.pth`), transforms three synthetic CKD clinical vignettes (applying fold-median imputation, Z-score scaling, and 64-component PCA projection), and writes five-fold ensemble predictions to `output/evaluation/demo_predictions.csv`. Two policy modes are evaluated for each clinical vignette:

- `Unshielded Action` — greedy action maximizing the five-fold ensemble Q-function argmax_a Q(s_t, a) across the eight RASi/SGLT2i/MRA combinations.
- `Safety-Shield Action` — greedy action after applying the pre-imputation Hard Safety Shield, which masks RASi and MRA when observed serum potassium K > 5.5 mmol/L or eGFR < 15 mL/min/1.73 m², masks MRA when observed K > 5.0 mmol/L or eGFR ≤ 25 mL/min/1.73 m², masks RASi when observed systolic blood pressure SBP < 90 mmHg, and masks SGLT2i when observed eGFR < 20 mL/min/1.73 m².

When running the full five-fold leak-free training and out-of-fold evaluation pipeline on an authorized local EHR cohort placed at `data/data.csv`:

```bash
python data_preprocessing.py
python train_ckd_drl.py --kfold 5 --episodes 10000
python evaluate_and_visualize.py --kfold 5
python evaluate_cdk_guideline.py --kfold 5
```

Independent off-policy evaluation (11 policies with 1,000× patient-cluster bootstrap), multivariable cause-specific Cox / Fine–Gray survival analyses, component ablations (A1–A5), and sensitivity analyses (S1–S10) are executed via:

```bash
python supplementary_analyses/scripts/run_stage1_stats_and_sensitivity.py
python supplementary_analyses/scripts/run_stage2_ope_and_baselines.py
python supplementary_analyses/scripts/run_stage3_ablations_and_retrain_sens.py
```

These evaluation entry points write the primary manuscript figures under `output/evaluation/`:

| Output | Manuscript | Cohort / Scope | Entry script |
|--|--|--|--|
| `output/evaluation/cdk_guideline/` | Figure 2 | 19,006 OOF transitions (12,748 GDMT-eligible) | `evaluate_cdk_guideline.py` |
| `output/evaluation/treatment_policy_by_stage_heatmaps.pdf` | Figure 3 | CKD Stages 1–4 OOF visits | `evaluate_and_visualize.py` |
| `output/evaluation/concordance_relationship.pdf` | Figure 4 | Short-term eGFR outcomes (All & Active-Rx) | `evaluate_and_visualize.py` |
| `output/evaluation/Figure_5_mortality_kf_vs_concordance.pdf` | Figure 5 | Incident mortality & KF (All & Active-Rx) | `evaluate_and_visualize.py` |
| `output/evaluation/Figure_6_cvd_hf_stroke_vs_concordance.pdf` | Figure 6 | Incident CVD, HF & stroke (All & Active-Rx) | `evaluate_and_visualize.py` |

Figure 2 presents pooled five-fold out-of-fold visit-level concordance of offline CQL-DDQN recommendations (coral red) and observed physician prescriptions (steel blue) with KDIGO 2024 guideline-directed medical therapy across 19,006 unique transitions, reporting both percentage concordance and numerator/denominator visit counts for overall any-indicated therapy, full multi-class adherence, RASi (overall, non-diabetic, and diabetic strata), SGLT2i (composite and indication-specific clauses), and MRA (restricted to diabetic CKD visits with eGFR > 25 mL/min/1.73 m², pre-decision observed serum potassium 3.5–5.0 mmol/L, reagent-strip proteinuria ≥ 1+, and prior RASi exposure).

Figure 3 displays stage-stratified medication regimen distributions comparing observed physician prescriptions (left heatmap) and offline CQL-DDQN recommendations (right heatmap) across CKD Stages 1–4 over the eight discrete regimens (`No RASi/SGLT2i/MRA`, `MRA only`, `SGLT2i only`, `MRA + SGLT2i`, `RASi only`, `MRA + RASi`, `SGLT2i + RASi`, and `MRA + SGLT2i + RASi`).

Figure 4 presents baseline-stage-standardized relationships between physician–CQL-DDQN treatment concordance and short-term kidney outcomes: panel (a) shows final stage-specific eGFR goal-achieving rate (>90, >60, >45, and >30 mL/min/1.73 m² for baseline Stages 1, 2, 3, and 4, respectively) and panel (b) shows mean final eGFR across five concordance strata (`0–20%`, `20–40%`, `40–60%`, `60–80%`, and `80–100%`) in all patients (N = 3,869; dashed lines, open squares) and the active-treatment cohort excluding mutual no-target-drug transitions (`0 == 0`; N = 2,993; solid lines, filled circles), overlaid with unbinned scatter bubbles (n ≥ 5) and baseline-stage-adjusted continuous linear regression fits with 95% confidence bands.

Figure 5 shows baseline-stage-standardized incident all-cause mortality (panel a; N = 3,869) and incident kidney failure after excluding baseline prevalent cases (panel b; at-risk N = 3,867) across physician–CQL-DDQN concordance strata in both the overall and active-treatment cohorts, overlaid with baseline-stage-adjusted continuous logistic regression fits and 95% confidence bands. Figure 6 presents the corresponding baseline-stage-standardized incidence curves and continuous logistic fits for incident cardiovascular disease (panel a), heart failure (panel b), and stroke (panel c).

## File map

<table style="width:100%; table-layout:fixed;">
  <colgroup>
    <col style="width:18%">
    <col style="width:47%">
    <col style="width:35%">
  </colgroup>
  <thead>
    <tr>
      <th align="left" style="width:18%;">File</th>
      <th align="left" style="width:47%;">Computes</th>
      <th align="left" style="width:35%;">Reproduces</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">demo_inference.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Five-fold ensemble Q-values and recommended regimens under unshielded CQL-DDQN and the Hard Safety Shield across synthetic CKD clinical vignettes</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">output/evaluation/demo_predictions.csv</code></td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">config.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Repository-relative directory resolution, fold checkpoint paths, and Chinese BERT encoder path configuration</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">No separate output</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">data_preprocessing.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Causal pre-decision EHR filtering, physiological plausibility bounds, within-patient LOCF, frozen 768-D Chinese BERT extraction, and <code style="white-space:normal; word-break:break-all;">FoldFeatureProcessor</code> (fold-isolated median imputation, Z-score scaling, and 64-D PCA)</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">output/processed/features_list.json</code>, <code style="white-space:normal; word-break:break-all;">models/fold_{1..5}/fold_preprocessor.pkl</code>, and person-level cleaned data (Supplementary Table S5; not shipped)</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">CKD_DRL_Model.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Three-layer LayerNorm MLP Q-network (135 → 256 × 3 → 8; 169,992 parameters), offline transition extraction, pure clinical outcome reward, Huber TD + CQL loss (α_CQL = 0.08), and Polyak target updates</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">The forward pass and offline RL update of the CQL-DDQN policy (Supplementary Table S5)</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">train_ckd_drl.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Patient-grouped five-fold cross-validation (<code style="white-space:normal; word-break:break-all;">GroupKFold</code>), fold-isolated preprocessing fit, and 10,000-step offline CQL-DDQN training per fold (seeds 43–47)</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">models/fold_{1..5}/ckd_dqn_model.pth</code>, <code style="white-space:normal; word-break:break-all;">output/training/training_kfold.json</code>, and Supplementary Figure S3</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">evaluate_and_visualize.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Zero-duplication five-fold out-of-fold policy inference, baseline-prevalent exclusion, baseline-stage direct standardization, and active-treatment (<code style="white-space:normal; word-break:break-all;">excl. 0 == 0</code>) stratified outcome analyses</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Table 1, Figures 3–6, and <code style="white-space:normal; word-break:break-all;">output/evaluation/oof_kfold_summary.json</code></td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">evaluate_cdk_guideline.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Zero-circularity five-fold out-of-fold concordance audit against KDIGO 2024 clinical practice recommendations for RASi, SGLT2i, and MRA</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Figure 2 and KDIGO 2024 GDMT concordance summaries (Supplementary Table S2)</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">supplementary_analyses/scripts/run_stage1_stats_and_sensitivity.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Welch ANOVA, baseline SMD, multivariable OLS/logistic regression, cause-specific Cox &amp; Fine–Gray competing-risk calls, Hard Safety Shield audit, gradient feature attribution, 14-subgroup fairness, and S5–S8a sensitivities</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Supplementary Tables S9, S11, S12, S14, S15 and Supplementary Figure S9</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">supplementary_analyses/scripts/run_stage2_ope_and_baselines.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Five-fold calibrated behavior policy, action-support overlap, independent MSE-FQE, clipped WDR, clipped WPDIS/ESS, and 1,000× patient-cluster bootstrap across 11 benchmark policies</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Supplementary Tables S7–S8 and Supplementary Figure S8</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">supplementary_analyses/scripts/run_stage3_ablations_and_retrain_sens.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Five-fold component ablations (A1–A5), alternative rewards (S1a/S1b), MICE imputation (S2), continuous-time discounting (S3a), multi-seed stability (S3b), and 2020–2023 → 2024–2025 temporal external validation (S8b)</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Supplementary Table S13</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">supplementary_analyses/scripts/run_cql_sensitivity_experiments.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Five-fold sensitivity comparison across CQL regularization strengths (α_CQL ∈ {0.03, 0.05, 0.08}) and amplified hard-endpoint penalty weights</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Supplementary Table S6</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">supplementary_analyses/scripts/stage4_{m1_m2_ope,m3_survival,m4_m5_clinical}.py</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Paired ΔFQE/ΔWDR &amp; non-terminal censoring FQE, early-window Landmark &amp; time-varying Cox/Fine–Gray (S9–S10), hemodynamic dip rollback, crash-lander exclusion, and class switching/discontinuation audits</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Supplementary Table S10 and extended sensitivity entries in Supplementary Tables S8, S11, S12, S15</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">supplementary_analyses/scripts/{run_finegray,run_stage4_survival}.R</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">R <code style="white-space:normal; word-break:break-all;">survival::coxph</code>, Schoenfeld residual proportional-hazards tests (<code style="white-space:normal; word-break:break-all;">cox.zph</code>), and <code style="white-space:normal; word-break:break-all;">survival::finegray</code> competing-risk regression engines</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Competing-risk subdistribution hazard ratios (sHRs) in Supplementary Table S11</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">output/processed/features_list.json</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Ordered 135-channel pre-decision state feature names (27 Z-score continuous, 22 causal clinical/history, 22 missingness masks, and 64 BERT-PCA channels)</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">The input state tensor consumed by <code style="white-space:normal; word-break:break-all;">CKD_DRL_Model.py</code> and <code style="white-space:normal; word-break:break-all;">demo_inference.py</code></td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">models/fold_{1..5}/fold_preprocessor.pkl</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Serialized <code style="white-space:normal; word-break:break-all;">FoldFeatureProcessor</code> objects holding training-fold medians, means/SDs, and 64-component PCA projection matrices</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Leak-free fold-isolated state transformation for folds 1–5</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">models/fold_{1..5}/ckd_dqn_model.pth</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Manuscript five-fold CQL-DDQN checkpoints (<code style="white-space:normal; word-break:break-all;">q_network</code>, <code style="white-space:normal; word-break:break-all;">target_network</code>, and hyperparameters; seeds 43–47)</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">The five-fold ensemble and out-of-fold models used for the reported results</td>
    </tr>
    <tr>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;"><code style="white-space:normal; word-break:break-all;">output/training/training_kfold.json</code>, <code style="white-space:normal; word-break:break-all;">output/evaluation/oof_kfold_summary.json</code></td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Aggregate five-fold training convergence metadata and pooled out-of-fold validation metrics</td>
      <td style="word-break:break-word; overflow-wrap:anywhere; vertical-align:top;">Fold-level validation metrics (zero patient identifiers)</td>
    </tr>
  </tbody>
</table>

## License

MIT — see [LICENSE](LICENSE). The license covers this code and the released aggregate model checkpoints and fold preprocessors. It does not cover underlying patient-level EHR microdata, which remain restricted under institutional ethical approval (`2024R480-001`).
