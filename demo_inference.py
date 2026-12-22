#!/usr/bin/env python3
"""
Standalone 5-Fold Pretrained CQL-DDQN Inference & Hard Safety Shield Demo.

Runs out-of-the-box without private EHR data by constructing three synthetic
clinical CKD vignettes, transforming raw clinical measurements + 768-D chief-
complaint embeddings through each fold's released FoldFeatureProcessor
(models/fold_{1..5}/fold_preprocessor.pkl), and evaluating all five pretrained
Offline CQL-DDQN checkpoints (models/fold_{1..5}/ckd_dqn_model.pth).
"""

import argparse
import json
import os
import numpy as np
import pandas as pd
import torch

from config import DataPaths, ModelPaths
from CKD_DRL_Model import Config, DQNAgent
from data_preprocessing import FoldFeatureProcessor

ACTION_NAMES = {
    0: "No RASi/SGLT2i/MRA",
    1: "MRA only",
    2: "SGLT2i only",
    3: "MRA + SGLT2i",
    4: "RASi only",
    5: "MRA + RASi",
    6: "SGLT2i + RASi",
    7: "MRA + SGLT2i + RASi",
}


def apply_hard_safety_shield(q_values: np.ndarray, obs_k: float, obs_sbp: float, obs_egfr: float) -> np.ndarray:
    """Mask contraindicated regimens strictly using pre-imputation observed labs/vitals."""
    q_masked = q_values.copy()
    for act in range(8):
        has_mra = bool(act & 1)
        has_sglt2i = bool(act & 2)
        has_rasi = bool(act & 4)
        if not np.isnan(obs_k) and obs_k > 5.5 and (has_rasi or has_mra):
            q_masked[act] = -1e9
        if not np.isnan(obs_k) and obs_k > 5.0 and has_mra:
            q_masked[act] = -1e9
        if not np.isnan(obs_sbp) and obs_sbp < 90.0 and has_rasi:
            q_masked[act] = -1e9
        if not np.isnan(obs_egfr) and obs_egfr < 20.0 and has_sglt2i:
            q_masked[act] = -1e9
        if not np.isnan(obs_egfr) and obs_egfr <= 25.0 and has_mra:
            q_masked[act] = -1e9
        if not np.isnan(obs_egfr) and obs_egfr < 15.0 and has_rasi:
            q_masked[act] = -1e9
    if np.all(q_masked <= -1e8):
        q_masked[0] = 0.0
    return q_masked


def build_synthetic_vignettes():
    """Construct 3 synthetic CKD clinical vignettes (no real patient data)."""
    rows = [
        dict(label="Case 1: Stage 3a T2D + Proteinuria (2+), K=4.3, on prior RASi/SGLT2i",
             egfr=52.0, alb=37.5, k=4.3, na=140.0, ca=2.25, p=1.18, glu=8.2, hba1c=7.8,
             sbp=138.0, dbp=82.0, hb=126.0, tg=2.1, tc=4.9, **{"LDL.C": 2.8, "HDL.C": 1.10},
             alt=22.0, ast=24.0, alp=78.0, tbil=11.0, pth=54.0, age=62.0, bmi=25.6,
             ckd_duration=1.5, number=4.0, days_since_last=35.0, days_since_first=210.0, claim_length=18.0,
             sex=1, smoking=0, alcohol=0, ht=1, dm=1, prior_cvd=0, prior_hf=0, prior_stroke=0, prior_kf=0,
             history_rasi=1, history_sglt2i=1, history_mra=0, ualb=1, proteinuria_dipstick_grade=2.0,
             within_6months=1, alt_abnormal=0, ast_abnormal=0, number_bin=2,
             claim_has_protein=1, claim_has_creatinine=1, claim_has_hypertension=1, claim_has_edema=0),
        dict(label="Case 2: Stage 2 Non-DM Proteinuric CKD (2+), K=4.1, on prior RASi",
             egfr=74.0, alb=40.0, k=4.1, na=141.0, ca=2.30, p=1.12, glu=5.3, hba1c=5.6,
             sbp=142.0, dbp=88.0, hb=136.0, tg=1.5, tc=4.6, **{"LDL.C": 2.5, "HDL.C": 1.25},
             alt=19.0, ast=20.0, alp=70.0, tbil=10.5, pth=42.0, age=54.0, bmi=24.0,
             ckd_duration=0.6, number=3.0, days_since_last=30.0, days_since_first=120.0, claim_length=14.0,
             sex=0, smoking=0, alcohol=0, ht=1, dm=0, prior_cvd=0, prior_hf=0, prior_stroke=0, prior_kf=0,
             history_rasi=1, history_sglt2i=0, history_mra=0, ualb=1, proteinuria_dipstick_grade=2.0,
             within_6months=1, alt_abnormal=0, ast_abnormal=0, number_bin=1,
             claim_has_protein=1, claim_has_creatinine=0, claim_has_hypertension=1, claim_has_edema=0),
        dict(label="Case 3: Stage 4 CKD + Hyperkalemia (K=5.8 mmol/L, eGFR=18.5) -> Safety Shield test",
             egfr=18.5, alb=35.0, k=5.8, na=138.0, ca=2.08, p=1.62, glu=6.4, hba1c=6.5,
             sbp=148.0, dbp=84.0, hb=104.0, tg=2.1, tc=4.6, **{"LDL.C": 2.6, "HDL.C": 1.05},
             alt=18.0, ast=21.0, alp=92.0, tbil=9.8, pth=165.0, age=72.0, bmi=24.1,
             ckd_duration=4.0, number=8.0, days_since_last=45.0, days_since_first=730.0, claim_length=22.0,
             sex=1, smoking=1, alcohol=0, ht=1, dm=1, prior_cvd=1, prior_hf=0, prior_stroke=0, prior_kf=0,
             history_rasi=1, history_sglt2i=0, history_mra=0, ualb=1, proteinuria_dipstick_grade=2.0,
             within_6months=1, alt_abnormal=0, ast_abnormal=0, number_bin=3,
             claim_has_protein=1, claim_has_creatinine=1, claim_has_hypertension=1, claim_has_edema=1),
    ]
    df = pd.DataFrame(rows)
    df["_row_id"] = np.arange(len(df), dtype=int)
    return df


def main():
    parser = argparse.ArgumentParser(description="Run 5-fold CQL-DDQN synthetic clinical vignette demo.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Torch device for inference (e.g. cuda or cpu)")
    args = parser.parse_args()
    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    with open(DataPaths.get_features_list_path(), "r", encoding="utf-8") as f:
        features = json.load(f)["features"]
    df_raw = build_synthetic_vignettes()
    routine_unmeasured = {"p", "pth", "LDL.C", "HDL.C", "bmi"}
    for col in [c for c in features if c.endswith("_missing")]:
        base_col = col[:-8]
        if base_col in routine_unmeasured:
            df_raw[base_col] = np.nan
            df_raw[col] = 1
        else:
            df_raw[col] = 0

    fold_q_all = []
    for fold_id in range(1, 6):
        proc = FoldFeatureProcessor.load(ModelPaths.get_fold_preprocessor_path(fold_id))
        bert_neutral = np.tile(proc.pca_.mean_, (len(df_raw), 1))
        df_fold = proc.transform(df_raw, bert_embeddings=bert_neutral)
        X = df_fold[features].to_numpy(dtype=np.float32)

        agent = DQNAgent(len(features), Config.NUM_ACTIONS)
        agent.device = device
        agent.q_network.to(device)
        agent.target_network.to(device)
        agent.load(ModelPaths.get_fold_model_path(fold_id))
        agent.q_network.eval()
        with torch.no_grad():
            q = agent.q_network(torch.from_numpy(X).to(device)).cpu().numpy()
        fold_q_all.append(q)

    mean_q = np.mean(np.stack(fold_q_all, axis=0), axis=0)
    print(f"Loaded 5-fold CQL-DDQN checkpoints & preprocessors on [{device}] (state_dim={len(features)}).\n")
    out_rows = []
    for idx, row in df_raw.iterrows():
        q_vec = mean_q[idx]
        raw_act = int(np.argmax(q_vec))
        shield_q = apply_hard_safety_shield(q_vec, row["k"], row["sbp"], row["egfr"])
        safe_act = int(np.argmax(shield_q))
        print(f"[{row['label']}]")
        print(f"  5-Fold Mean Q-values : {np.round(q_vec, 3).tolist()}")
        print(f"  Unshielded Action    : {raw_act} ({ACTION_NAMES[raw_act]}) | Q = {q_vec[raw_act]:.3f}")
        print(f"  Safety-Shield Action : {safe_act} ({ACTION_NAMES[safe_act]}) | Q = {q_vec[safe_act]:.3f}\n")
        out_rows.append({
            "vignette": row["label"], "obs_egfr": row["egfr"], "obs_k": row["k"], "obs_sbp": row["sbp"],
            "unshielded_action": raw_act, "unshielded_regimen": ACTION_NAMES[raw_act],
            "unshielded_q": round(float(q_vec[raw_act]), 4),
            "shielded_action": safe_act, "shielded_regimen": ACTION_NAMES[safe_act],
            "shielded_q": round(float(q_vec[safe_act]), 4),
        })
    out_csv = os.path.join("output", "evaluation", "demo_predictions.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(out_rows).to_csv(out_csv, index=False)
    print(f"Saved vignette predictions to: {out_csv}")


if __name__ == "__main__":
    main()
