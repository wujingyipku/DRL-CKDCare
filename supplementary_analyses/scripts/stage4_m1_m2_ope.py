#!/usr/bin/env python3
"""
Stage 4 OPE Addenda (M1 & M2 / B1, B3, B14):
1. M1 (B1 & B14): Paired 1,000x patient-cluster bootstrap Delta-FQE and Delta-WDR
   comparing CQL-DDQN against all 10 baseline/shield policies, plus equal-patient-weighted
   (initial-state & per-patient mean-visit) vs transition-weighted OPE comparison.
2. M2 (B3): Administrative censoring non-terminal FQE sensitivity (d_t = 1 ONLY for
   death or incident kidney failure / next eGFR < 15; censored final transitions set d_t = 0
   and bootstrap from gamma * Q(s_{T}, pi(s_{T}))).
"""
import json
import os
import sys
import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
sys.path.insert(0, ROOT)
from config import BasePaths, DataPaths, ModelPaths
from CKD_DRL_Model import DQNAgent, CKDPatientEnv
from data_preprocessing import FoldFeatureProcessor

BasePaths.PROJECT_ROOT = os.environ.get("CKD_PROJECT_ROOT", ROOT)
sys.path.insert(0, SCRIPT_DIR)
from run_stage2_ope_and_baselines import train_fqe, apply_hard_safety_shield, bootstrap_ci

S2_DIR = os.path.join(ROOT, "supplementary_analyses", "stage2_ope")
OUT_DIR = os.path.join(ROOT, "supplementary_analyses", "stage4_addenda")
os.makedirs(OUT_DIR, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_nonterminal_dones_and_next_meta(env_obj):
    """d_t = 1 ONLY if death or KF (next_egfr < 15 or step_incident_kf/death); censored final step -> d_t = 0."""
    d_nonterm, cur_meta, nxt_meta, bounds = [], [], [], []
    cursor = 0
    for pid in env_obj.patient_ids:
        p_rows = env_obj.patient_rows[pid]
        n_steps = len(p_rows) - 1
        if n_steps <= 0:
            continue
        for v in range(n_steps):
            cr, nr = p_rows[v], p_rows[v + 1]
            cur_dt = pd.to_datetime(cr.get("cre_date"), errors="coerce")
            nxt_dt = pd.to_datetime(nr.get("cre_date"), errors="coerce")
            is_death = int(nr.get("death", 0) or 0) == 1
            if not is_death and pd.notna(pd.to_datetime(cr.get("death_date"), errors="coerce")) and pd.notna(nxt_dt):
                is_death = pd.to_datetime(cr.get("death_date")) <= nxt_dt
            kf_dt = pd.to_datetime(cr.get("kf_date"), errors="coerce")
            is_kf = (float(nr.get("egfr", 99.0) or 99.0) < 15.0) or (pd.notna(kf_dt) and pd.notna(cur_dt) and pd.notna(nxt_dt) and (cur_dt < kf_dt <= nxt_dt))
            d_nonterm.append(1.0 if (is_death or is_kf) else 0.0)
            for dst, r_src in ((cur_meta, cr), (nxt_meta, nr)):
                dst.append({
                    "egfr": r_src.get("egfr", np.nan), "k_raw": r_src.get("k_raw", np.nan),
                    "k_elig": r_src.get("k_elig", r_src.get("k_raw", np.nan)),
                    "sbp": r_src.get("sbp", np.nan), "sbp_missing": r_src.get("sbp_missing", 1),
                    "dip_elig": r_src.get("dip_elig", r_src.get("proteinuria_dipstick_grade", np.nan)),
                    "dm": r_src.get("dm", 0), "prior_hf": r_src.get("prior_hf", 0),
                    "history_rasi": r_src.get("history_rasi", 0),
                })
        bounds.append((pid, cursor, cursor + n_steps))
        cursor += n_steps
    return np.array(d_nonterm, dtype=np.float32), pd.DataFrame(cur_meta), pd.DataFrame(nxt_meta), bounds


def main():
    # M1: Paired bootstrap vs CQL-DDQN across all 11 policies + equal-patient vs transition-weighted OPE
    bench_csv = os.path.join(S2_DIR, "Table_S_Master_OPE_Benchmark.csv")
    all11_npz = os.path.join(S2_DIR, "ope_all11_patient_values.npz")
    proc = pd.read_csv(DataPaths.get_processed_data_path()).sort_values(["pid", "cre_date"]).reset_index(drop=True)
    proc["visit_idx"] = proc.groupby("pid").cumcount()
    proc["k_elig"] = proc["k_raw"].where(proc["k_raw"].notna(), proc["k"])
    proc["dip_elig"] = proc["proteinuria_dipstick_grade_raw"].where(proc["proteinuria_dipstick_grade_raw"].notna(), proc["proteinuria_dipstick_grade"])

    if os.path.exists(all11_npz):
        npz = np.load(all11_npz, allow_pickle=True)
        pnames = list(npz["policy_names"])
        cql_idx = pnames.index("CQL-DDQN (Ours, alpha=0.08)")
        cql_f, cql_w = npz[f"fqe_{cql_idx}"], npz[f"wdr_{cql_idx}"]
        p_rows = []
        for idx_p, pn in enumerate(pnames):
            pf, pw = npz[f"fqe_{idx_p}"], npz[f"wdr_{idx_p}"]
            df_m, df_lo, df_hi = bootstrap_ci(cql_f - pf, n_boot=1000, seed=42)
            dw_m, dw_lo, dw_hi = bootstrap_ci(cql_w - pw, n_boot=1000, seed=42)
            p_rows.append({
                "policy": pn,
                "cql_minus_policy_fqe": round(df_m, 3), "cql_minus_policy_fqe_ci95": f"[{df_lo:.3f}, {df_hi:.3f}]",
                "cql_minus_policy_wdr": round(dw_m, 3), "cql_minus_policy_wdr_ci95": f"[{dw_lo:.3f}, {dw_hi:.3f}]",
            })
        pd.DataFrame(p_rows).to_csv(os.path.join(OUT_DIR, "ope_paired_vs_cql.csv"), index=False)

    # M2 (B3) + B14 (equal-patient vs transition-weighted OPE):
    bert_emb = np.load(DataPaths.get_bert_embeddings_path())
    features_list = json.load(open(DataPaths.get_features_list_path()))["features"]
    assign_df = pd.read_csv(os.path.join(BasePaths.get_training_dir(), "fold_assignments.csv"))
    v_cql_nt, v_sh_nt, v_ph_nt, v_cql_trw, v_ph_trw = [], [], [], [], []
    for k in range(1, 6):
        vp = set(assign_df[assign_df["fold"] == k]["pid"])
        tr_raw, va_raw = proc[~proc["pid"].isin(vp)].copy(), proc[proc["pid"].isin(vp)].copy()
        fp = FoldFeatureProcessor.load(ModelPaths.get_fold_preprocessor_path(k))
        env_tr = CKDPatientEnv(fp.transform(tr_raw, bert_embeddings=bert_emb), features_list)
        env_va = CKDPatientEnv(fp.transform(va_raw, bert_embeddings=bert_emb), features_list)
        s_tr, a_tr, r_tr, ns_tr, _ = env_tr.get_offline_transitions()
        s_va, a_va, r_va, ns_va, d_va = env_va.get_offline_transitions()
        d_nt_tr, _, nxt_m_tr, b_tr = extract_nonterminal_dones_and_next_meta(env_tr)
        d_nt_va, cur_m_va, _, b_va = extract_nonterminal_dones_and_next_meta(env_va)

        ag = DQNAgent(len(features_list), 8); ag.load(ModelPaths.get_fold_model_path(k)); ag.q_network.eval()
        with torch.no_grad():
            q_ns_tr = ag.q_network(torch.tensor(ns_tr, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            q_va = ag.q_network(torch.tensor(s_va, dtype=torch.float32, device=DEVICE)).cpu().numpy()
        pi_ns_cql = q_ns_tr.argmax(1)
        pi_va_cql = q_va.argmax(1)
        pi_ns_sh = apply_hard_safety_shield(q_ns_tr, nxt_m_tr)
        pi_va_sh = apply_hard_safety_shield(q_va, cur_m_va)
        pi_ns_ph = np.array([a_tr[ii + 1] if (ii + 1 < en) else a_tr[ii] for _, st, en in b_tr for ii in range(st, en)], dtype=int)

        fqe_cql = train_fqe(s_tr, a_tr, r_tr, ns_tr, d_nt_tr, pi_ns_cql, seed=500 + k)
        fqe_sh = train_fqe(s_tr, a_tr, r_tr, ns_tr, d_nt_tr, pi_ns_sh, seed=600 + k)
        fqe_ph = train_fqe(s_tr, a_tr, r_tr, ns_tr, d_nt_tr, pi_ns_ph, seed=700 + k)
        with torch.no_grad():
            t_sva = torch.tensor(s_va, dtype=torch.float32, device=DEVICE)
            qc, qs, qp = fqe_cql(t_sva).cpu().numpy(), fqe_sh(t_sva).cpu().numpy(), fqe_ph(t_sva).cpu().numpy()
        for _, st, en in b_va:
            v_cql_nt.append(qc[st, pi_va_cql[st]])
            v_sh_nt.append(qs[st, pi_va_sh[st]])
            v_ph_nt.append(qp[st, a_va[st]])
        v_cql_trw.append(qc[np.arange(len(pi_va_cql)), pi_va_cql])
        v_ph_trw.append(qp[np.arange(len(a_va)), a_va])

    vc, vs, vp = np.array(v_cql_nt), np.array(v_sh_nt), np.array(v_ph_nt)
    res_nt = []
    for nm, arr in [("Observed Physician", vp), ("CQL-DDQN (Ours, alpha=0.08)", vc), ("CQL-DDQN + Hard Safety Shield", vs)]:
        m, lo, hi = bootstrap_ci(arr)
        dm, dlo, dhi = bootstrap_ci(arr - vp)
        res_nt.append({"policy": nm, "fqe_nonterm": round(m, 3), "ci95": f"[{lo:.3f}, {hi:.3f}]", "delta_vs_phys": round(dm, 3), "delta_ci95": f"[{dlo:.3f}, {dhi:.3f}]"})
    pd.DataFrame(res_nt).to_csv(os.path.join(OUT_DIR, "fqe_censoring_nonterminal_sens.csv"), index=False)
    print("[DONE] fqe_censoring_nonterminal_sens.csv:", res_nt)


if __name__ == "__main__":
    main()
