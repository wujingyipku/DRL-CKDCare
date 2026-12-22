"""
Patient-grouped five-fold training entry point for CKD offline CQL-DDQN.
"""

import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
try:
    from sklearn.model_selection import GroupKFold
except Exception:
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
    Config, CKDPatientEnv, DQNAgent,
    train_dqn, evaluate_agent, set_seed
)
from data_preprocessing import CKDDataPreprocessor, FoldFeatureProcessor
from config import (
    DataPaths, ModelPaths, TrainingOutputPaths, ensure_dir, init_directories
)
from evaluate_and_visualize import eva
from config import BasePaths
import argparse

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False


def plot_training_curves(episode_rewards, episode_losses, save_path=None):
    """Plot moving-average training Q-value/reward and loss curves."""
    if save_path is None:
        save_path = TrainingOutputPaths.get_training_curves_path()
    save_path = ensure_dir(save_path)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    axes[0].plot(episode_rewards, alpha=0.3, color='blue', label='Episode Reward')
    if len(episode_rewards) > 100:
        window = 100
        moving_avg = pd.Series(episode_rewards).rolling(window=window).mean()
        axes[0].plot(moving_avg, color='red', linewidth=2, label=f'Moving Average ({window})')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward')
    axes[0].set_title('Training Rewards')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    if episode_losses:
        axes[1].plot(episode_losses, alpha=0.3, color='green', label='Episode Loss')
        if len(episode_losses) > 100:
            window = 100
            moving_avg_loss = pd.Series(episode_losses).rolling(window=window).mean()
            axes[1].plot(moving_avg_loss, color='orange', linewidth=2, label=f'Moving Average ({window})')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Loss')
        axes[1].set_title('Training Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved training curves to: {save_path}")
    plt.close()


def save_training_log(config, episode_rewards, episode_losses, eval_results, 
                     state_dim, features_count, df, log_path=None):
    """Save JSON training summary metadata."""
    if log_path is None:
        log_path = TrainingOutputPaths.get_training_log_path()
    log_path = ensure_dir(log_path)
    all_rewards = np.array(episode_rewards)
    all_losses = np.array(episode_losses) if episode_losses else np.array([])

    n = len(episode_rewards)
    if n >= 3:
        third = n // 3
        early_rewards = all_rewards[:third]
        mid_rewards = all_rewards[third:2*third]
        late_rewards = all_rewards[2*third:]
    else:
        early_rewards = all_rewards
        mid_rewards = all_rewards
        late_rewards = all_rewards
    
    log = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model': 'Offline CQL-DDQN',
        'training_summary': {
            'total_episodes': len(episode_rewards),
            'training_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        },
        'config': {
            'num_episodes': config.NUM_EPISODES,
            'batch_size': config.BATCH_SIZE,
            'learning_rate': config.LEARNING_RATE,
            'gamma': config.GAMMA,
            'epsilon_start': config.EPSILON_START,
            'epsilon_end': config.EPSILON_END,
            'epsilon_decay': config.EPSILON_DECAY,
            'target_update_freq': config.TARGET_UPDATE_FREQ,
            'replay_buffer_size': config.REPLAY_BUFFER_SIZE,
            'min_replay_size': config.MIN_REPLAY_SIZE,
            'state_dim': state_dim,
            'num_actions': config.NUM_ACTIONS,
            'hidden_dim': config.HIDDEN_DIM,
            'num_layers': config.NUM_LAYERS,
            'dropout_rate': config.DROPOUT_RATE,
            'device': str(config.DEVICE),
            'seed': config.SEED,
        },
        'reward_config': {
            'reward_egfr_weight': config.REWARD_EGFR_WEIGHT,
            'reward_creatinine_weight': config.REWARD_CREATININE_WEIGHT,
            'reward_proteinuria_weight': config.REWARD_PROTEINURIA_WEIGHT,
            'reward_safety_weight': config.REWARD_SAFETY_WEIGHT,
            'reward_stability_weight': config.REWARD_STABILITY_WEIGHT,
            'reward_baseline': config.REWARD_BASELINE,
            'reward_max': config.REWARD_MAX,
            'reward_min': config.REWARD_MIN,
            'egfr_improvement_max_relative': config.EGFR_IMPROVEMENT_MAX_RELATIVE,
            'egfr_improvement_max_absolute': config.EGFR_IMPROVEMENT_MAX_ABSOLUTE,
        },
        'data_info': {
            'total_records': len(df),
            'total_patients': int(df['pid'].nunique()),
            'features_count': features_count,
            'state_dim': state_dim,
            'avg_visits_per_patient': float(len(df) / df['pid'].nunique()),
        },
        'training_stats': {
            'overall': {
                'mean_reward': float(np.mean(all_rewards)),
                'std_reward': float(np.std(all_rewards)),
                'min_reward': float(np.min(all_rewards)),
                'max_reward': float(np.max(all_rewards)),
                'median_reward': float(np.median(all_rewards)),
            },
            'early_stage': {
                'mean_reward': float(np.mean(early_rewards)),
                'std_reward': float(np.std(early_rewards)),
            },
            'mid_stage': {
                'mean_reward': float(np.mean(mid_rewards)),
                'std_reward': float(np.std(mid_rewards)),
            },
            'late_stage': {
                'mean_reward': float(np.mean(late_rewards)),
                'std_reward': float(np.std(late_rewards)),
            },
            'final_100_episodes': {
                'mean_reward': float(np.mean(all_rewards[-100:])) if len(all_rewards) >= 100 else float(np.mean(all_rewards)),
                'std_reward': float(np.std(all_rewards[-100:])) if len(all_rewards) >= 100 else float(np.std(all_rewards)),
            },
        },
        'loss_stats': {
            'overall': {
                'mean_loss': float(np.mean(all_losses)) if len(all_losses) > 0 else 0.0,
                'std_loss': float(np.std(all_losses)) if len(all_losses) > 0 else 0.0,
                'min_loss': float(np.min(all_losses)) if len(all_losses) > 0 else 0.0,
                'max_loss': float(np.max(all_losses)) if len(all_losses) > 0 else 0.0,
            },
            'final_100_episodes': {
                'mean_loss': float(np.mean(all_losses[-100:])) if len(all_losses) >= 100 and len(all_losses) > 0 else (float(np.mean(all_losses)) if len(all_losses) > 0 else 0.0),
            },
        },
        'evaluation_results': eval_results,
        'improvement_analysis': {
            'reward_improvement': float(np.mean(late_rewards) - np.mean(early_rewards)) if len(early_rewards) > 0 and len(late_rewards) > 0 else 0.0,
            'convergence': 'stable' if abs(np.mean(late_rewards) - np.mean(mid_rewards)) < 0.1 else 'improving',
        },
    }
    
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(log, f, indent=2, ensure_ascii=False)
    print(f"Saved training log to: {log_path}")


def save_training_details(episode_rewards, episode_losses, episode_epsilons, episode_steps_list,
                         save_path=None):
    """Save per-step training metrics to CSV."""
    if save_path is None:
        save_path = TrainingOutputPaths.get_training_details_path()
    save_path = ensure_dir(save_path)
    max_len = max(
        len(episode_rewards),
        len(episode_losses) if episode_losses else 0,
        len(episode_epsilons) if episode_epsilons else 0,
        len(episode_steps_list) if episode_steps_list else 0,
    )
    
    data = {
        'episode': list(range(1, max_len + 1)),
        'reward': list(episode_rewards) + [np.nan] * (max_len - len(episode_rewards)),
    }
    
    if episode_losses:
        data['loss'] = list(episode_losses) + [np.nan] * (max_len - len(episode_losses))
    else:
        data['loss'] = [np.nan] * max_len
    
    if episode_epsilons:
        data['epsilon'] = list(episode_epsilons) + [np.nan] * (max_len - len(episode_epsilons))
    else:
        data['epsilon'] = [np.nan] * max_len

    if episode_steps_list:
        steps_filled = list(episode_steps_list) + [np.nan] * (max_len - len(episode_steps_list))
        data['steps'] = steps_filled
        cumulative_steps = []
        total = 0
        for s in steps_filled:
            if pd.isna(s):
                cumulative_steps.append(np.nan)
            else:
                total += int(s)
                cumulative_steps.append(total)
        data['cumulative_steps'] = cumulative_steps
    else:
        data['steps'] = [np.nan] * max_len
        data['cumulative_steps'] = [np.nan] * max_len
    
    if len(episode_rewards) >= 10:
        data['reward_ma10'] = pd.Series(episode_rewards).rolling(window=10, min_periods=1).mean().tolist() + [np.nan] * (max_len - len(episode_rewards))
        data['reward_ma100'] = pd.Series(episode_rewards).rolling(window=100, min_periods=1).mean().tolist() + [np.nan] * (max_len - len(episode_rewards))
    else:
        data['reward_ma10'] = [np.nan] * max_len
        data['reward_ma100'] = [np.nan] * max_len
    
    df_details = pd.DataFrame(data)
    df_details.to_csv(save_path, index=False, encoding='utf-8-sig')
    print(f"Saved training details to: {save_path}")


def plot_kfold_training_curves(fold_curves: dict, save_path=None):
    """Plot combined five-fold training convergence curves."""
    if save_path is None:
        save_path = os.path.join(BasePaths.get_training_dir(), 'training_curves_5fold.png')
    save_path = ensure_dir(save_path)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2']
    for idx, fold_idx in enumerate(sorted(fold_curves.keys())):
        c = colors[idx % len(colors)]
        rewards, losses = fold_curves[fold_idx]
        if len(rewards) > 0:
            ma_r = pd.Series(rewards).rolling(window=min(100, len(rewards)), min_periods=1).mean()
            axes[0].plot(ma_r, color=c, linewidth=1.8, alpha=0.9, label=f'Fold {fold_idx}')
        if len(losses) > 0:
            ma_l = pd.Series(losses).rolling(window=min(100, len(losses)), min_periods=1).mean()
            axes[1].plot(ma_l, color=c, linewidth=1.8, alpha=0.9, label=f'Fold {fold_idx}')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Reward (MA-100)')
    axes[0].set_title('5-Fold Training Rewards (Moving Average)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Huber Loss (MA-100)')
    axes[1].set_title('5-Fold Training Loss (Moving Average)')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved 5-fold combined training curves to: {save_path}")
    plt.close()


def run_kfold_cv(k_splits: int = 5, num_episodes: int = None, eval_episodes: int = 2000,
                 only_folds=None):
    if num_episodes is None:
        num_episodes = Config.NUM_EPISODES
    print("=" * 60)
    print(f"Running {k_splits}-fold patient-grouped cross-validation (fold-isolated preprocessing & checkpoints)")
    print("=" * 60)
    init_directories()
    preprocessor = CKDDataPreprocessor()
    processed_data_path = DataPaths.get_processed_data_path()
    features_file = DataPaths.get_features_list_path()
    bert_path = DataPaths.get_bert_embeddings_path()
    if os.path.exists(processed_data_path) and os.path.exists(features_file):
        df = pd.read_csv(processed_data_path)
        with open(features_file, 'r', encoding='utf-8') as f:
            features_data = json.load(f)
            features_list = features_data.get('features', [])
    else:
        raw_data_path = DataPaths.get_raw_data_path()
        df = preprocessor.load_data(raw_data_path)
        df, features_list = preprocessor.process_pipeline_single(df, save_bert_path=bert_path)
        processed_data_path = ensure_dir(processed_data_path)
        df.to_csv(processed_data_path, index=False)
        features_file = ensure_dir(features_file)
        with open(features_file, 'w', encoding='utf-8') as f:
            json.dump({'features': features_list, 'feature_count': len(features_list)}, f, indent=2, ensure_ascii=False)

    bert_embeddings = np.load(bert_path) if os.path.exists(bert_path) else None
    if bert_embeddings is not None:
        print(f"Loaded frozen BERT embeddings: {bert_embeddings.shape} (PCA fitted separately per fold)")
    else:
        print("Notice: claim_bert_raw768.npy not found; skipping fold-isolated BERT PCA.")

    patient_ids = df['pid'].unique()
    gkf = GroupKFold(n_splits=k_splits)
    X = np.zeros(len(patient_ids))

    # Save patient-level fold assignment table for out-of-fold evaluation alignment
    splits = list(gkf.split(X, groups=patient_ids))
    assign_rows = []
    for f_idx, (_, va_idx) in enumerate(splits, start=1):
        for pid in patient_ids[va_idx]:
            assign_rows.append({'pid': pid, 'fold': f_idx})
    assign_path = ensure_dir(TrainingOutputPaths.get_fold_assignments_path())
    tmp_assign_path = f"{assign_path}.tmp.{os.getpid()}"
    pd.DataFrame(assign_rows).to_csv(tmp_assign_path, index=False)
    os.replace(tmp_assign_path, assign_path)
    print(f"Saved patient-level fold assignments to: {assign_path}")

    target_folds = set(range(1, k_splits + 1)) if not only_folds else set(int(x) for x in only_folds)
    fold_curves = {}
    for fold_index, (train_idx, val_idx) in enumerate(splits, start=1):
        if fold_index not in target_folds:
            continue
        set_seed(Config.SEED + fold_index)
        train_pids = set(patient_ids[train_idx])
        val_pids = set(patient_ids[val_idx])
        assert len(train_pids & val_pids) == 0, f"Patient overlap detected in fold {fold_index}!"
        train_df_raw = df[df['pid'].isin(train_pids)].copy()
        val_df_raw = df[df['pid'].isin(val_pids)].copy()

        # Fit median imputation, Z-score scaling, and 64-D BERT PCA strictly on the training fold
        fold_proc = FoldFeatureProcessor(bert_pca_dim=64, random_state=Config.SEED + fold_index)
        train_df = fold_proc.fit_transform(train_df_raw, bert_embeddings=bert_embeddings)
        val_df = fold_proc.transform(val_df_raw, bert_embeddings=bert_embeddings)
        proc_path = ensure_dir(ModelPaths.get_fold_preprocessor_path(fold_index))
        fold_proc.save(proc_path)

        print(f"Fold {fold_index}/{k_splits} | Train patients: {len(train_pids)} | Val patients: {len(val_pids)} | Preprocessor: {proc_path}")
        env_train = CKDPatientEnv(train_df, features_list)
        Config.STATE_DIM = env_train.state_dim
        agent = DQNAgent(env_train.state_dim, Config.NUM_ACTIONS)
        episode_rewards, episode_losses, episode_epsilons, episode_steps_list = train_dqn(env_train, agent, num_episodes)
        env_val = CKDPatientEnv(val_df, features_list)
        eval_res = evaluate_agent(env_val, agent, normalize_by_steps=True, once_per_patient=True)

        model_path = ensure_dir(ModelPaths.get_fold_model_path(fold_index))
        agent.save(model_path)
        print(f"Saved fold {fold_index} checkpoint to: {model_path} | Val Q advantage: {eval_res['q_advantage']:+.4f} | Concordance: {eval_res['policy_concordance_pct']:.2f}%")
        plot_training_curves(episode_rewards, episode_losses,
                             save_path=TrainingOutputPaths.get_fold_training_curves_path(fold_index))
        save_training_details(episode_rewards, episode_losses, episode_epsilons, episode_steps_list,
                              save_path=TrainingOutputPaths.get_fold_training_details_path(fold_index))
        fold_curves[fold_index] = (episode_rewards, episode_losses)

        fold_summary = {
            'fold': fold_index,
            'seed': int(Config.SEED + fold_index),
            'model_path': model_path,
            'preprocessor_path': proc_path,
            'state_dim': int(env_train.state_dim),
            'train_patients': int(len(train_pids)),
            'val_patients': int(len(val_pids)),
            'mean_reward': float(eval_res['mean_reward']),
            'std_reward': float(eval_res['std_reward']),
            'min_reward': float(eval_res['min_reward']),
            'max_reward': float(eval_res['max_reward']),
            'mean_episode_length': float(eval_res.get('mean_episode_length') or 0.0),
            'val_mean_predicted_q': float(eval_res.get('mean_predicted_q', 0.0)),
            'val_mean_physician_q': float(eval_res.get('mean_physician_q', 0.0)),
            'val_q_advantage': float(eval_res.get('q_advantage', 0.0)),
            'val_policy_concordance_pct': float(eval_res.get('policy_concordance_pct', 0.0)),
            'final_100_train_mean_q': float(np.nanmean(episode_rewards[-100:])) if len(episode_rewards) >= 100 else float(np.nanmean(episode_rewards)),
            'total_steps': int(sum(episode_steps_list)),
            'gradient_steps': int(agent.step_count),
        }
        fold_json = ensure_dir(os.path.join(BasePaths.get_training_dir(), f'training_fold_{fold_index}_summary.json'))
        with open(fold_json, 'w', encoding='utf-8') as f:
            json.dump(fold_summary, f, indent=2, ensure_ascii=False)

    # Aggregate completed fold summaries
    fold_results = []
    all_curves = {}
    for f_idx in range(1, k_splits + 1):
        f_json = os.path.join(BasePaths.get_training_dir(), f'training_fold_{f_idx}_summary.json')
        if os.path.exists(f_json):
            with open(f_json, 'r', encoding='utf-8') as f:
                fold_results.append(json.load(f))
        f_csv = TrainingOutputPaths.get_fold_training_details_path(f_idx)
        if os.path.exists(f_csv):
            d_f = pd.read_csv(f_csv)
            all_curves[f_idx] = (d_f['reward'].dropna().tolist(), d_f['loss'].dropna().tolist())

    if len(all_curves) >= 1:
        plot_kfold_training_curves(all_curves)

    if len(fold_results) > 0:
        agg = {
            'k_splits': k_splits,
            'fold_count': len(fold_results),
            'mean_of_means': float(np.mean([fr['mean_reward'] for fr in fold_results])),
            'std_of_means': float(np.std([fr['mean_reward'] for fr in fold_results], ddof=1)) if len(fold_results) > 1 else 0.0,
            'mean_std': float(np.mean([fr['std_reward'] for fr in fold_results])),
            'min_mean_reward': float(np.min([fr['mean_reward'] for fr in fold_results])),
            'max_mean_reward': float(np.max([fr['mean_reward'] for fr in fold_results])),
        }
        out_path = os.path.join(BasePaths.get_training_dir(), 'training_kfold.json')
        out_path = ensure_dir(out_path)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump({'summary': agg, 'folds': fold_results}, f, indent=2, ensure_ascii=False)
        print(f"Saved cross-validation summary to: {out_path}")


def main():
    """Single-split training workflow."""
    print("=" * 60)
    print("CKD Offline CQL-DDQN Training Pipeline")
    print("=" * 60)

    init_directories()
    print("\n[1/5] Data preprocessing...")
    preprocessor = CKDDataPreprocessor()
    processed_data_path = DataPaths.get_processed_data_path()
    features_file = DataPaths.get_features_list_path()

    if os.path.exists(processed_data_path) and os.path.exists(features_file):
        print(f"Using preprocessed dataset: {processed_data_path}")
        df = pd.read_csv(processed_data_path)
        with open(features_file, 'r', encoding='utf-8') as f:
            features_list = json.load(f).get('features', [])
    else:
        raw_data_path = DataPaths.get_raw_data_path()
        print(f"Running causal preprocessing on: {raw_data_path}")
        df = preprocessor.load_data(raw_data_path)
        df, features_list = preprocessor.process_pipeline_single(df)
        processed_data_path = ensure_dir(processed_data_path)
        df.to_csv(processed_data_path, index=False)
        features_file = ensure_dir(features_file)
        with open(features_file, 'w', encoding='utf-8') as f:
            json.dump({'features': features_list, 'feature_count': len(features_list)}, f, indent=2, ensure_ascii=False)

    print(f"Dataset shape: {df.shape} | Patients: {df['pid'].nunique()} | Features: {len(features_list)}")
    print("\n[2/5] Building longitudinal CKD environment...")
    env = CKDPatientEnv(df, features_list)
    Config.STATE_DIM = env.state_dim
    print(f"State dimension: {Config.STATE_DIM}")

    print("\n[3/5] Initializing CQL-DDQN agent...")
    agent = DQNAgent(Config.STATE_DIM, Config.NUM_ACTIONS)
    print(f"Trainable parameters: {sum(p.numel() for p in agent.q_network.parameters()):,}")

    print("\n[4/5] Running offline training...")
    episode_rewards, episode_losses, episode_epsilons, episode_steps_list = train_dqn(env, agent, Config.NUM_EPISODES)

    print("\n[5/5] Saving checkpoint and evaluation metrics...")
    model_path = ensure_dir(ModelPaths.get_trained_model_path())
    agent.save(model_path)
    eval_results = evaluate_agent(env, agent, num_episodes=10000, normalize_by_steps=True)
    for key, value in eval_results.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, (int, float)) else f"  {key}: {value}")

    plot_training_curves(episode_rewards, episode_losses)
    save_training_log(Config, episode_rewards, episode_losses, eval_results, Config.STATE_DIM, len(features_list), df)
    save_training_details(episode_rewards, episode_losses, episode_epsilons, episode_steps_list)
    print(f"Training completed. Checkpoint saved to: {model_path}")


if __name__ == "__main__":
    set_seed(Config.SEED)
    parser = argparse.ArgumentParser()
    parser.add_argument('--kfold', type=int, default=5)
    parser.add_argument('--episodes', type=int, default=10000)
    parser.add_argument('--eval_episodes', type=int, default=2000)
    parser.add_argument('--folds', type=str, default=None, help='Comma-separated fold indices to run (e.g. 1,2,3)')
    parser.add_argument('--skip_eval', action='store_true', help='Skip post-training evaluation')
    parser.add_argument('--project_root', type=str, default=None, help='Override BasePaths.PROJECT_ROOT')
    parser.add_argument('--cql_alpha', type=float, default=None, help='Override Config.CQL_ALPHA')
    parser.add_argument('--action_sampling_power', type=float, default=None, help='Override Config.ACTION_SAMPLING_POWER')
    parser.add_argument('--gamma', type=float, default=None, help='Override Config.GAMMA')
    parser.add_argument('--reward_death_penalty', type=float, default=None, help='Override Config.REWARD_DEATH_PENALTY')
    parser.add_argument('--reward_incident_kf_penalty', type=float, default=None, help='Override Config.REWARD_INCIDENT_KF_PENALTY')
    parser.add_argument('--reward_incident_cvd_penalty', type=float, default=None, help='Override Config.REWARD_INCIDENT_CVD_PENALTY')
    parser.add_argument('--reward_min', type=float, default=None, help='Override Config.REWARD_MIN')
    parser.add_argument('--target_q_min', type=float, default=None, help='Override Config.TARGET_Q_MIN')
    parser.add_argument('--reward_egfr_stage34_stable_bonus', type=float, default=None, help='Override Config.REWARD_EGFR_STAGE34_STABLE_BONUS')
    parser.add_argument('--reward_ualb_maintain_weight', type=float, default=None, help='Override Config.REWARD_UALB_MAINTAIN_WEIGHT')
    args = parser.parse_args()
    if args.project_root:
        BasePaths.PROJECT_ROOT = args.project_root
    override_map = {
        'CQL_ALPHA': args.cql_alpha,
        'ACTION_SAMPLING_POWER': args.action_sampling_power,
        'GAMMA': args.gamma,
        'REWARD_DEATH_PENALTY': args.reward_death_penalty,
        'REWARD_INCIDENT_KF_PENALTY': args.reward_incident_kf_penalty,
        'REWARD_INCIDENT_CVD_PENALTY': args.reward_incident_cvd_penalty,
        'REWARD_MIN': args.reward_min,
        'TARGET_Q_MIN': args.target_q_min,
        'REWARD_EGFR_STAGE34_STABLE_BONUS': args.reward_egfr_stage34_stable_bonus,
        'REWARD_UALB_MAINTAIN_WEIGHT': args.reward_ualb_maintain_weight,
    }
    applied_overrides = {}
    for attr, val in override_map.items():
        if val is not None:
            setattr(Config, attr, val)
            applied_overrides[attr] = val
    if applied_overrides:
        print(f"Applied configuration overrides: {applied_overrides}")
    only_folds = [int(x.strip()) for x in args.folds.split(',') if x.strip()] if args.folds else None
    try:
        if args.kfold and args.kfold >= 2:
            run_kfold_cv(k_splits=args.kfold, num_episodes=args.episodes,
                         eval_episodes=args.eval_episodes, only_folds=only_folds)
            if not args.skip_eval and not only_folds:
                eva(kfold=args.kfold, full_eval=True)
        else:
            main()
            if not args.skip_eval:
                eva()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
