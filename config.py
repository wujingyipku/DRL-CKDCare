"""
Unified directory and artifact path configuration for CKD offline CQL-DDQN.
"""

import os


class BasePaths:
    """Base directory path configuration."""
    PROJECT_ROOT = os.environ.get('CKD_PROJECT_ROOT', '.')

    DATA_DIR = 'data'
    MODEL_DIR = 'models'
    OUTPUT_DIR = 'output'
    TRAINING_DIR = 'training'
    EVALUATION_DIR = 'evaluation'
    PROCESSED_DIR = 'processed'

    @classmethod
    def get_project_root(cls):
        """Return absolute path of the project root."""
        if cls.PROJECT_ROOT is None or cls.PROJECT_ROOT == '':
            return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if os.path.isabs(cls.PROJECT_ROOT):
            return cls.PROJECT_ROOT
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), cls.PROJECT_ROOT)

    @classmethod
    def get_data_dir(cls):
        """Return input data directory (defaults to <PROJECT_ROOT>/data, override via CKD_DATA_DIR)."""
        env_dir = os.environ.get('CKD_DATA_DIR')
        if env_dir:
            return get_absolute_path(env_dir)
        return os.path.join(cls.get_project_root(), cls.DATA_DIR)

    @classmethod
    def get_model_dir(cls):
        return os.path.join(cls.get_project_root(), cls.MODEL_DIR)

    @classmethod
    def get_output_dir(cls):
        return os.path.join(cls.get_project_root(), cls.OUTPUT_DIR)

    @classmethod
    def get_training_dir(cls):
        return os.path.join(cls.get_output_dir(), cls.TRAINING_DIR)

    @classmethod
    def get_evaluation_dir(cls):
        return os.path.join(cls.get_output_dir(), cls.EVALUATION_DIR)

    @classmethod
    def get_processed_dir(cls):
        return os.path.join(cls.get_output_dir(), cls.PROCESSED_DIR)


class DataPaths:
    """Input and preprocessed data path definitions."""
    RAW_DATA = 'data.csv'
    PROCESSED_DATA = 'ckd_drl_processed.csv'
    FEATURES_LIST = 'features_list.json'
    BERT_EMBEDDINGS = 'claim_bert_raw768.npy'

    @classmethod
    def get_raw_data_path(cls):
        return os.path.join(BasePaths.get_data_dir(), cls.RAW_DATA)

    @classmethod
    def get_processed_data_path(cls):
        return os.path.join(BasePaths.get_processed_dir(), cls.PROCESSED_DATA)

    @classmethod
    def get_features_list_path(cls):
        return os.path.join(BasePaths.get_processed_dir(), cls.FEATURES_LIST)

    @classmethod
    def get_bert_embeddings_path(cls):
        return os.path.join(BasePaths.get_processed_dir(), cls.BERT_EMBEDDINGS)


class ModelPaths:
    """Checkpoint, fold-isolated preprocessor, and frozen BERT model paths."""
    TRAINED_MODEL = 'ckd_dqn_model.pth'
    BERT_MODEL = os.environ.get('CKD_BERT_MODEL', 'bert-base-chinese')

    @classmethod
    def get_trained_model_path(cls):
        return os.path.join(BasePaths.get_model_dir(), cls.TRAINED_MODEL)

    @classmethod
    def get_fold_model_path(cls, fold_index: int):
        return os.path.join(BasePaths.get_model_dir(), f'fold_{int(fold_index)}', cls.TRAINED_MODEL)

    @classmethod
    def get_fold_preprocessor_path(cls, fold_index: int):
        return os.path.join(BasePaths.get_model_dir(), f'fold_{int(fold_index)}', 'fold_preprocessor.pkl')

    @classmethod
    def get_bert_model_path(cls):
        return cls.BERT_MODEL


class TrainingOutputPaths:
    """Training artifact output paths."""
    TRAINING_CURVES = 'training_curves.png'
    TRAINING_LOG = 'training_log.json'
    TRAINING_DETAILS = 'training_details.csv'

    @classmethod
    def get_training_curves_path(cls):
        return os.path.join(BasePaths.get_training_dir(), cls.TRAINING_CURVES)

    @classmethod
    def get_training_log_path(cls):
        return os.path.join(BasePaths.get_training_dir(), cls.TRAINING_LOG)

    @classmethod
    def get_training_details_path(cls):
        return os.path.join(BasePaths.get_training_dir(), cls.TRAINING_DETAILS)

    @classmethod
    def get_fold_training_curves_path(cls, fold_index: int):
        return os.path.join(BasePaths.get_training_dir(), f'training_curves_fold{int(fold_index)}.png')

    @classmethod
    def get_fold_training_details_path(cls, fold_index: int):
        return os.path.join(BasePaths.get_training_dir(), f'training_details_fold{int(fold_index)}.csv')

    @classmethod
    def get_fold_assignments_path(cls):
        return os.path.join(BasePaths.get_training_dir(), 'fold_assignments.csv')


class EvaluationOutputPaths:
    """Out-of-fold evaluation artifact output paths."""
    TREATMENT_POLICY_HEATMAPS = 'treatment_policy_heatmaps.png'
    TREATMENT_POLICY_BY_STAGE_HEATMAPS = 'treatment_policy_by_stage_heatmaps.png'
    TREATMENT_POLICY_BASELINE_HEATMAPS = 'treatment_policy_baseline_heatmaps.png'
    EGFR_GOAL_TABLE = 'egfr_goal_table.png'
    CONCORDANCE_RELATIONSHIP = 'concordance_relationship.png'
    CONCORDANCE_RELATIONSHIP_MORTALITY = 'concordance_relationship_mortality.png'
    POLICY_ANALYSIS = 'policy_analysis.csv'
    EGFR_GOAL_RESULTS = 'egfr_goal_results.csv'
    EGFR_AVERAGE_RESULTS = 'egfr_average_levels_by_concordance.csv'

    @classmethod
    def get_treatment_policy_heatmaps_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.TREATMENT_POLICY_HEATMAPS)

    @classmethod
    def get_treatment_policy_by_stage_heatmaps_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.TREATMENT_POLICY_BY_STAGE_HEATMAPS)

    @classmethod
    def get_treatment_policy_baseline_heatmaps_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.TREATMENT_POLICY_BASELINE_HEATMAPS)

    @classmethod
    def get_egfr_goal_table_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.EGFR_GOAL_TABLE)

    @classmethod
    def get_concordance_relationship_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.CONCORDANCE_RELATIONSHIP)

    @classmethod
    def get_concordance_relationship_mortality_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.CONCORDANCE_RELATIONSHIP_MORTALITY)

    @classmethod
    def get_policy_analysis_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.POLICY_ANALYSIS)

    @classmethod
    def get_egfr_goal_results_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.EGFR_GOAL_RESULTS)

    @classmethod
    def get_egfr_average_results_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), cls.EGFR_AVERAGE_RESULTS)

    @classmethod
    def get_cdk_guideline_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), 'cdk_guideline')

    @classmethod
    def get_medication_concordance_path(cls):
        return os.path.join(BasePaths.get_evaluation_dir(), 'guideline_medication_use_by_concordance.png')


class DataProcessingOutputPaths:
    """Preprocessed artifact output paths."""
    PROCESSED_DATA_OUTPUT = 'ckd_drl_processed.csv'
    FEATURES_LIST_OUTPUT = 'features_list.json'

    @classmethod
    def get_processed_data_output_path(cls):
        return os.path.join(BasePaths.get_processed_dir(), cls.PROCESSED_DATA_OUTPUT)

    @classmethod
    def get_features_list_output_path(cls):
        return os.path.join(BasePaths.get_processed_dir(), cls.FEATURES_LIST_OUTPUT)


def ensure_dir(filepath: str):
    """Ensure parent directory exists and return filepath."""
    dirpath = os.path.dirname(filepath)
    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath, exist_ok=True)
    return filepath


def get_absolute_path(relative_path: str, base_dir: str = None) -> str:
    """Resolve relative_path against base_dir."""
    if base_dir is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
    if os.path.isabs(relative_path):
        return relative_path
    return os.path.join(base_dir, relative_path)


def init_directories():
    """Initialize project subdirectories if absent."""
    directories = [
        BasePaths.get_data_dir(),
        BasePaths.get_model_dir(),
        BasePaths.get_output_dir(),
        BasePaths.get_training_dir(),
        BasePaths.get_evaluation_dir(),
        BasePaths.get_processed_dir(),
    ]
    for directory in directories:
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
            print(f"Created directory: {directory}")

