"""Central configuration for traditional ML modeling."""

from pathlib import Path


SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DATA_DIR = DATA_DIR / "synthetic"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures" / "ml"
RESULTS_DIR = REPORT_DIR / "results"
NOTEBOOK_DIR = PROJECT_ROOT / "notebooks"

ACCOUNTS_PATH = SYNTHETIC_DATA_DIR / "accounts.csv"
DEVICES_PATH = SYNTHETIC_DATA_DIR / "devices.csv"
NETWORKS_PATH = SYNTHETIC_DATA_DIR / "networks.csv"
RELATIONSHIPS_PATH = SYNTHETIC_DATA_DIR / "relationships.csv"
GROUND_TRUTH_PATH = SYNTHETIC_DATA_DIR / "ground_truth.csv"

FEATURES_SET_A_PATH = PROCESSED_DATA_DIR / "features_setA.csv"
FEATURES_SET_B_PATH = PROCESSED_DATA_DIR / "features_setB.csv"
SPLITS_PATH = PROCESSED_DATA_DIR / "splits.csv"
METRICS_PATH = RESULTS_DIR / "traditional_ml_metrics.csv"
DECISION_TREE_MODEL_PATH = MODEL_DIR / "decision_tree.pkl"
XGBOOST_MODEL_PATH = MODEL_DIR / "xgboost.json"

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15
INCLUDE_OUTCOME_COLUMNS = False

FORBIDDEN_FEATURE_COLUMNS = {
    "true_label",
    "abuse_label",
    "true_user_id",
    "abuse_group_id",
    "account_id",
    "device_id",
    "network_id",
    "email_address",
    "ip_address",
}

for directory in (
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    REPORT_DIR,
    FIGURE_DIR,
    RESULTS_DIR,
    NOTEBOOK_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
