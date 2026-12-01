from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "customer_churn.csv"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
RANDOM_STATE = 42
TARGET = "churn"
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20  # fraction of the remaining training pool
