"""Konfigurasi bersama untuk seluruh script training, evaluasi, dan aplikasi web."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"

RAW_DATA = DATA_DIR / "creditcard.csv.gz"
SAMPLE_DATA = DATA_DIR / "sample_transactions.csv"

FFNN_PATH = MODEL_DIR / "ffnn_model.keras"
XGB_PATH = MODEL_DIR / "xgboost_model.json"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
META_PATH = MODEL_DIR / "model_meta.json"
METRICS_PATH = REPORT_DIR / "metrics.json"

TARGET = "Class"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

for d in (MODEL_DIR, REPORT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)
