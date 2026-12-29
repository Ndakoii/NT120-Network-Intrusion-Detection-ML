"""Cấu hình dùng chung cho toàn bộ pipeline (khớp với notebook)."""
from pathlib import Path

SEED = 42

# Đường dẫn mặc định tính theo gốc repo
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "MachineLearningCSV"
RESULTS_DIR = PROJECT_ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Đọc dữ liệu
CHUNK_SIZE = 100_000
MAX_ROWS_PER_CLASS = None  # None: giữ toàn bộ flow; đặt số nguyên để giới hạn mỗi nhóm

# Chia tập: 70% train / 15% validation / 15% test
TEST_VAL_SIZE = 0.30
VAL_TEST_RATIO = 0.50
MIN_SAMPLES_PER_CLASS = 7

CLASS_NAMES = [
    "BENIGN",
    "DoS/DDoS",
    "Brute Force",
    "Web Attack",
    "Infiltration",
    "Other Attack",
]

# Cột định danh / metadata bị loại khỏi đầu vào mô hình
METADATA_COLUMNS = {
    "flow id", "source ip", "src ip", "destination ip", "dst ip",
    "timestamp", "flow start", "flow start time", "simillarhttp",
    "similarhttp", "source port",
}
