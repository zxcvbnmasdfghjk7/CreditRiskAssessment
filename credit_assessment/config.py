from pathlib import Path

# Project Root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data Directories
DATA_DIR = PROJECT_ROOT / "data"

REPORT_DIR = PROJECT_ROOT / "reports"

FIG_DIR = REPORT_DIR / "figures"

def get_raw_dataset():
    return (DATA_DIR / "raw" / "raw_dataset.arff")