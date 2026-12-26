"""Project configuration, business KPIs, cost matrix, and country metadata."""

import os
from dataclasses import dataclass
from typing import Dict, Tuple

RANDOM_SEED: int = 42

# Environment-driven settings (defaults work on a local machine, CPU only).
# On Kaggle set: FRAUD_OUT_ROOT=/kaggle/working, XGB_DEVICE=cuda,
# RAW_DATA_PATH=/kaggle/input/datasets/rupakroy/online-payments-fraud-detection-dataset/PS_20174392719_1491204439457_log.csv
OUT_ROOT: str = os.environ.get("FRAUD_OUT_ROOT", ".")
DATA_VERSION: str = os.environ.get("DATA_VERSION", "v1")
XGB_DEVICE: str = os.environ.get("XGB_DEVICE", "cpu")
RAW_DATA_PATH: str = os.environ.get(
    "RAW_DATA_PATH", "data/raw/PS_20174392719_1491204439457_log.csv"
)

# v1 keeps the current folders; v2+ go in a subfolder (data/processed/v2/)
_V: str = "" if DATA_VERSION == "v1" else f"/{DATA_VERSION}"

ENRICHED_DATA_PATH: str = f"{OUT_ROOT}/data/synthetic{_V}/paysim_enriched.parquet"
SYNTHETIC_SUMMARY_PATH: str = f"{OUT_ROOT}/reports/synthetic_generation_summary.json"
EDA_SUMMARY_PATH: str = f"{OUT_ROOT}/reports/eda_summary.json"
EDA_REPORT_PATH: str = f"{OUT_ROOT}/docs/eda_report.md"
EDA_FIGURES_DIR: str = f"{OUT_ROOT}/reports/figures"
DATA_DICTIONARY_MD_PATH: str = f"{OUT_ROOT}/docs/data_dictionary.md"
DATA_DICTIONARY_XLSX_PATH: str = f"{OUT_ROOT}/docs/data_dictionary.xlsx"

DATA_QUALITY_PATH: str = f"{OUT_ROOT}/reports/data_quality.json"
AUDIT_LOG_PATH: str = f"{OUT_ROOT}/reports/audit_log.csv"
DATA_QUALITY_REPORT_PATH: str = f"{OUT_ROOT}/docs/data_quality_report.md"

# Module 3–5 Option B Two-Regime Chronological Split boundaries (from EDA Stage 7)
TRAIN_MAX_STEP: int = 280
VAL_MAX_STEP: int = 340
TEST_IN_REGIME_MAX_STEP: int = 400
SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test_in_regime", "oot_drift_stream")

# Module 3–5 Directories & Artifact/Report Paths
PROCESSED_DATA_DIR: str = f"{OUT_ROOT}/data/processed{_V}"
ARTIFACTS_DIR: str = f"{OUT_ROOT}/artifacts"
PREDS_DIR: str = f"{OUT_ROOT}/artifacts/preds"

CLEANING_SUMMARY_PATH: str = f"{OUT_ROOT}/reports/cleaning_summary.json"
CLEANING_REPORT_PATH: str = f"{OUT_ROOT}/docs/cleaning_report.md"

FEATURE_SUMMARY_PATH: str = f"{OUT_ROOT}/reports/feature_imbalance_summary.json"
FEATURE_REPORT_PATH: str = f"{OUT_ROOT}/docs/feature_engineering_report.md"

DL_HISTORY_PATH: str = f"{OUT_ROOT}/reports/dl_training_history.json"
MODELING_SUMMARY_PATH: str = f"{OUT_ROOT}/reports/modeling_summary.json"
MODELING_REPORT_PATH: str = f"{OUT_ROOT}/docs/modeling_report.md"


@dataclass(frozen=True)
class BusinessCostConfig:
    """Cost matrix & operational constraints for E-Commerce Payment Risk."""

    chargeback_fee_usd: float = 25.0
    manual_review_cost_usd: float = 4.0
    false_decline_friction_cost_usd: float = 15.0
    target_max_fpr: float = 0.01
    max_review_rate: float = 0.05


COST_CONFIG = BusinessCostConfig()


@dataclass(frozen=True)
class OpsConfig:
    """Team assumptions for the PaySim analyst queue simulation."""

    cases_per_analyst_hour: int = 10
    analyst_hour_cost_usd: float = 25.0
    analyst_catch_rate: float = 0.9
    sla_hours: int = 4
    otp_fraud_stop_rate: float = 0.7
    otp_friction_usd: float = 1.0
    # Share of the frauds an analyst misses that an extra OTP still stops. Half the
    # stand-alone rate, because fraud that fools an analyst may also pass an OTP.
    otp_after_review_stop_rate: float = 0.35


# E-commerce country lookup: ISO-2 -> (country_name, market_weight, lat, lon)
COUNTRY_METADATA: Dict[str, Tuple[str, float, float, float]] = {
    "US": ("United States", 0.30, 39.8283, -98.5795),
    "GB": ("United Kingdom", 0.11, 55.3781, -3.4360),
    "DE": ("Germany", 0.08, 51.1657, 10.4515),
    "FR": ("France", 0.06, 46.2276, 2.2137),
    "CA": ("Canada", 0.06, 56.1304, -106.3468),
    "AU": ("Australia", 0.05, -25.2744, 133.7751),
    "VN": ("Vietnam", 0.06, 14.0583, 108.2772),
    "SG": ("Singapore", 0.04, 1.3521, 103.8198),
    "JP": ("Japan", 0.05, 36.2048, 138.2529),
    "BR": ("Brazil", 0.05, -14.2350, -51.9253),
    "MX": ("Mexico", 0.03, 23.6345, -102.5528),
    "IN": ("India", 0.05, 20.5937, 78.9629),
    "NG": ("Nigeria", 0.02, 9.0820, 8.6753),
    "RU": ("Russia", 0.02, 61.5240, 105.3188),
    "ID": ("Indonesia", 0.02, -0.7893, 113.9213),
}

# Fraud cross-border destination tilt weights (still allows legit cross-border orders)
FRAUD_COUNTRY_TILT: Dict[str, float] = {
    "US": 0.16,
    "GB": 0.08,
    "DE": 0.05,
    "FR": 0.04,
    "CA": 0.04,
    "AU": 0.03,
    "VN": 0.05,
    "SG": 0.04,
    "JP": 0.03,
    "BR": 0.09,
    "MX": 0.07,
    "IN": 0.07,
    "NG": 0.11,
    "RU": 0.09,
    "ID": 0.05,
}
