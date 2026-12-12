"""Central configuration and path resolution for ForestFireProject."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VISUALIZATIONS_DIR = PROJECT_ROOT / "visualizations"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

CATEGORICAL_COLS = [
    "season",
    "daynight",
    "region",
    "country",
    "fire_type",
    "satellite",
    "instrument",
]

NUMERIC_COLS = [
    "latitude",
    "longitude",
    "year",
    "month",
    "temp_max_c",
    "wind_max_kmh",
    "precip_mm",
    "humidity_pct",
]

# Excluded from predictive features because they directly proxy target fire intensity.
LEAKAGE_COLS = ("frp_mw", "brightness_k")

TARGET_COL = "fire_intensity"

INTENSITY_ORDER = ["Low", "Moderate", "High", "Extreme"]

REQUIRED_DASHBOARD_COLS = [
    "latitude",
    "longitude",
    "acq_date",
    "year",
    "month",
    "season",
    "daynight",
    "region",
    "country",
    "fire_type",
    "satellite",
    "frp_mw",
    "fire_intensity",
    "confidence",
    "temp_max_c",
    "wind_max_kmh",
    "precip_mm",
    "humidity_pct",
]


def get_dataset_path(filename: str = "wildfire_multi_region_dataset.csv") -> Path:
    """Resolve the wildfire dataset path cleanly across local and CI runs."""
    env_path = os.getenv("WILDFIRE_DATA_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    candidates = [
        DATA_DIR / filename,
        PROJECT_ROOT / filename,
        Path(r"D:\wildfire_multi_region_dataset.csv"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return DATA_DIR / filename


def ensure_output_dirs() -> None:
    """Ensure output directories exist before writing charts or models."""
    for directory in (VISUALIZATIONS_DIR, MODELS_DIR, OUTPUTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
