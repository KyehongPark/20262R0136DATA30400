"""Global configuration: paths, seed and dataset constants.

All paths are derived from the repository location or from environment
variables, so nothing here depends on an absolute path.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

SEED = 42

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", str(REPO_ROOT / "data")))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", str(REPO_ROOT / "outputs")))
CONFIG_DIR = REPO_ROOT / "configs"

# Used only for the submission file name: <STUDENT_ID>_final.csv
# (the default makes the pipeline run without any manual setting)
STUDENT_ID = os.environ.get("STUDENT_ID", "2022320112")

N_CATALOG = 50_000
N_TRAIN = 20_000
N_TEST = 19_858
N_REVIEWS = 5
VAL_SIZE = 2_000
TOP_K = 10


def set_seed(seed: int = SEED) -> None:
    """Fix every random number generator used in the project."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:  # CPU-only stages do not need torch
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
