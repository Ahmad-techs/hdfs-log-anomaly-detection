import os
from pathlib import Path

ROOT_DIR = Path(os.path.abspath(os.path.dirname(__file__))).parent

DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

SEED = 42