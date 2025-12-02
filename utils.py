import os
from pathlib import Path

def ensure_dirs():
    ROOT = Path(__file__).resolve().parents[1]
    for d in ["data/raw","data/processed","outputs","outputs/model","outputs/plots","outputs/reports"]:
        (ROOT/d).mkdir(parents=True, exist_ok=True)
