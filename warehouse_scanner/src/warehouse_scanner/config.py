import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
RES_DIR = ROOT_DIR / "res"
TEMP_DIR = ROOT_DIR / "temp"
DB_PATH = ROOT_DIR.parent / "avatar_classifier" / "servants.db"
BG_DIR = RES_DIR / "background"
