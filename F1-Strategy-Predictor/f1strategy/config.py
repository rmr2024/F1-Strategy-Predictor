"""Project-wide paths and physical constants."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("F1SE_DATA_DIR", ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
LAPS_PATH = DATA_DIR / "laps.parquet"
ARTIFACTS_DIR = Path(os.environ.get("F1SE_ARTIFACTS_DIR", ROOT / "artifacts"))
FASTF1_CACHE = Path(os.environ.get("FASTF1_CACHE_DIR", DATA_DIR / "fastf1_cache"))

DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
WET_COMPOUNDS = ("INTERMEDIATE", "WET")
ALL_COMPOUNDS = DRY_COMPOUNDS + WET_COMPOUNDS

# Lap-time gain per lap of fuel burned. ~1.7 kg of fuel per lap x ~0.035 s/kg.
# Fuel and tyre age both rise by one per lap inside a stint, so the two effects
# cannot be separated from race data alone; we fix fuel and estimate tyre wear.
FUEL_EFFECT_S_PER_LAP = 0.06

# FastF1 TrackStatus codes (a lap can carry several, e.g. "124").
STATUS_GREEN = "1"
STATUS_YELLOW = "2"
STATUS_SC = "4"
STATUS_RED = "5"
STATUS_VSC = "6"
STATUS_VSC_ENDING = "7"

# Canonical lap schema produced by ingest and the synthetic generator.
LAP_COLUMNS = [
    "Year", "Round", "EventName", "Circuit", "Driver", "Team",
    "LapNumber", "LapTimeSeconds", "Compound", "TyreLife", "FreshTyre", "Stint",
    "TrackStatus", "IsInLap", "IsOutLap", "Position", "TimeSeconds",
    "TotalLaps", "Rainfall", "IsAccurate", "Deleted",
]
