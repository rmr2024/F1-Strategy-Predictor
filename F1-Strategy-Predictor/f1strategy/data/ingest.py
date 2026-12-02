"""Download race sessions with FastF1 and store them in one canonical lap table.

Each race is written to ``data/raw/<year>_<round>.parquet`` so an interrupted
download resumes where it stopped; ``build_lap_table`` concatenates them.
"""
from __future__ import annotations

import logging
from typing import Iterable

import numpy as np
import pandas as pd

from f1strategy import config

log = logging.getLogger(__name__)


def _seconds(s: pd.Series) -> pd.Series:
    if pd.api.types.is_timedelta64_dtype(s):
        return s.dt.total_seconds()
    return pd.to_numeric(s, errors="coerce")


def normalize_laps(laps: pd.DataFrame, *, year: int, round_: int, event_name: str,
                   circuit: str, total_laps: int | None = None,
                   rainfall: pd.Series | None = None) -> pd.DataFrame:
    """Convert a FastF1 ``Laps`` frame into the canonical schema.

    Pure function (no network) so it can be unit-tested with a fake frame.
    """
    df = pd.DataFrame(index=laps.index)
    df["Year"] = int(year)
    df["Round"] = int(round_)
    df["EventName"] = event_name
    df["Circuit"] = circuit
    df["Driver"] = laps["Driver"].astype(str)
    df["Team"] = laps["Team"].astype(str)
    df["LapNumber"] = pd.to_numeric(laps["LapNumber"], errors="coerce")
    df["LapTimeSeconds"] = _seconds(laps["LapTime"])
    df["Compound"] = laps["Compound"].astype(str).str.upper().replace(
        {"NAN": "UNKNOWN", "NONE": "UNKNOWN", "TEST_UNKNOWN": "UNKNOWN", "INTER": "INTERMEDIATE"})
    df["TyreLife"] = pd.to_numeric(laps["TyreLife"], errors="coerce")
    df["FreshTyre"] = laps.get("FreshTyre", pd.Series(True, index=laps.index)).fillna(True).astype(bool)
    df["Stint"] = pd.to_numeric(laps["Stint"], errors="coerce")
    df["TrackStatus"] = laps["TrackStatus"].astype(str).replace({"nan": "1", "None": "1", "": "1"})
    df["IsInLap"] = laps["PitInTime"].notna()
    df["IsOutLap"] = laps["PitOutTime"].notna() & (df["LapNumber"] > 1)
    df["Position"] = pd.to_numeric(laps.get("Position"), errors="coerce")
    df["TimeSeconds"] = _seconds(laps["Time"])
    df["TotalLaps"] = int(total_laps) if total_laps else int(np.nanmax(df["LapNumber"]))
    df["Rainfall"] = (rainfall.to_numpy(dtype=bool) if rainfall is not None
                      and len(rainfall) == len(df) else False)
    df["IsAccurate"] = laps.get("IsAccurate", pd.Series(True, index=laps.index)).fillna(False).astype(bool)
    df["Deleted"] = laps.get("Deleted", pd.Series(False, index=laps.index)).fillna(False).astype(bool)

    df = df.dropna(subset=["LapNumber", "Stint"])
    # Fill missing tyre life by counting laps within the stint.
    counted = df.groupby(["Driver", "Stint"]).cumcount() + 1
    df["TyreLife"] = df["TyreLife"].fillna(counted)
    for col in ("LapNumber", "Stint", "TyreLife"):
        df[col] = df[col].astype(int)
    return df[config.LAP_COLUMNS].reset_index(drop=True)


def download_race(year: int, round_: int) -> pd.DataFrame:
    """Download one race with FastF1 and return canonical laps."""
    import fastf1  # imported lazily: tests and the app don't need network access

    config.FASTF1_CACHE.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(config.FASTF1_CACHE))
    session = fastf1.get_session(year, round_, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=True)
    laps = session.laps
    rainfall = None
    try:
        weather = laps.get_weather_data().reset_index(drop=True)
        rainfall = weather["Rainfall"].fillna(False).astype(bool)
    except Exception as exc:  # weather is optional
        log.warning("No weather for %s R%s: %s", year, round_, exc)
    total = getattr(session, "total_laps", None)
    return normalize_laps(
        laps.reset_index(drop=True), year=year, round_=round_,
        event_name=str(session.event["EventName"]),
        circuit=str(session.event["Location"]),
        total_laps=total, rainfall=rainfall,
    )


def ingest(years: Iterable[int], force: bool = False) -> pd.DataFrame:
    """Download every race of the given seasons (resumable) and build the table."""
    import fastf1

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    for year in years:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
        for _, event in schedule.iterrows():
            round_ = int(event["RoundNumber"])
            if round_ == 0:
                continue
            out = config.RAW_DIR / f"{year}_{round_:02d}.parquet"
            if out.exists() and not force:
                continue
            try:
                df = download_race(year, round_)
            except Exception as exc:
                log.warning("Skipping %s round %s (%s): %s", year, round_, event["EventName"], exc)
                continue
            df.to_parquet(out, index=False)
            log.info("Saved %s (%d laps)", out.name, len(df))
    return build_lap_table()


def build_lap_table() -> pd.DataFrame:
    files = sorted(config.RAW_DIR.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No race files in {config.RAW_DIR}; run `python -m f1strategy ingest` first.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    config.LAPS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.LAPS_PATH, index=False)
    return df


def load_laps(path=None) -> pd.DataFrame:
    return pd.read_parquet(path or config.LAPS_PATH)
