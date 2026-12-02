"""Lap-level flags shared by every model: track status, pit laps, clean laps, fuel correction."""
from __future__ import annotations

import pandas as pd

from f1strategy import config


def add_flags(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["RaceId"] = df["Year"].astype(str) + "_" + df["Round"].astype(int).astype(str).str.zfill(2)
    status = df["TrackStatus"].astype(str)
    df["IsSC"] = status.str.contains(config.STATUS_SC, regex=False)
    df["IsVSC"] = (status.str.contains(config.STATUS_VSC, regex=False)
                   | status.str.contains(config.STATUS_VSC_ENDING, regex=False))
    df["IsYellow"] = status.str.contains(config.STATUS_YELLOW, regex=False)
    df["IsRed"] = status.str.contains(config.STATUS_RED, regex=False)
    df["IsNeutralised"] = df["IsSC"] | df["IsVSC"] | df["IsRed"]
    df["IsGreen"] = ~(df["IsNeutralised"] | df["IsYellow"])
    df["IsDry"] = df["Compound"].isin(config.DRY_COMPOUNDS) & ~df["Rainfall"].astype(bool)

    # Fuel-corrected lap time: remove the penalty of the fuel still on board.
    df["LapTimeFC"] = df["LapTimeSeconds"] - config.FUEL_EFFECT_S_PER_LAP * (df["TotalLaps"] - df["LapNumber"])

    clean = (
        df["IsGreen"] & df["IsDry"] & ~df["IsInLap"] & ~df["IsOutLap"]
        & (df["LapNumber"] > 1) & df["IsAccurate"].astype(bool) & ~df["Deleted"].astype(bool)
        & df["LapTimeSeconds"].notna()
    )
    # Causal version (uses only the lap itself) - the only one features may use.
    df["IsCleanCausal"] = clean
    # Offline version for fitting the tyre model: also drop traffic / incident laps more than
    # 1.0 s slower than a centred rolling median of the same stint. Comparing against the
    # local trend (not the race median) keeps genuinely worn late-stint laps in the sample.
    df = df.sort_values(["RaceId", "Driver", "LapNumber"])
    fc = df["LapTimeFC"].where(clean)
    local = fc.groupby([df["RaceId"], df["Driver"], df["Stint"]]).transform(
        lambda s: s.rolling(7, center=True, min_periods=3).median())
    # Free air: a car within 1.5 s of the one ahead loses time in dirty air, and that is
    # most common early in a stint (fresh tyres catch traffic), which biases slopes down.
    t = df["TimeSeconds"]
    order = df.assign(_t=t).sort_values(["RaceId", "LapNumber", "_t"])
    gap = order.groupby(["RaceId", "LapNumber"])["_t"].diff().reindex(df.index)
    df["FreeAir"] = gap.isna() | (gap > 1.5)
    df["IsClean"] = clean & ((df["LapTimeFC"] - local) <= 1.0) & df["FreeAir"]
    return df.sort_index()


def race_status_by_lap(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (RaceId, LapNumber): was the race neutralised on that lap, and did it start then."""
    g = df.groupby(["RaceId", "LapNumber"])
    out = pd.DataFrame({
        "AnySC": g["IsSC"].mean() > 0.5,
        "AnyVSC": g["IsVSC"].mean() > 0.5,
    }).reset_index()
    out["Neutralised"] = out["AnySC"] | out["AnyVSC"]
    prev = out.groupby("RaceId")["Neutralised"].shift(1, fill_value=False)
    out["NeutralStart"] = out["Neutralised"] & ~prev.astype(bool)
    return out


def completed_stints(df: pd.DataFrame) -> pd.DataFrame:
    """Stints that ended in a pit stop (not at the flag), with their length."""
    g = df.groupby(["RaceId", "Circuit", "Driver", "Stint"])
    st = g.agg(Compound=("Compound", "first"), Laps=("LapNumber", "count"),
               StartAge=("TyreLife", "min"), EndAge=("TyreLife", "max"),
               EndedInPit=("IsInLap", "max")).reset_index()
    return st[st["EndedInPit"].astype(bool)]
