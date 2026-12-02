"""Leak-free features for the pit-call model.

Every feature on lap N uses only information available when lap N ends:
the driver's own laps <= N and the state of the field on lap N. The one
learned component (expected stint length per circuit/compound) is fitted on
training races only, via ``FeatureBuilder.fit``.

``tests/test_features.py`` enforces this: features computed on a race
truncated at lap N must equal features computed on the full race.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1strategy import config
from f1strategy.data.clean import add_flags, completed_stints

FEATURES = [
    # race context
    "LapNumber", "LapsRemaining", "RaceProgress", "Position", "GapAhead", "GapBehind",
    # tyres
    "TyreLife", "StopsSoFar", "FreshTyre", "is_SOFT", "is_MEDIUM", "is_HARD", "is_WET",
    "ExpectedStint", "TyreLifeRatio", "LapsPastExpected", "CanReachFlag", "NeedsCompoundChange",
    # pace / degradation (backward-looking only)
    "PaceLoss", "DegSlope", "FieldPaceDelta",
    # race control
    "IsSC", "IsVSC", "IsYellow", "NeutralStart", "NeutralLapsSoFar",
    # what rivals are doing
    "CarsPittedThisLap", "AheadPitted", "BehindPitted", "BehindPittedRecently",
    "Rainfall",
]
TARGET = "PitNextLap"

# Groups used for the ablation study (drop one group, retrain, measure the loss).
FEATURE_GROUPS = {
    "race_context": ["LapNumber", "LapsRemaining", "RaceProgress", "Position", "GapAhead", "GapBehind"],
    "tyres": ["TyreLife", "StopsSoFar", "FreshTyre", "is_SOFT", "is_MEDIUM", "is_HARD", "is_WET",
              "ExpectedStint", "TyreLifeRatio", "LapsPastExpected", "CanReachFlag", "NeedsCompoundChange"],
    "pace": ["PaceLoss", "DegSlope", "FieldPaceDelta"],
    "race_control": ["IsSC", "IsVSC", "IsYellow", "NeutralStart", "NeutralLapsSoFar"],
    "rivals": ["CarsPittedThisLap", "AheadPitted", "BehindPitted", "BehindPittedRecently"],
}


@dataclass
class FeatureBuilder:
    """Holds the only fitted state: typical stint length per (circuit, compound)."""
    shrink_k: float = 8.0
    stint_prior: dict = field(default_factory=dict)
    compound_prior: dict = field(default_factory=dict)
    global_prior: float = 22.0

    def fit(self, laps: pd.DataFrame) -> "FeatureBuilder":
        flagged = laps if "RaceId" in laps else add_flags(laps)
        st = completed_stints(flagged)
        st = st[st["Compound"].isin(config.ALL_COMPOUNDS)]
        if st.empty:
            return self
        self.global_prior = float(st["Laps"].median())
        self.compound_prior = st.groupby("Compound")["Laps"].median().to_dict()
        cc = st.groupby(["Circuit", "Compound"])["Laps"].agg(["median", "count"])
        for (circ, comp), row in cc.iterrows():
            prior = self.compound_prior.get(comp, self.global_prior)
            w = row["count"] / (row["count"] + self.shrink_k)      # partial pooling
            self.stint_prior[(circ, comp)] = float(w * row["median"] + (1 - w) * prior)
        return self

    def expected_stint(self, circuit: pd.Series, compound: pd.Series) -> np.ndarray:
        keys = zip(circuit.to_numpy(), compound.to_numpy())
        return np.array([
            self.stint_prior.get(k, self.compound_prior.get(k[1], self.global_prior)) for k in keys
        ], dtype=float)

    def transform(self, laps: pd.DataFrame) -> pd.DataFrame:
        return build_features(laps, self)


def _rolling_slope(y: pd.Series, window: int) -> pd.Series:
    """OLS slope of y against its index position over a trailing window."""
    x = pd.Series(np.arange(len(y), dtype=float), index=y.index)
    cov = x.rolling(window, min_periods=3).cov(y)
    var = x.rolling(window, min_periods=3).var()
    return cov / var


def build_features(laps: pd.DataFrame, fb: FeatureBuilder) -> pd.DataFrame:
    df = laps if "RaceId" in laps else add_flags(laps)
    df = df.sort_values(["RaceId", "Driver", "LapNumber"]).reset_index(drop=True)
    drv = df.groupby(["RaceId", "Driver"], sort=False)
    stint_keys = [df["RaceId"], df["Driver"], df["Stint"]]

    # --- race context
    df["LapsRemaining"] = df["TotalLaps"] - df["LapNumber"]
    df["RaceProgress"] = df["LapNumber"] / df["TotalLaps"]
    df["Position"] = df["Position"].fillna(drv["Position"].ffill()).fillna(20)
    t = df["TimeSeconds"]
    lap_grp = df.assign(_t=t).sort_values(["RaceId", "LapNumber", "_t"])
    lap_grp["GapAhead"] = lap_grp.groupby(["RaceId", "LapNumber"])["_t"].diff()
    lap_grp["GapBehind"] = -lap_grp.groupby(["RaceId", "LapNumber"])["_t"].diff(-1)
    df["GapAhead"] = lap_grp["GapAhead"].reindex(df.index).clip(0, 60).fillna(60)
    df["GapBehind"] = lap_grp["GapBehind"].reindex(df.index).clip(0, 60).fillna(60)

    # --- tyres
    df["StopsSoFar"] = df["Stint"] - 1
    df["FreshTyre"] = df["FreshTyre"].astype(int)
    for c in ("SOFT", "MEDIUM", "HARD"):
        df[f"is_{c}"] = (df["Compound"] == c).astype(int)
    df["is_WET"] = df["Compound"].isin(config.WET_COMPOUNDS).astype(int)
    df["ExpectedStint"] = fb.expected_stint(df["Circuit"], df["Compound"])
    df["TyreLifeRatio"] = df["TyreLife"] / df["ExpectedStint"]
    df["LapsPastExpected"] = df["TyreLife"] - df["ExpectedStint"]
    df["CanReachFlag"] = (df["ExpectedStint"] * 1.2 - df["TyreLife"] >= df["LapsRemaining"]).astype(int)
    # Dry races require two different dry compounds: count how many have been used so far.
    n_seen = sum(
        (df["Compound"] == c).astype(int).groupby([df["RaceId"], df["Driver"]]).cummax()
        for c in config.DRY_COMPOUNDS)
    df["NeedsCompoundChange"] = (n_seen < 2).astype(int)
    df.loc[df["Rainfall"].astype(bool), "NeedsCompoundChange"] = 0

    # --- pace and degradation, from clean laps seen so far in this stint
    fc = df["LapTimeFC"].where(df["IsCleanCausal"])
    stint_best = fc.groupby(stint_keys).cummin()
    recent = fc.groupby(stint_keys).transform(lambda s: s.rolling(3, min_periods=1).mean())
    df["PaceLoss"] = (recent - stint_best).groupby(stint_keys).ffill().fillna(0)
    clean = df[df["IsCleanCausal"]]
    slope = clean.groupby(["RaceId", "Driver", "Stint"], sort=False)["LapTimeFC"].transform(
        lambda s: _rolling_slope(s, 6))
    df["DegSlope"] = slope.reindex(df.index)
    df["DegSlope"] = df.groupby(stint_keys)["DegSlope"].ffill().fillna(0).clip(-0.5, 1.0)
    field_med = fc.groupby([df["RaceId"], df["LapNumber"]]).transform("median")
    delta = (fc - field_med)
    df["FieldPaceDelta"] = delta.groupby([df["RaceId"], df["Driver"]]).transform(
        lambda s: s.rolling(5, min_periods=1).mean())
    df["FieldPaceDelta"] = df.groupby(["RaceId", "Driver"])["FieldPaceDelta"].ffill().fillna(0).clip(-5, 5)

    # --- race control (race-wide state on this lap)
    neutral = (df["IsSC"] | df["IsVSC"]).astype(int)
    df["IsSC"] = df["IsSC"].astype(int)
    df["IsVSC"] = df["IsVSC"].astype(int)
    df["IsYellow"] = df["IsYellow"].astype(int)
    prev_neutral = neutral.groupby([df["RaceId"], df["Driver"]]).shift(1, fill_value=0)
    df["NeutralStart"] = ((neutral == 1) & (prev_neutral == 0)).astype(int)
    df["NeutralLapsSoFar"] = neutral.groupby([df["RaceId"], df["Driver"]]).cumsum()

    # --- rivals' pit activity on this lap (known when the lap ends)
    inlap = df["IsInLap"].astype(int)
    df["CarsPittedThisLap"] = inlap.groupby([df["RaceId"], df["LapNumber"]]).transform("sum") - inlap
    pos_key = df[["RaceId", "LapNumber", "Position"]].copy()
    pit_at = pd.Series(inlap.to_numpy(), index=pd.MultiIndex.from_frame(pos_key))
    pit_at = pit_at[~pit_at.index.duplicated()]

    def rival(offset: int) -> np.ndarray:
        idx = pd.MultiIndex.from_arrays([df["RaceId"], df["LapNumber"], df["Position"] + offset])
        return pit_at.reindex(idx).fillna(0).to_numpy()

    df["AheadPitted"] = rival(-1)
    df["BehindPitted"] = rival(+1)
    df["BehindPittedRecently"] = (
        df.groupby(["RaceId", "Driver"])["BehindPitted"].transform(lambda s: s.rolling(3, min_periods=1).max()))
    df["Rainfall"] = df["Rainfall"].astype(int)

    # --- target: does the driver pit at the end of the NEXT lap?
    df[TARGET] = drv["IsInLap"].shift(-1)
    return df


def make_xy(feat: pd.DataFrame):
    """Rows with a defined target (drops each driver's final lap)."""
    d = feat[feat[TARGET].notna()]
    return d[FEATURES].astype(float), d[TARGET].astype(int), d
