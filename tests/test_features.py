import numpy as np
import pandas as pd
import pytest

from f1strategy.features import FEATURES, TARGET, FeatureBuilder


@pytest.mark.parametrize("cut", [12, 25, 40])
def test_features_do_not_use_future_laps(laps, cut):
    """Features for laps <= N must be identical whether or not laps > N exist."""
    race = laps[(laps["Year"] == 2023) & (laps["Round"] == 1)]
    fb = FeatureBuilder().fit(laps[laps["Year"] == 2022])
    full = fb.transform(race).set_index(["Driver", "LapNumber"], drop=False)
    part = fb.transform(race[race["LapNumber"] <= cut]).set_index(["Driver", "LapNumber"], drop=False)
    common = part.index
    pd.testing.assert_frame_equal(
        full.loc[common, FEATURES].sort_index(), part.loc[common, FEATURES].sort_index(),
        check_dtype=False)


def test_target_is_next_lap_in_lap(laps):
    race = laps[(laps["Year"] == 2023) & (laps["Round"] == 2)]
    feat = FeatureBuilder().transform(race)
    for _, g in feat.groupby("Driver"):
        g = g.sort_values("LapNumber")
        expected = g["IsInLap"].shift(-1)
        np.testing.assert_array_equal(g[TARGET].iloc[:-1].astype(bool), expected.iloc[:-1].astype(bool))
        assert pd.isna(g[TARGET].iloc[-1])


def test_stint_prior_only_from_fitted_races(laps):
    fb = FeatureBuilder().fit(laps[laps["Year"] == 2022])
    assert fb.stint_prior, "prior should be fitted"
    assert all(5 < v < 60 for v in fb.stint_prior.values())


def test_feature_matrix_is_finite(laps):
    feat = FeatureBuilder().fit(laps).transform(laps)
    X = feat[FEATURES].astype(float)
    assert np.isfinite(X.to_numpy()).all()
