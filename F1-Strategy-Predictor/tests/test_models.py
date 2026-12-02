import numpy as np
import pandas as pd

from f1strategy.data.ingest import normalize_laps
from f1strategy.data.synthetic import truth_deg
from f1strategy.models.pit_model import train_and_evaluate
from f1strategy.models.tyre_model import TyreModel


def test_tyre_model_recovers_true_degradation(laps):
    model = TyreModel.fit(laps)
    est = model.summary().merge(truth_deg(), on=["Circuit", "Compound"])
    err = (est["Deg"] - est["TrueDeg"]).abs()
    assert err.mean() < 0.012, est
    # compounds are ordered SOFT > MEDIUM > HARD at every circuit
    piv = est.pivot(index="Circuit", columns="Compound", values="Deg")
    assert ((piv["SOFT"] > piv["MEDIUM"]) & (piv["MEDIUM"] > piv["HARD"])).mean() >= 0.8


def test_tyre_model_round_trip(laps, tmp_path):
    model = TyreModel.fit(laps)
    model.save(tmp_path / "t.json")
    again = TyreModel.load(tmp_path / "t.json")
    c = next(iter(model.circuits))
    assert again.params(c).deg["SOFT"].mean == model.params(c).deg["SOFT"].mean


def test_pit_model_beats_baselines(laps):
    _, metrics, preds = train_and_evaluate(laps, test_year=2023)
    m = metrics["models"]
    assert m["xgboost"]["pr_auc"] > m["tyre_age_rule"]["pr_auc"]
    assert m["xgboost"]["pr_auc"] > 2 * m["xgboost"]["positive_rate"]
    assert set(preds["RaceId"].str[:4]) == {"2023"}


def test_normalize_laps_from_fastf1_like_frame():
    n = 6
    raw = pd.DataFrame({
        "Driver": ["VER"] * n, "Team": ["Red Bull"] * n, "LapNumber": np.arange(1, n + 1, dtype=float),
        "LapTime": pd.to_timedelta(np.linspace(95, 96, n), unit="s"),
        "Compound": ["SOFT", "SOFT", "SOFT", "HARD", "HARD", "HARD"],
        "TyreLife": [3, 4, 5, 1, np.nan, 3], "FreshTyre": [False] * 3 + [True] * 3,
        "Stint": [1, 1, 1, 2, 2, 2], "TrackStatus": ["1", "1", "4", "4", "1", "1"],
        "PitInTime": [pd.NaT, pd.NaT, pd.Timedelta(1, "h"), pd.NaT, pd.NaT, pd.NaT],
        "PitOutTime": [pd.Timedelta(0), pd.NaT, pd.NaT, pd.Timedelta(1, "h"), pd.NaT, pd.NaT],
        "Position": [1.0] * n, "Time": pd.to_timedelta(3600 + 95 * np.arange(1, n + 1), unit="s"),
        "IsAccurate": [True] * n, "Deleted": [False] * n,
    })
    df = normalize_laps(raw, year=2024, round_=3, event_name="Test GP", circuit="Test", total_laps=6)
    assert df["IsInLap"].tolist() == [False, False, True, False, False, False]
    assert df["IsOutLap"].tolist() == [False, False, False, True, False, False]   # lap-1 start is not an out-lap
    assert df["TyreLife"].tolist()[4] == 2                                        # filled from stint count
    assert df["LapTimeSeconds"].iloc[0] == 95


def test_bootstrap_ci_contains_point_estimate(laps):
    _, metrics, preds = train_and_evaluate(laps, test_year=2023)
    lo, hi = metrics["pr_auc_95ci_by_race_bootstrap"]["xgboost"]
    assert lo <= metrics["models"]["xgboost"]["pr_auc"] <= hi
    assert set(metrics["ablation"]) == {"race_context", "tyres", "pace", "race_control", "rivals"}
