"""Out-of-sample backtests on a held-out season.

1. Tyre model: for each held-out stint, anchor on its first 3 clean laps and
   predict every later clean lap. Compared with a no-degradation baseline and
   a compound-only (no circuit pooling) model.
2. Strategy optimiser: for each held-out race, compare the recommended plan
   with what the top-10 finishers actually did (stop count, first stop lap).
   Baselines: "1 stop at half distance" and "copy last season's most common
   strategy at this circuit".

These test the models against reality. They do not prove the optimiser's plan
would have won: actual races include traffic, tyre allocation and team-specific
constraints that a single-car simulator does not model.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from f1strategy.data.clean import add_flags
from f1strategy.models.tyre_model import TyreModel
from f1strategy.sim.simulator import optimise


def tyre_backtest(train: TyreModel, test_laps: pd.DataFrame, anchor: int = 3) -> dict:
    d = test_laps[test_laps["IsClean"]].sort_values(["RaceId", "Driver", "Stint", "LapNumber"])
    g_deg = train.global_params.deg
    err = {"tyre_model": [], "compound_only": [], "no_degradation": []}
    for _, s in d.groupby(["RaceId", "Driver", "Stint"], sort=False):
        comp = s["Compound"].iloc[0]
        if len(s) < anchor + 5 or comp not in g_deg:
            continue
        p = train.params(s["Circuit"].iloc[0])
        a, rest = s.iloc[:anchor], s.iloc[anchor:]
        y = rest["LapTimeFC"].to_numpy()
        da = rest["TyreLife"].to_numpy() - a["TyreLife"].mean()
        level = a["LapTimeFC"].mean()
        for name, slope in (("tyre_model", p.deg[comp].mean), ("compound_only", g_deg[comp].mean),
                            ("no_degradation", 0.0)):
            err[name].append(np.abs(y - (level + slope * da)))
    return {k: float(np.concatenate(v).mean()) if v else float("nan") for k, v in err.items()} | {
        "n_stints": len(err["tyre_model"])}


def actual_strategies(laps: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Stop count and first stop of the top finishers who completed every lap, per race."""
    last = laps.sort_values("LapNumber").groupby(["RaceId", "Driver"]).tail(1)
    fin = last[last["LapNumber"] == last["TotalLaps"]].sort_values(["RaceId", "Position"])
    fin = fin.groupby("RaceId").head(top)
    stops = laps[laps["IsInLap"]].groupby(["RaceId", "Driver"])["LapNumber"].agg(["count", "min"])
    out = fin[["RaceId", "Circuit", "Driver", "TotalLaps", "Year"]].merge(
        stops, left_on=["RaceId", "Driver"], right_index=True, how="left").fillna({"count": 0})
    return out.rename(columns={"count": "Stops", "min": "FirstStop"})


def strategy_backtest(train_model: TyreModel, train_laps: pd.DataFrame, test_laps: pd.DataFrame,
                      n_final: int = 1500) -> tuple[dict, pd.DataFrame]:
    act_test = actual_strategies(test_laps)
    act_train = actual_strategies(train_laps)
    wet = test_laps.groupby("RaceId")["Rainfall"].any()
    rows = []
    for race, a in act_test.groupby("RaceId"):
        if wet.get(race, False) or a.empty:
            continue
        circ, L = a["Circuit"].iloc[0], int(a["TotalLaps"].iloc[0])
        modal = int(a["Stops"].mode().iloc[0])
        first_actual = a.loc[a["Stops"] == modal, "FirstStop"].median()
        p = train_model.params(circ)
        p = replace(p, laps=L)
        best = optimise(p, n_screen=200, n_final=n_final, top_k=8).iloc[0]
        prev = act_train[(act_train["Circuit"] == circ)]
        prev = prev[prev["Year"] == prev["Year"].max()] if len(prev) else prev
        prev_stops = int(prev["Stops"].mode().iloc[0]) if len(prev) else 1
        prev_first = prev.loc[prev["Stops"] == prev_stops, "FirstStop"].median() if len(prev) else L / 2
        rows.append(dict(RaceId=race, Circuit=circ, Laps=L, ActualStops=modal, ActualFirstStop=first_actual,
                         ModelStops=int(best["Stops"]), ModelFirstStop=best["PitLaps"][0],
                         ModelPlan=best["Strategy"], ModelProbFastest=float(best["ProbFastest"]),
                         LastYearStops=prev_stops, LastYearFirstStop=prev_first,
                         InCircuitHistory=circ in train_model.circuits))
    res = pd.DataFrame(rows)
    if res.empty:
        return {}, res

    def score(stops_col, first_col):
        return {"stop_count_accuracy": float((res[stops_col] == res["ActualStops"]).mean()),
                "first_stop_mae_laps": float((res[first_col] - res["ActualFirstStop"]).abs().mean())}

    res["HalfDistance"] = res["Laps"] / 2
    summary = {
        "n_races": int(len(res)),
        "optimiser": score("ModelStops", "ModelFirstStop"),
        "baseline_last_year": score("LastYearStops", "LastYearFirstStop"),
        "baseline_one_stop_half_distance": {
            "stop_count_accuracy": float((res["ActualStops"] == 1).mean()),
            "first_stop_mae_laps": float((res["HalfDistance"] - res["ActualFirstStop"]).abs().mean())},
    }
    return summary, res


def run_backtest(laps: pd.DataFrame, test_year: int) -> tuple[dict, pd.DataFrame]:
    laps = add_flags(laps)
    train, test = laps[laps["Year"] < test_year], laps[laps["Year"] == test_year]
    model = TyreModel.fit(train)
    tyre = tyre_backtest(model, test)
    strat, per_race = strategy_backtest(model, train, test)
    return {"test_year": test_year, "tyre_lap_time_mae_s": tyre, "strategy": strat}, per_race
