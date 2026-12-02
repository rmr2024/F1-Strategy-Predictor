from dataclasses import replace

import numpy as np

from f1strategy.models.tyre_model import CircuitParams, Estimate
from f1strategy.sim.simulator import Strategy, draw_scenario, enumerate_strategies, optimise, race_times


def params(deg_scale=1.0, sc_hazard=0.0, pit=22.0):
    return CircuitParams(
        circuit="Test", laps=56, base_lap=90.0,
        deg={"SOFT": Estimate(0.10 * deg_scale, 0.002), "MEDIUM": Estimate(0.065 * deg_scale, 0.002),
             "HARD": Estimate(0.045 * deg_scale, 0.002)},
        offset={"MEDIUM": Estimate(0, 0), "SOFT": Estimate(-0.6, 0.02), "HARD": Estimate(0.45, 0.02)},
        pit_loss=Estimate(pit, 1.0), sc_hazard=sc_hazard, lap_sigma=0.3,
        max_stint={"SOFT": 40, "MEDIUM": 50, "HARD": 56})


def test_two_compound_rule_and_stint_limits():
    for s in enumerate_strategies(params()):
        assert len(set(s.compounds)) >= 2
    assert not Strategy(("MEDIUM", "MEDIUM"), (28,)).is_legal(56)
    assert not Strategy(("SOFT", "HARD"), (50,)).is_legal(56, {"SOFT": 40, "HARD": 56})


def test_closed_form_matches_manual_sum():
    p = params()
    sc = draw_scenario(p, 1, seed=3)
    s = Strategy(("MEDIUM", "HARD"), (20,))
    t = race_times([s], p, sc)[0, 0]
    laps = np.arange(1, 57)
    age = np.where(laps <= 20, laps, laps - 20)
    comp = np.where(laps <= 20, 1, 2)
    manual = (p.base_lap + sc.offset[0, comp] + sc.deg[0, comp] * age).sum()
    manual += 0.06 * (56 - laps).sum() + sc.pit_loss[0, 0] + sc.noise_sum[0]
    assert np.isclose(t, manual)


def test_higher_degradation_means_more_stops():
    low = optimise(params(deg_scale=0.5), n_screen=100, n_final=300).iloc[0]
    high = optimise(params(deg_scale=2.5), n_screen=100, n_final=300).iloc[0]
    assert high["Stops"] > low["Stops"]


def test_cheaper_stops_under_safety_car():
    p = params(sc_hazard=0.05)
    sc = draw_scenario(p, 2000, seed=1)
    s = [Strategy(("MEDIUM", "HARD"), (30,))]
    with_reaction = race_times(s, p, sc, sc_window=10).mean()
    without = race_times(s, p, sc, sc_window=0).mean()
    assert with_reaction < without


def test_common_random_numbers_rank_is_stable():
    p = params()
    a = optimise(p, n_screen=100, n_final=500, seed=1).iloc[0]["Compounds"]
    b = optimise(replace(p), n_screen=100, n_final=500, seed=1).iloc[0]["Compounds"]
    assert a == b
