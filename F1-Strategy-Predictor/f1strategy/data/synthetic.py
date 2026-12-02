"""Synthetic race generator with known ground truth.

Produces laps in the same canonical schema as ``ingest`` so the whole pipeline
(features -> models -> simulator -> backtest) can run in CI without network
access, and so tests can check that the tyre model recovers the true
degradation rates. It is a test harness, not a substitute for real data.

Mechanics simulated: compound pace offsets, linear tyre degradation per
circuit, fuel burn, lap-1 and traffic losses, pit-lane loss split across
in-lap/out-lap, safety cars / VSCs (cheap pit stops, field bunching),
planned 1- and 2-stop strategies chosen from degradation vs pit loss,
opportunistic SC stops, undercut covering, retirements.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1strategy import config

COMPOUND_OFFSET = {"SOFT": -0.65, "MEDIUM": 0.0, "HARD": 0.45}


@dataclass(frozen=True)
class SynthCircuit:
    name: str
    laps: int
    base: float          # clean, zero-fuel, new-medium lap time (s)
    pit_loss: float      # total time lost to a green-flag stop (s)
    sc_hazard: float     # probability a safety car starts on any given lap
    deg: dict = field(default_factory=dict)  # s/lap of tyre age, per compound


SYNTH_CIRCUITS = [
    SynthCircuit("Sakhir", 57, 94.0, 23.0, 0.010, {"SOFT": 0.120, "MEDIUM": 0.080, "HARD": 0.055}),
    SynthCircuit("Jeddah", 50, 90.0, 20.0, 0.030, {"SOFT": 0.070, "MEDIUM": 0.045, "HARD": 0.030}),
    SynthCircuit("Melbourne", 58, 80.0, 19.0, 0.025, {"SOFT": 0.080, "MEDIUM": 0.050, "HARD": 0.035}),
    SynthCircuit("Barcelona", 66, 77.0, 22.0, 0.006, {"SOFT": 0.130, "MEDIUM": 0.085, "HARD": 0.060}),
    SynthCircuit("Monaco", 78, 74.0, 24.0, 0.020, {"SOFT": 0.035, "MEDIUM": 0.022, "HARD": 0.015}),
    SynthCircuit("Silverstone", 52, 89.0, 21.0, 0.015, {"SOFT": 0.110, "MEDIUM": 0.075, "HARD": 0.050}),
    SynthCircuit("Spa-Francorchamps", 44, 106.0, 21.0, 0.018, {"SOFT": 0.100, "MEDIUM": 0.065, "HARD": 0.045}),
    SynthCircuit("Monza", 53, 82.0, 25.0, 0.012, {"SOFT": 0.065, "MEDIUM": 0.040, "HARD": 0.028}),
    SynthCircuit("Suzuka", 53, 92.0, 22.0, 0.010, {"SOFT": 0.125, "MEDIUM": 0.085, "HARD": 0.058}),
    SynthCircuit("Austin", 56, 97.0, 21.0, 0.012, {"SOFT": 0.105, "MEDIUM": 0.070, "HARD": 0.048}),
]

TEAMS = ["Red Bull", "Mercedes", "Ferrari", "McLaren", "Aston Martin",
         "Alpine", "Williams", "RB", "Sauber", "Haas"]
DRIVERS = ["VER", "PER", "HAM", "RUS", "LEC", "SAI", "NOR", "PIA", "ALO", "STR",
           "GAS", "OCO", "ALB", "SAR", "TSU", "RIC", "BOT", "ZHO", "MAG", "HUL"]


def _plan_strategy(c: SynthCircuit, rng: np.random.Generator):
    L = c.laps
    mean_deg = c.deg["MEDIUM"]
    gain_2stop = mean_deg * L * L / 12.0          # deg time saved by a 2nd stop
    p2 = 1.0 / (1.0 + np.exp(-(gain_2stop - c.pit_loss) / 3.0))
    if rng.random() < p2:
        seq = [["SOFT", "MEDIUM", "HARD"], ["MEDIUM", "HARD", "MEDIUM"],
               ["SOFT", "HARD", "MEDIUM"], ["MEDIUM", "HARD", "HARD"]][rng.integers(4)]
    else:
        seq = [["MEDIUM", "HARD"], ["SOFT", "HARD"], ["HARD", "MEDIUM"], ["SOFT", "MEDIUM"]][rng.integers(4)]
    w = np.array([1.0 / np.sqrt(c.deg[s]) for s in seq])   # longer stints on harder tyres
    bounds = np.cumsum(w / w.sum() * L)[:-1]
    stops = [int(round(b + rng.normal(0, 2.5))) for b in bounds]
    stops = sorted(int(np.clip(s, 6, L - 4)) for s in stops)
    return seq, stops


def simulate_race(c: SynthCircuit, year: int, round_: int, rng: np.random.Generator,
                  team_pace: dict) -> pd.DataFrame:
    L = c.laps
    n = len(DRIVERS)
    team_of = {d: TEAMS[i // 2] for i, d in enumerate(DRIVERS)}
    pace = np.array([team_pace[team_of[d]] + rng.normal(0, 0.12) for d in DRIVERS])
    order = np.argsort(pace + rng.normal(0, 0.25, n))           # qualifying
    grid = np.empty(n, int)
    grid[order] = np.arange(1, n + 1)

    plans = [_plan_strategy(c, rng) for _ in range(n)]
    compound = [p[0][0] for p in plans]
    seq_idx = [0] * n
    next_stops = [list(p[1]) for p in plans]
    used = [{compound[i]} for i in range(n)]
    age = np.array([3 if compound[i] == "SOFT" else 1 for i in range(n)], dtype=int)
    fresh = [compound[i] != "SOFT" for i in range(n)]
    stint = np.ones(n, dtype=int)
    cum = 0.3 * (grid - 1)                                       # grid spacing
    alive = np.ones(n, dtype=bool)
    out_lap = np.zeros(n, dtype=bool)
    pitted_prev = np.zeros(n, dtype=bool)
    out_lap_loss = np.zeros(n)
    sc_left, vsc_left = 0, 0
    rows = []

    for lap in range(1, L + 1):
        # --- race status for this lap
        if sc_left == 0 and vsc_left == 0 and 2 <= lap <= L - 3:
            u = rng.random()
            if u < c.sc_hazard:
                sc_left = int(rng.integers(3, 6))
            elif u < c.sc_hazard * 1.6:
                vsc_left = int(rng.integers(2, 4))
        sc, vsc = sc_left > 0, vsc_left > 0
        status = "4" if sc else ("6" if vsc else ("12" if rng.random() < 0.04 else "1"))

        pos_before = np.argsort(np.argsort(np.where(alive, cum, np.inf)))  # 0 = leader
        car_ahead = {pos_before[i]: i for i in range(n)}
        pitted_now = np.zeros(n, dtype=bool)
        lap_time = np.zeros(n)

        for i in range(n):
            if not alive[i]:
                continue
            if rng.random() < 0.0012:                              # retirement
                alive[i] = False
                continue
            seq = plans[i][0]
            stops = next_stops[i]
            # --- pit decision at the end of this lap
            pit = False
            if lap < L and stops:
                to_plan = stops[0] - lap
                if to_plan <= 0:
                    pit = True
                elif (sc or vsc) and to_plan <= 10 and age[i] >= 8 and rng.random() < (0.7 if sc else 0.35):
                    pit = True
                else:
                    ahead = car_ahead.get(pos_before[i] - 1)
                    if ahead is not None and pitted_prev[ahead] and to_plan <= 5 and rng.random() < 0.35:
                        pit = True                                   # cover the undercut
            if lap < L - 1 and not stops and len(used[i]) < 2 and lap >= L - 4:
                pit = True                                           # rule: two dry compounds
            if lap < L and age[i] > 12.5 / c.deg[compound[i]] ** 0.5 and stops:
                pit = True                                           # tyre is finished

            # --- lap time
            if sc:
                t = c.base * 1.35 + rng.normal(0, 0.4)
            elif vsc:
                t = c.base * 1.28 + rng.normal(0, 0.3)
            else:
                t = (c.base + pace[i] + COMPOUND_OFFSET[compound[i]] + c.deg[compound[i]] * age[i]
                     + config.FUEL_EFFECT_S_PER_LAP * (L - lap) + rng.normal(0, 0.3))
                if lap == 1:
                    t += 4.0 + 0.15 * pos_before[i]
                ahead = car_ahead.get(pos_before[i] - 1)
                if ahead is not None and cum[i] - cum[ahead] < 1.0:
                    t += rng.uniform(0, 0.6)                          # dirty air
            loss = c.pit_loss * (0.5 if (sc or vsc) else 1.0)
            if pit:
                t += 0.35 * loss
            if out_lap[i]:
                t += out_lap_loss[i]
            lap_time[i] = t

            rows.append(dict(
                Year=year, Round=round_, EventName=f"{c.name} Grand Prix", Circuit=c.name,
                Driver=DRIVERS[i], Team=team_of[DRIVERS[i]], LapNumber=lap,
                LapTimeSeconds=t, Compound=compound[i], TyreLife=int(age[i]), FreshTyre=fresh[i],
                Stint=int(stint[i]), TrackStatus=status, IsInLap=pit, IsOutLap=bool(out_lap[i]),
                Position=np.nan, TimeSeconds=np.nan, TotalLaps=L, Rainfall=False,
                IsAccurate=not (pit or out_lap[i] or lap == 1 or rng.random() < 0.02),
                Deleted=False,
            ))
            pitted_now[i] = pit
            if pit:
                seq_idx[i] += 1
                new = seq[min(seq_idx[i], len(seq) - 1)]
                if new in used[i] and len(used[i]) < 2:
                    new = "HARD" if compound[i] != "HARD" else "MEDIUM"
                shift = (stops[0] - lap) if stops else 0
                next_stops[i] = [s - shift for s in stops[1:]]
                compound[i] = new
                used[i].add(new)
                age[i] = 0
                fresh[i] = True
                stint[i] += 1
            age[i] += 1

        out_lap_loss = np.where(pitted_now, 0.65 * c.pit_loss * (0.5 if (sc or vsc) else 1.0), 0.0)
        out_lap = pitted_now.copy()
        pitted_prev = pitted_now
        cum = np.where(alive, cum + lap_time, np.inf)
        if sc:                                                      # field bunches up
            lead = cum[alive].min()
            cum = np.where(alive, lead + (cum - lead) * 0.4, np.inf)
            sc_left -= 1
        if vsc:
            vsc_left -= 1
        pos = np.argsort(np.argsort(cum)) + 1
        # write positions / session time for this lap's rows
        for r in reversed(rows):
            if r["LapNumber"] != lap or r["Year"] != year or r["Round"] != round_:
                break
            i = DRIVERS.index(r["Driver"])
            r["Position"] = float(pos[i]) if np.isfinite(cum[i]) else np.nan
            r["TimeSeconds"] = 3600.0 + cum[i] if np.isfinite(cum[i]) else np.nan

    return pd.DataFrame(rows)


def generate_dataset(years=(2021, 2022, 2023, 2024), races_per_year: int = 10,
                     seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for year in years:
        base = np.linspace(-0.9, 0.9, len(TEAMS))
        team_pace = dict(zip(TEAMS, rng.permutation(base) * 0.5 + base * 0.5))
        for r, c in enumerate(SYNTH_CIRCUITS[:races_per_year], start=1):
            out.append(simulate_race(c, year, r, rng, team_pace))
    df = pd.concat(out, ignore_index=True)
    df = df.dropna(subset=["TimeSeconds"])                          # rows of cars that retired that lap
    return df[config.LAP_COLUMNS].reset_index(drop=True)


def truth_deg() -> pd.DataFrame:
    return pd.DataFrame([{"Circuit": c.name, "Compound": k, "TrueDeg": v}
                         for c in SYNTH_CIRCUITS for k, v in c.deg.items()])
