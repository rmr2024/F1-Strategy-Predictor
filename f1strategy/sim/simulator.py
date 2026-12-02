"""Vectorised Monte Carlo race simulator for a single car.

Each simulation draws, from the tyre model's uncertainty:
  * degradation rate and pace offset per compound,
  * pit-lane loss per stop,
  * safety car / VSC periods (start hazard per lap, random length),
  * lap-to-lap noise.
All strategies are evaluated on the *same* draws (common random numbers), so
differences between strategies reflect the strategies, not sampling luck.

Strategy policy: stops are planned at fixed laps, but if the race is
neutralised within ``sc_window`` laps before a planned stop the car pits under
the SC instead (cheaper stop), which is what teams do in practice.

Simplifications (see README): one car against the clock - no traffic, no
position-dependent undercut, linear wear with no "cliff", and dry races only.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from f1strategy import config
from f1strategy.models.tyre_model import CircuitParams

COMPOUNDS = list(config.DRY_COMPOUNDS)
SC_LAP_FACTOR = 1.35   # neutralised laps are ~35% slower for everybody


@dataclass(frozen=True)
class Strategy:
    compounds: tuple      # e.g. ("MEDIUM", "HARD")
    stops: tuple          # in-lap of each stop, e.g. (24,)

    @property
    def label(self) -> str:
        c = "-".join(x[0] for x in self.compounds)
        return f"{c}  (box L{', L'.join(map(str, self.stops))})" if self.stops else c

    def is_legal(self, laps: int, max_stint: dict | None = None, min_stint: int = 5) -> bool:
        if len(self.compounds) != len(self.stops) + 1:
            return False
        if len(set(self.compounds)) < 2:                     # two dry compounds rule
            return False
        edges = (0,) + tuple(self.stops) + (laps,)
        lengths = np.diff(edges)
        if (lengths < min_stint).any():
            return False
        if max_stint:
            return all(n <= max_stint.get(c, 99) for c, n in zip(self.compounds, lengths))
        return True


@dataclass
class Scenario:
    """Pre-drawn randomness shared by every strategy."""
    deg: np.ndarray          # (n, 3) s/lap per compound
    offset: np.ndarray       # (n, 3) s vs MEDIUM
    pit_loss: np.ndarray     # (n, max_stops)
    neutral: np.ndarray      # (n, laps) bool
    noise_sum: np.ndarray    # (n,) total lap noise (strategy independent)
    n: int
    laps: int


def draw_scenario(p: CircuitParams, n: int, seed: int = 0, sc_hazard: float | None = None,
                  max_stops: int = 3) -> Scenario:
    rng = np.random.default_rng(seed)
    deg = np.column_stack([rng.normal(p.deg[c].mean, p.deg[c].se, n) for c in COMPOUNDS])
    deg = np.clip(deg, 0.0, None)
    offset = np.column_stack([rng.normal(p.offset.get(c).mean if c in p.offset else 0.0,
                                         p.offset[c].se if c in p.offset else 0.1, n) for c in COMPOUNDS])
    pit = np.clip(rng.normal(p.pit_loss.mean, p.pit_loss.se, (n, max_stops)), p.pit_loss.mean * 0.6, None)
    hazard = p.sc_hazard if sc_hazard is None else sc_hazard
    L = p.laps
    neutral = np.zeros((n, L), dtype=bool)
    starts = rng.random((n, L)) < hazard
    starts[:, :1] = False
    starts[:, L - 2:] = False
    lengths = np.maximum(1, rng.poisson(max(p.sc_length - 1, 0.5), (n, L)) + 1)
    for i, j in zip(*np.nonzero(starts)):
        neutral[i, j: j + lengths[i, j]] = True
    noise = rng.normal(0, p.lap_sigma * np.sqrt(L), n)
    return Scenario(deg, offset, pit, neutral, noise, n, L)


def _effective_stops(stops: np.ndarray, neutral: np.ndarray, window: int) -> np.ndarray:
    """Pull each planned stop forward to an earlier neutralised lap within `window` laps."""
    n, L = neutral.shape
    out = np.repeat(np.asarray(stops)[None, :], n, axis=0).astype(int)
    prev = np.zeros(n, dtype=int)
    laps = np.arange(1, L + 1)
    for k in range(out.shape[1]):
        planned = out[:, k]
        lo = np.maximum(planned - window, prev + 5)
        cand = neutral & (laps[None, :] >= lo[:, None]) & (laps[None, :] <= planned[:, None])
        has = cand.any(axis=1)
        first = np.where(has, cand.argmax(axis=1) + 1, planned)
        out[:, k] = first
        prev = first
    return out


def race_times(strategies: list[Strategy], p: CircuitParams, sc: Scenario,
               sc_window: int = 8) -> np.ndarray:
    """Total race time (s), shape (n_sims, n_strategies)."""
    L, n = sc.laps, sc.n
    laps = np.arange(1, L + 1)
    fuel = config.FUEL_EFFECT_S_PER_LAP * (L - laps).sum()
    green = ~sc.neutral
    # neutralised laps cost the same whatever the tyres: SC_LAP_FACTOR x base lap
    neutral_time = (sc.neutral * (p.base_lap * SC_LAP_FACTOR)).sum(axis=1)
    out = np.empty((n, len(strategies)))
    cidx = {c: i for i, c in enumerate(COMPOUNDS)}
    for s_i, strat in enumerate(strategies):
        stops = _effective_stops(np.array(strat.stops, dtype=int), sc.neutral, sc_window) \
            if strat.stops else np.zeros((n, 0), dtype=int)
        stint = (laps[None, :, None] > stops[:, None, :]).sum(axis=2)           # (n, L)
        start = np.concatenate([np.zeros((n, 1), int), stops], axis=1)           # stint start (last in-lap)
        age = laps[None, :] - np.take_along_axis(start, stint, axis=1)           # 1 on first lap of stint
        comp = np.array([cidx[c] for c in strat.compounds])[stint]               # (n, L)
        deg = np.take_along_axis(sc.deg, comp, axis=1)
        off = np.take_along_axis(sc.offset, comp, axis=1)
        green_time = ((p.base_lap + off + deg * age) * green).sum(axis=1)
        pit = np.zeros(n)
        for k in range(stops.shape[1]):
            under_sc = np.take_along_axis(sc.neutral, (stops[:, k:k + 1] - 1), axis=1)[:, 0]
            pit += sc.pit_loss[:, k] * np.where(under_sc, p.neutral_pit_factor, 1.0)
        out[:, s_i] = green_time + neutral_time + fuel + pit + sc.noise_sum
    return out


def enumerate_strategies(p: CircuitParams, max_stops: int = 2, step: int = 1,
                         min_stint: int = 6) -> list[Strategy]:
    L = p.laps
    out = []
    for n_stops in range(1, max_stops + 1):
        s = step if n_stops == 1 else max(step, n_stops)   # coarser grid for more stops
        lap_grid = range(min_stint, L - min_stint + 1, s)
        for comps in product(COMPOUNDS, repeat=n_stops + 1):
            if len(set(comps)) < 2:
                continue
            for stops in product(lap_grid, repeat=n_stops):
                if any(b <= a for a, b in zip(stops, stops[1:])):
                    continue
                st = Strategy(tuple(comps), tuple(stops))
                if st.is_legal(L, p.max_stint, min_stint):
                    out.append(st)
    return out


def optimise(p: CircuitParams, max_stops: int = 2, n_screen: int = 300, n_final: int = 3000,
             top_k: int = 12, seed: int = 0, sc_hazard: float | None = None) -> pd.DataFrame:
    """Two-stage search: screen every legal strategy on a few hundred draws, then
    re-evaluate the best `top_k` on many draws and report the distribution."""
    cands = enumerate_strategies(p, max_stops=max_stops, step=1 if p.laps <= 60 else 2)
    screen = draw_scenario(p, n_screen, seed=seed, sc_hazard=sc_hazard)
    mean_t = race_times(cands, p, screen).mean(axis=0)
    # keep the best per (compound sequence) so the shortlist is diverse
    df = pd.DataFrame({"strategy": cands, "mean": mean_t})
    df["seq"] = [s.compounds for s in cands]
    shortlist = df.sort_values("mean").groupby("seq").head(1).head(top_k)["strategy"].tolist()
    final = draw_scenario(p, n_final, seed=seed + 1, sc_hazard=sc_hazard)
    return summarise(shortlist, p, final)


def summarise(strategies: list[Strategy], p: CircuitParams, sc: Scenario) -> pd.DataFrame:
    t = race_times(strategies, p, sc)
    best_each = t.argmin(axis=1)
    mean = t.mean(axis=0)
    res = pd.DataFrame({
        "Strategy": [s.label for s in strategies],
        "Stops": [len(s.stops) for s in strategies],
        "Compounds": ["-".join(s.compounds) for s in strategies],
        "PitLaps": [list(s.stops) for s in strategies],
        "ExpectedTime": mean,
        "DeltaToBest": mean - mean.min(),
        "P10": np.percentile(t, 10, axis=0),
        "P90": np.percentile(t, 90, axis=0),
        "ProbFastest": np.bincount(best_each, minlength=len(strategies)) / sc.n,
    })
    res["_obj"] = strategies
    return res.sort_values("ExpectedTime").reset_index(drop=True)
