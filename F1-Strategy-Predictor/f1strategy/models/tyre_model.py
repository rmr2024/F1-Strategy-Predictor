"""Tyre degradation and circuit model, estimated from clean race laps.

Degradation
    For every stint with enough clean laps we fit, by OLS, fuel-corrected lap
    time = a + b * tyre_age. Stint slopes are combined per (circuit, compound)
    with a random-effects meta-analysis (DerSimonian-Laird), then shrunk towards
    the compound's all-circuit mean (empirical-Bayes partial pooling). Circuits
    with little data borrow strength from the rest; each estimate carries a
    standard error that the simulator samples from.

Compound pace offsets
    Stint intercepts a are compared within the same driver and race, which
    removes car and driver pace: a = mu[race, driver] + offset[compound].

Circuit parameters
    Race length, base lap time, pit-lane loss (in-lap + out-lap minus two clean
    laps), safety-car / VSC start hazard per lap, and lap-time noise.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from f1strategy import config
from f1strategy.data.clean import add_flags, race_status_by_lap

MIN_CLEAN_LAPS = 6


@dataclass
class Estimate:
    mean: float
    se: float


@dataclass
class CircuitParams:
    circuit: str
    laps: int
    base_lap: float                          # zero-fuel, new MEDIUM lap time (s)
    deg: dict = field(default_factory=dict)  # compound -> Estimate (s per lap of tyre age)
    offset: dict = field(default_factory=dict)  # compound -> Estimate (s vs MEDIUM)
    pit_loss: Estimate = field(default_factory=lambda: Estimate(22.0, 2.0))
    neutral_pit_factor: float = 0.55         # pit loss multiplier under SC/VSC
    sc_hazard: float = 0.012                 # P(SC or VSC starts) per lap
    sc_length: float = 4.0                   # mean neutralised laps
    lap_sigma: float = 0.35
    max_stint: dict = field(default_factory=dict)  # compound -> longest sensible stint
    n_races: int = 0

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        d = dict(d)
        d["deg"] = {k: Estimate(**v) for k, v in d["deg"].items()}
        d["offset"] = {k: Estimate(**v) for k, v in d["offset"].items()}
        d["pit_loss"] = Estimate(**d["pit_loss"])
        return CircuitParams(**d)


def stint_fits(laps: pd.DataFrame) -> pd.DataFrame:
    """Per-stint OLS of fuel-corrected lap time on tyre age."""
    c = laps[laps["IsClean"]]
    rows = []
    for (race, circ, drv, stint), g in c.groupby(["RaceId", "Circuit", "Driver", "Stint"], sort=False):
        if len(g) < MIN_CLEAN_LAPS or g["Compound"].iloc[0] not in config.DRY_COMPOUNDS:
            continue
        x = g["TyreLife"].to_numpy(float)
        y = g["LapTimeFC"].to_numpy(float)
        xm = x - x.mean()
        sxx = (xm ** 2).sum()
        if sxx <= 0:
            continue
        b = (xm * (y - y.mean())).sum() / sxx
        a = y.mean() - b * x.mean()
        resid = y - (a + b * x)
        s2 = (resid ** 2).sum() / max(len(x) - 2, 1)
        rows.append(dict(RaceId=race, Circuit=circ, Driver=drv, Stint=stint,
                         Compound=g["Compound"].iloc[0], n=len(x), slope=b, slope_se=np.sqrt(s2 / sxx),
                         intercept=a, resid_sd=np.sqrt(s2)))
    return pd.DataFrame(rows)


def random_effects(est: np.ndarray, se: np.ndarray) -> Estimate:
    """DerSimonian-Laird random-effects pooled mean and its standard error."""
    w = 1 / np.maximum(se, 1e-4) ** 2
    mu_fe = (w * est).sum() / w.sum()
    q = (w * (est - mu_fe) ** 2).sum()
    tau2 = max(0.0, (q - (len(est) - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if len(est) > 1 else 0.0
    w_re = 1 / (np.maximum(se, 1e-4) ** 2 + tau2)
    mu = (w_re * est).sum() / w_re.sum()
    return Estimate(float(mu), float(np.sqrt(1 / w_re.sum())))


def shrink(local: Estimate, prior: Estimate, tau: float) -> Estimate:
    """Normal-normal partial pooling of a circuit estimate towards the all-circuit prior."""
    wl, wp = 1 / local.se ** 2, 1 / (tau ** 2 + prior.se ** 2)
    mean = (wl * local.mean + wp * prior.mean) / (wl + wp)
    return Estimate(float(mean), float(np.sqrt(1 / (wl + wp))))


def compound_offsets(fits: pd.DataFrame) -> dict:
    """Offsets vs MEDIUM from stints of the same driver in the same race (removes car pace)."""
    f = fits.copy()
    f["grp"] = f["RaceId"] + "|" + f["Driver"]
    f = f[f.groupby("grp")["Compound"].transform("nunique") >= 2]
    out = {"MEDIUM": Estimate(0.0, 0.0)}
    if f.empty:
        return out
    dummies = pd.get_dummies(f["Compound"]).reindex(columns=["SOFT", "HARD"], fill_value=0).astype(float)
    y = f["intercept"] - f.groupby("grp")["intercept"].transform("mean")
    X = dummies - dummies.groupby(f["grp"]).transform("mean")
    keep = [c for c in X.columns if X[c].abs().sum() > 0]
    if not keep:
        return out
    Xk = X[keep].to_numpy()
    beta, *_ = np.linalg.lstsq(Xk, y.to_numpy(), rcond=None)
    resid = y.to_numpy() - Xk @ beta
    dof = max(len(y) - len(keep) - f["grp"].nunique(), 1)
    s2 = (resid ** 2).sum() / dof
    cov = s2 * np.linalg.pinv(Xk.T @ Xk)
    for i, c in enumerate(keep):
        out[c] = Estimate(float(beta[i]), float(np.sqrt(max(cov[i, i], 1e-6))))
    return out


@dataclass
class TyreModel:
    circuits: dict = field(default_factory=dict)       # name -> CircuitParams
    global_params: CircuitParams | None = None
    fits: pd.DataFrame | None = None

    # ------------------------------------------------------------------ fit
    @classmethod
    def fit(cls, laps: pd.DataFrame) -> "TyreModel":
        laps = laps if "IsClean" in laps else add_flags(laps)
        fits = stint_fits(laps)
        if fits.empty:
            raise ValueError("No stints with enough clean laps to fit a tyre model.")
        status = race_status_by_lap(laps)

        # all-circuit priors per compound
        g_deg, between_sd = {}, {}
        for comp, g in fits.groupby("Compound"):
            g_deg[comp] = random_effects(g["slope"].to_numpy(), g["slope_se"].to_numpy())
            per_circ = g.groupby("Circuit")["slope"].median()
            between_sd[comp] = float(max(per_circ.std(ddof=1) if len(per_circ) > 1 else 0.03, 0.01))
        g_off = compound_offsets(fits)
        g_pit = cls._pit_loss(laps)
        neutral_factor = cls._neutral_pit_factor(laps)

        model = cls(fits=fits)
        for circ, cl in laps.groupby("Circuit"):
            cf = fits[fits["Circuit"] == circ]
            deg = {}
            for comp in config.DRY_COMPOUNDS:
                if comp not in g_deg:
                    continue
                g = cf[cf["Compound"] == comp]
                if len(g) >= 2:
                    deg[comp] = shrink(random_effects(g["slope"].to_numpy(), g["slope_se"].to_numpy()),
                                       g_deg[comp], between_sd[comp])
                else:
                    deg[comp] = Estimate(g_deg[comp].mean, float(np.hypot(g_deg[comp].se, between_sd[comp])))
            off_local = compound_offsets(cf) if len(cf) else {}
            offset = {}
            for comp, prior in g_off.items():
                loc = off_local.get(comp)
                offset[comp] = shrink(loc, prior, 0.15) if loc is not None and loc.se > 0 else prior
            med = cf[cf["Compound"] == "MEDIUM"]
            base_src = med["intercept"] if len(med) else cf["intercept"] - cf["Compound"].map(
                {c: e.mean for c, e in offset.items()}).fillna(0)
            st = status[status["RaceId"].isin(cl["RaceId"].unique())]
            n_races = cl["RaceId"].nunique()
            starts = st["NeutralStart"].sum()
            model.circuits[circ] = CircuitParams(
                circuit=circ,
                laps=int(cl["TotalLaps"].mode().iloc[0]),
                base_lap=float(base_src.quantile(0.25)) if len(base_src) else float(cl["LapTimeFC"].median()),
                deg=deg, offset=offset,
                pit_loss=cls._pit_loss(cl, prior=g_pit),
                neutral_pit_factor=neutral_factor,
                # hazard pooled with a weak prior of 1 SC every ~80 laps
                sc_hazard=float((starts + 1) / (len(st) + 80)),
                sc_length=float(st["Neutralised"].sum() / starts) if starts else 4.0,
                lap_sigma=float(cf["resid_sd"].median()) if len(cf) else 0.35,
                max_stint=cls._max_stint(cl),
                n_races=int(n_races),
            )
        model.global_params = CircuitParams(
            circuit="Generic", laps=58, base_lap=90.0, deg=dict(g_deg), offset=g_off, pit_loss=g_pit,
            neutral_pit_factor=neutral_factor, sc_hazard=float(status["NeutralStart"].mean()),
            lap_sigma=float(fits["resid_sd"].median()), max_stint=cls._max_stint(laps))
        return model

    @staticmethod
    def _pit_loss(laps: pd.DataFrame, prior: Estimate | None = None) -> Estimate:
        """Green-flag stop cost = in-lap + out-lap - 2 x the driver's median clean lap."""
        d = laps.sort_values(["RaceId", "Driver", "LapNumber"])
        ref = d["LapTimeSeconds"].where(d["IsClean"]).groupby([d["RaceId"], d["Driver"]]).transform("median")
        nxt = d.groupby(["RaceId", "Driver"])["LapTimeSeconds"].shift(-1)
        nxt_green = d.groupby(["RaceId", "Driver"])["IsGreen"].shift(-1).fillna(False).astype(bool)
        m = d["IsInLap"] & d["IsGreen"] & nxt_green
        loss = (d["LapTimeSeconds"] + nxt - 2 * ref)[m].dropna()
        loss = loss[(loss > 5) & (loss < 60)]
        if len(loss) < 3:
            return prior or Estimate(22.0, 3.0)
        local = Estimate(float(loss.median()), float(1.2533 * loss.std(ddof=1) / np.sqrt(len(loss))))
        est = shrink(local, prior, 2.0) if prior else local
        # the simulator samples per-stop variation, so keep the stop-to-stop spread
        return Estimate(est.mean, float(min(loss.std(ddof=1), 6.0)))

    @staticmethod
    def _neutral_pit_factor(laps: pd.DataFrame) -> float:
        """Ratio of stop cost under SC/VSC to stop cost under green, each lap measured
        against the field median of that same lap."""
        d = laps.sort_values(["RaceId", "Driver", "LapNumber"])
        excess = d["LapTimeSeconds"] - d.groupby(["RaceId", "LapNumber"])["LapTimeSeconds"].transform("median")
        cost = excess + excess.groupby([d["RaceId"], d["Driver"]]).shift(-1)
        neutral = d["IsSC"] | d["IsVSC"]
        green_loss = cost[d["IsInLap"] & d["IsGreen"]].median()
        sc_loss = cost[d["IsInLap"] & neutral].median()
        if not np.isfinite(green_loss) or not np.isfinite(sc_loss) or green_loss <= 0:
            return 0.55
        return float(np.clip(sc_loss / green_loss, 0.3, 0.9))

    @staticmethod
    def _max_stint(laps: pd.DataFrame) -> dict:
        lengths = laps.groupby(["RaceId", "Driver", "Stint"]).agg(
            Compound=("Compound", "first"), Laps=("TyreLife", "max"))
        out = {}
        for comp in config.DRY_COMPOUNDS:
            v = lengths.loc[lengths["Compound"] == comp, "Laps"]
            out[comp] = int(np.ceil(v.quantile(0.95) * 1.1)) if len(v) >= 5 else 45
        return out

    # ------------------------------------------------------------- inference
    def params(self, circuit: str) -> CircuitParams:
        return self.circuits.get(circuit) or self.global_params

    def predict_lap(self, circuit: str, compound: str, tyre_age, lap_number, total_laps=None):
        p = self.params(circuit)
        total = total_laps or p.laps
        return (p.base_lap + p.offset.get(compound, Estimate(0, 0)).mean + p.deg[compound].mean * np.asarray(tyre_age)
                + config.FUEL_EFFECT_S_PER_LAP * (total - np.asarray(lap_number)))

    def summary(self) -> pd.DataFrame:
        rows = []
        for name, p in self.circuits.items():
            for comp, e in p.deg.items():
                rows.append(dict(Circuit=name, Compound=comp, Deg=e.mean, DegSE=e.se,
                                 Offset=p.offset.get(comp, Estimate(0, 0)).mean,
                                 PitLoss=p.pit_loss.mean, SCHazard=p.sc_hazard, Races=p.n_races))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------ persist
    def save(self, path):
        data = {"circuits": {k: v.to_dict() for k, v in self.circuits.items()},
                "global": self.global_params.to_dict()}
        with open(path, "w") as f:
            json.dump(data, f, indent=1)

    @classmethod
    def load(cls, path) -> "TyreModel":
        with open(path) as f:
            data = json.load(f)
        return cls(circuits={k: CircuitParams.from_dict(v) for k, v in data["circuits"].items()},
                   global_params=CircuitParams.from_dict(data["global"]))
