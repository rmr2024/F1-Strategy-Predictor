# F1 Strategy Engine



https://github.com/user-attachments/assets/e1dc909a-3c81-4bae-a1ce-7f544ad4d378


[![CI](https://github.com/rmr2024/F1-Strategy-Predictor/actions/workflows/ci.yml/badge.svg)](https://github.com/rmr2024/F1-Strategy-Predictor/actions/workflows/ci.yml)

This project covers three parts of race-strategy work:

1. **Pit-call model.** Predicts, from the state of the race at the end of each lap, whether a driver will pit on the next lap.
2. **Tyre degradation model.** Estimates how much lap time each compound loses per lap at each circuit, with uncertainty.
3. **Monte Carlo strategy simulator.** Uses the tyre model to simulate thousands of races and find the fastest pit plan, including the chance of a safety car.

Every model is evaluated on a **full held-out season** and compared against simple baselines.

<p align="center">
  <img src="docs/figures/tyre_degradation.png" width="32%">
  <img src="docs/figures/pr_curve.png" width="32%">
  <img src="docs/figures/shap_importance.png" width="32%">
</p>
<p align="center"><sub>Figures above come from the synthetic validation run; <code>python -m f1strategy all</code> redraws them from real races.</sub></p>

## Quick start

```bash
pip install -r requirements.txt

# 1. Data: download every race from 2019 to 2024 with FastF1 (~30 min the first time, then cached)
python -m f1strategy ingest --years 2019 2024
#    ...or build an offline synthetic dataset in seconds
python -m f1strategy synth

# 2. Train, evaluate on the held-out 2024 season, backtest, and draw the figures
python -m f1strategy all --test-year 2024

# 3. Explore
streamlit run app.py
```

The app opens in demo mode on synthetic races if no data or trained models are present, so it always starts.

## How it works

```mermaid
flowchart LR
    A[FastF1 race sessions] --> B[Canonical lap table<br/>flags: SC/VSC, in/out laps,<br/>clean laps, fuel correction]
    B --> C[Leak-free features]
    C --> D[Pit-call model<br/>XGBoost + TreeSHAP]
    B --> E[Tyre model<br/>per-stint OLS → random effects<br/>→ empirical-Bayes pooling]
    E --> F[Monte Carlo simulator<br/>SC/VSC, pit loss, uncertainty]
    F --> G[Strategy optimiser]
    D & E & G --> H[Backtest on held-out season]
    D & F --> I[Streamlit app]
```

### 1. Data (`f1strategy/data`)
- `ingest.py` downloads each race once, saves it as its own Parquet file (so an interrupted download resumes where it stopped), and converts it to a single lap format.
- `clean.py` labels each lap:
  - safety car, VSC, yellow and red flags, decoded from FastF1 `TrackStatus`;
  - in-laps and out-laps;
  - wet running;
  - clean laps in free air (more than 1.5 s behind the car ahead).
- Lap times are **fuel-corrected**: 0.06 s for each lap of fuel still on board is removed. Fuel load and tyre age both rise by one lap at a time within a stint, so race data alone cannot separate their effects. The fuel effect is therefore fixed from physics, and the tyre effect is estimated from the data.

### 2. Pit-call model (`features.py`, `models/pit_model.py`)
**Target.** The driver pits at the end of lap N+1, predicted using only information available when lap N ends.

**Features.**
- Tyres: age, compound, age compared with the typical stint length at this circuit, whether the tyre can reach the flag, and whether the driver has used only one dry compound so far.
- Pace: pace lost within the stint, a rolling degradation slope, and pace relative to the rest of the field.
- Race control: safety car or VSC deployed on this lap.
- Rivals: gaps to the cars ahead and behind, and whether either of them just pitted (undercut threat).

**No future information.** The previous version had features that used data from later in the race:
- `StintProgress` divided by the final length of the stint, so the model effectively knew when the stop would come.
- `PaceDelta` used the median lap time of the whole race.

Every feature now looks backward only. `tests/test_features.py` enforces this: features computed on a race cut off at lap N must exactly match features computed on the full race. The test was checked by deliberately adding a feature that uses future data, and it failed as expected.

**Evaluation protocol.**
- Train on seasons before the test year, and test on the whole test season.
- The typical-stint-length feature is learned with out-of-fold fitting by race, so no race contributes to its own feature values.
- The decision threshold is chosen on out-of-fold predictions from the training seasons, never on the test season.
- Metrics:
  - **PR-AUC.** Only about 3% of laps are pit laps, so accuracy and ROC-AUC flatter weak models.
  - **Window hit rate.** The share of real stops the model flagged 0–2 laps before they happened, which is what matters on the pit wall.
- Baselines: a tyre-age rule and logistic regression.
- Uncertainty: 95% confidence intervals from a bootstrap over whole test races.
- Ablation: each feature group is removed in turn to measure how much it contributes.

**Explanations.** Each pit call comes with exact TreeSHAP contributions, computed with XGBoost's `pred_contribs`.

### 3. Tyre degradation model (`models/tyre_model.py`)
- For every stint with at least 6 clean laps, fit `fuel-corrected lap time = a + b · tyre_age` by OLS.
- Combine the stint slopes for each circuit and compound with a **DerSimonian–Laird random-effects** model.
- Shrink each circuit's estimate towards the compound's all-circuit average (**empirical-Bayes partial pooling**). A circuit with only a few races then borrows strength from the others instead of over-fitting.
- Estimate compound pace offsets by comparing stints by the same driver in the same race, which removes differences in car and driver pace.
- Estimate each circuit's pit-lane loss, the cost of a stop under SC/VSC, and its SC/VSC hazard directly from the data.

### 4. Simulator and optimiser (`sim/simulator.py`)
- **One simulated race.** Each simulation draws:
  - degradation rate and pace offset per compound, from the tyre model's uncertainty;
  - pit loss per stop;
  - safety-car and VSC periods;
  - lap-time noise.
- **Reacting to safety cars.** Planned stops are brought forward to pit under a safety car when one falls inside the pit window, as teams do in practice.
- **Fast evaluation.** Race time for a strategy is computed in closed form across all simulations at once (vectorised NumPy). It is checked against a lap-by-lap sum in `tests/test_simulator.py`.
- **Fair comparisons.** All strategies are run on the same random draws (*common random numbers*), so the ranking reflects the strategies themselves rather than sampling luck.
- **Two-stage search.**
  1. Screen every legal 1–3-stop plan. Legal means two different dry compounds, at least 5 laps per stint, and no stint much longer than any seen in the data.
  2. Re-simulate the shortlist 2,000–3,000 times and report expected time, P10/P90, and the probability that each plan is fastest.

### 5. Backtest (`evaluation/backtest.py`)
All models are fitted on earlier seasons and tested on the held-out season:
- **Tyre model.** Using only the first 3 laps of each held-out stint, predict the rest of the stint. This is compared with a model that has no degradation and with a compound-only model that ignores the circuit.
- **Optimiser.** Compare the recommended stop count and first-stop lap with what the top 10 finishers actually did. The baselines are "1 stop at half distance" and "copy last year's most common strategy at this circuit".

## Results

### Validation on synthetic races (ground truth known, runs in CI)
The synthetic generator (`data/synthetic.py`) simulates complete races with known degradation rates, pit losses and safety-car rates. These include planned 1- and 2-stop strategies, stops taken under a safety car, undercut covering, dirty air and retirements. That makes it possible to check that each model recovers the truth.

| Check (held-out synthetic season) | Result |
|---|---|
| Tyre model: mean absolute error of degradation rate vs ground truth | **0.004 s/lap** |
| Tyre model: stint lap-time MAE (vs 0.60 s with no degradation, 0.40 s compound-only) | **0.29 s** |
| Pit-call PR-AUC: XGBoost / logistic regression / tyre-age rule (base rate 2.2%) | **0.21 / 0.15 / 0.05** |
| XGBoost PR-AUC, 95% CI (bootstrap over whole races) | **0.18 – 0.25** |
| XGBoost minus logistic regression, 95% CI | **+0.01 – +0.10** (better in 98.6% of resamples) |
| Pit-call ROC-AUC: XGBoost | **0.92** |

**Ablation** (drop one feature group, retrain, PR-AUC lost on the test season): tyres −0.033, race context −0.021, rivals −0.020, pace −0.001, race control +0.014. In the synthetic races, removing the race-control features makes almost no difference, and the small gain is within noise. The generator's safety-car stops are already explained by tyre age, so this is a property of the synthetic data. On real races, where safety cars drive many stops, these features are expected to matter more, and the ablation will show whether they do.

Confidence intervals resample whole races, not individual laps. Laps in the same race share the same safety cars and strategy, so treating them as independent would make the intervals too narrow.

Two findings from this validation changed the tyre model:
- **Filtering slow laps against the race median removed real data.** The first version dropped laps more than 3% slower than the driver's race median. Worn tyres at the end of a stint are genuinely that slow, so this removed them and **biased degradation low**. Slow laps are now filtered against a rolling median within the same stint.
- **Traffic also biased degradation low.** Fresh tyres tend to catch traffic early in a stint, so early laps look slower than they should. Restricting the fit to **free-air laps** brought the 95% intervals from 43% to 83% coverage of the true values.

### Real races (2019–2024, test season 2024)
Running `python -m f1strategy all --test-year 2024` after `ingest` writes `artifacts/metrics.json` and `artifacts/backtest.json` and redraws the figures above from real data.

**Not run yet: real timing data now needs an F1 sign-in.** Formula 1's timing API answers HTTP 401 without a signed-in account (checked 2026-12-14), and FastF1 3.10 returns no lap data without one. Sign in once with FastF1, then ingest:

```bash
python -m fastf1 auth f1tv --authenticate
python -m f1strategy ingest --years 2019 2024
python -m f1strategy all --test-year 2024
```

Without a sign-in, `ingest` stops after the first 3 races that return no data and prints these steps. If FastF1's own limit of 500 requests an hour is reached, it keeps every race saved so far and stops; rerunning it resumes from there. The results above are from synthetic races only, so no real-race numbers are reported yet.

## Limitations and next steps
- **Single-car simulator.** It has no traffic, no track-position cost and no undercut or overcut between specific cars. The next step is a multi-car simulation with overtaking probability as a function of pace difference.
- **Linear tyre wear.** The model has no tyre "cliff" and no track evolution (the track getting faster as rubber builds up, which makes degradation look smaller). Possible fixes are a quadratic or piecewise wear term and a race-level track-evolution effect.
- **Dry races only.** The optimiser does not plan for rain. Crossover points to intermediate tyres would need weather forecasts.
- **Fixed fuel effect.** It is set from physics. Practice long runs could be used to calibrate it.

## Project layout

```
f1strategy/
  config.py              paths and constants
  data/                  ingest (FastF1), cleaning/flags, synthetic generator
  features.py            leak-free features + fitted stint-length prior
  models/                pit_model.py (XGBoost, baselines, SHAP), tyre_model.py
  sim/simulator.py       Monte Carlo simulator and optimiser
  evaluation/            backtest.py, report.py (figures)
  __main__.py            CLI: ingest | synth | train | backtest | report | all
app.py, app_ui/          Streamlit app (Pit Wall, Strategy Lab, Tyre Model, Model Report, 3D Track)
tests/                   leakage, ground-truth recovery, simulator correctness, ingest control flow
```

Requires Python 3.10+. Data © Formula One World Championship Ltd, accessed through [FastF1](https://github.com/theOehrly/Fast-F1); this is an unofficial project.
