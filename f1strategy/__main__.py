"""Command line entry point.

    python -m f1strategy ingest --years 2019 2024    # download real races with FastF1
    python -m f1strategy synth                        # or: build a synthetic dataset (offline)
    python -m f1strategy train --test-year 2024       # pit model + tyre model + metrics
    python -m f1strategy backtest --test-year 2024    # tyre & strategy backtest
    python -m f1strategy report                       # README figures
    python -m f1strategy all --test-year 2024         # train + backtest + report
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from f1strategy import config


def _laps(path: str | None) -> pd.DataFrame:
    p = Path(path) if path else config.LAPS_PATH
    if not p.exists():
        raise SystemExit(f"{p} not found. Run `python -m f1strategy ingest` (real data) "
                         f"or `python -m f1strategy synth` (offline demo data) first.")
    return pd.read_parquet(p)


def _write_json(obj, name):
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.ARTIFACTS_DIR / name, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def cmd_ingest(a):
    from f1strategy.data.ingest import IngestBlocked, ingest
    years = range(a.years[0], a.years[-1] + 1)
    try:
        df = ingest(years, force=a.force)
    except IngestBlocked as exc:
        raise SystemExit(f"Ingest stopped: {exc}") from None
    print(f"{len(df):,} laps from {df['Year'].nunique()} seasons, "
          f"{df.groupby(['Year', 'Round']).ngroups} races -> {config.LAPS_PATH}")


def cmd_synth(a):
    from f1strategy.data.synthetic import generate_dataset
    df = generate_dataset(seed=a.seed)
    out = Path(a.out) if a.out else config.LAPS_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Synthetic dataset: {len(df):,} laps -> {out}")


def cmd_train(a):
    from f1strategy.models.pit_model import train_and_evaluate
    from f1strategy.models.tyre_model import TyreModel
    laps = _laps(a.data)
    model, metrics, preds = train_and_evaluate(laps, a.test_year)
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.ARTIFACTS_DIR / "pit_model.joblib")
    preds.to_parquet(config.ARTIFACTS_DIR / "test_predictions.parquet", index=False)
    TyreModel.fit(laps).save(config.ARTIFACTS_DIR / "tyre_model.json")
    _write_json(metrics, "metrics.json")
    rows = {k: {m: round(v[m], 3) for m in ("pr_auc", "roc_auc", "f1", "window_hit_rate")}
            for k, v in metrics["models"].items()}
    print(pd.DataFrame(rows).T.to_string())


def cmd_backtest(a):
    from f1strategy.evaluation.backtest import run_backtest
    summary, per_race = run_backtest(_laps(a.data), a.test_year)
    _write_json(summary, "backtest.json")
    per_race.to_csv(config.ARTIFACTS_DIR / "backtest_races.csv", index=False)
    print(json.dumps(summary, indent=2, default=float))


def cmd_report(a):
    from f1strategy.evaluation.report import make_all
    from f1strategy.models.tyre_model import TyreModel
    with open(config.ARTIFACTS_DIR / "metrics.json") as f:
        metrics = json.load(f)
    preds = pd.read_parquet(config.ARTIFACTS_DIR / "test_predictions.parquet")
    tyre = TyreModel.load(config.ARTIFACTS_DIR / "tyre_model.json")
    out = config.ROOT / "docs" / "figures"
    make_all(preds, metrics, tyre, out, a.circuit)
    print(f"Figures -> {out}")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="f1strategy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ingest")
    p.add_argument("--years", type=int, nargs="+", default=[2019, 2024], help="first and last season")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("synth")
    p.add_argument("--out")
    p.add_argument("--seed", type=int, default=7)
    for name in ("train", "backtest", "all"):
        p = sub.add_parser(name)
        p.add_argument("--test-year", type=int, default=2024)
        p.add_argument("--data", help="lap table parquet (default data/laps.parquet)")
        p.add_argument("--circuit", help="circuit for the degradation figure")
    p = sub.add_parser("report")
    p.add_argument("--circuit")
    a = ap.parse_args(argv)
    if a.cmd == "all":
        cmd_train(a)
        cmd_backtest(a)
        cmd_report(a)
    else:
        {"ingest": cmd_ingest, "synth": cmd_synth, "train": cmd_train,
         "backtest": cmd_backtest, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
