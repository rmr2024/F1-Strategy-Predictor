"""Pit-call model: P(driver pits at the end of the next lap | state at end of this lap).

Evaluation protocol
-------------------
* Train on seasons before ``test_year``; the whole ``test_year`` season is held out.
* Inside the training seasons, 5-fold GroupKFold by race gives out-of-fold
  predictions used to choose the decision threshold (never the test set).
* Metrics: PR-AUC (main metric: ~3% positives), ROC-AUC, Brier score,
  precision / recall / F1 at the tuned threshold, and a strategy-level
  "pit window hit rate": share of real stops the model flagged 0-2 laps early.
* Compared against two baselines: a tyre-age rule and logistic regression.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from f1strategy.data.clean import add_flags
from f1strategy.features import FEATURE_GROUPS, FEATURES, FeatureBuilder, make_xy

XGB_PARAMS = dict(
    n_estimators=500, learning_rate=0.03, max_depth=4, min_child_weight=10,
    subsample=0.8, colsample_bytree=0.8, reg_lambda=2.0,
    eval_metric="aucpr", tree_method="hist", random_state=42, n_jobs=-1,
)


def make_xgb() -> xgb.XGBClassifier:
    # No class re-weighting: keeps probabilities calibrated; imbalance is handled by
    # choosing the threshold on out-of-fold predictions.
    return xgb.XGBClassifier(**XGB_PARAMS)


def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))


def tyre_age_rule(meta: pd.DataFrame) -> np.ndarray:
    """Baseline a strategist might sketch: pit when the tyre reaches its typical stint length,
    a bit earlier under a safety car. Returns a score in [0, 1]."""
    score = meta["TyreLifeRatio"].to_numpy() + 0.3 * meta[["IsSC", "IsVSC"]].max(axis=1).to_numpy()
    return np.clip(score - 0.5, 0, 1)


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    return float(thr[np.nanargmax(f1[:-1])])


def window_hit_rate(meta: pd.DataFrame, pred: np.ndarray, early: int = 2) -> dict:
    """For each real stop, did the model raise a flag on the lap before, or up to `early` laps earlier?

    Rows are 'end of lap N -> pit at end of lap N+1', so a real stop on in-lap K
    corresponds to the target row N=K-1; a hit is any flag on rows K-1-early .. K-1.
    """
    m = meta[["RaceId", "Driver", "LapNumber"]].copy()
    m["flag"] = pred.astype(bool)
    m["y"] = meta["PitNextLap"].to_numpy().astype(bool)
    hits, total, false_flags, stints = 0, 0, 0, 0
    for _, g in m.groupby(["RaceId", "Driver"], sort=False):
        flagged_laps = set(g.loc[g["flag"], "LapNumber"])
        stop_laps = g.loc[g["y"], "LapNumber"].tolist()
        for s in stop_laps:
            total += 1
            hits += any((s - k) in flagged_laps for k in range(early + 1))
        near = {s - k for s in stop_laps for k in range(early + 1)}
        false_flags += len(flagged_laps - near)
        stints += 1
    return {"window_hit_rate": hits / max(total, 1),
            "false_flags_per_driver_race": false_flags / max(stints, 1)}


def classification_metrics(y, p, threshold, meta) -> dict:
    pred = p >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    out = {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))),
        "threshold": float(threshold),
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-9),
        "positive_rate": float(np.mean(y)),
    }
    out.update(window_hit_rate(meta, pred))
    return out


def calibration_table(y, p, bins: int = 10) -> list[dict]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    return [{"mean_predicted": float(p[idx == b].mean()), "observed_rate": float(y[idx == b].mean()),
             "n": int((idx == b).sum())} for b in range(bins) if (idx == b).any()]


@dataclass
class PitModel:
    model: xgb.XGBClassifier
    builder: FeatureBuilder
    threshold: float
    features: list

    def predict_proba(self, laps: pd.DataFrame) -> pd.DataFrame:
        feat = self.builder.transform(laps)
        feat["PitProbability"] = self.model.predict_proba(feat[self.features].astype(float))[:, 1]
        feat["PitCall"] = (feat["PitProbability"] >= self.threshold).astype(int)
        return feat

    def explain(self, feat_rows: pd.DataFrame) -> pd.DataFrame:
        """Exact TreeSHAP contributions (log-odds) per feature, via XGBoost's built-in pred_contribs."""
        dm = xgb.DMatrix(feat_rows[self.features].astype(float), feature_names=self.features)
        contrib = self.model.get_booster().predict(dm, pred_contribs=True)
        return pd.DataFrame(contrib[:, :-1], columns=self.features, index=feat_rows.index)

    def global_importance(self, feat_rows: pd.DataFrame) -> pd.Series:
        return self.explain(feat_rows).abs().mean().sort_values(ascending=False)


def bootstrap_pr_auc(y, scores: dict, races: np.ndarray, n_boot: int = 500, seed: int = 0) -> dict:
    """95% CIs from resampling whole test races (laps within a race are not independent)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(races)
    idx_by_race = {r: np.flatnonzero(races == r) for r in uniq}
    draws = {k: [] for k in scores}
    diff = []
    for _ in range(n_boot):
        idx = np.concatenate([idx_by_race[r] for r in rng.choice(uniq, len(uniq))])
        if y[idx].sum() == 0:
            continue
        vals = {k: average_precision_score(y[idx], s[idx]) for k, s in scores.items()}
        for k, v in vals.items():
            draws[k].append(v)
        diff.append(vals["xgboost"] - vals["logistic_regression"])
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}
    ci["xgboost_minus_logreg"] = [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]
    ci["p_xgboost_not_better"] = float(np.mean(np.array(diff) <= 0))
    return ci


def ablation(X_tr, y_tr, X_te, y_te, full_pr_auc: float) -> dict:
    """Drop one feature group at a time, retrain, and report the PR-AUC lost on the test season."""
    out = {}
    for group, cols in FEATURE_GROUPS.items():
        keep = [c for c in X_tr.columns if c not in cols]
        m = make_xgb().fit(X_tr[keep], y_tr)
        pr = float(average_precision_score(y_te, m.predict_proba(X_te[keep])[:, 1]))
        out[group] = {"pr_auc_without": pr, "pr_auc_drop": full_pr_auc - pr}
    return out


def _oof(model_fn, X, y, groups, n_splits=5) -> np.ndarray:
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = model_fn()
        m.fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    return oof


def out_of_fold_features(laps: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Training features where each race's stint-length prior is fitted on *other* races only,
    so a race's own pit laps never leak into its ExpectedStint feature."""
    parts = []
    n_splits = min(n_splits, laps["RaceId"].nunique())
    for tr, va in GroupKFold(n_splits=n_splits).split(laps, groups=laps["RaceId"]):
        builder = FeatureBuilder().fit(laps.iloc[tr])
        parts.append(builder.transform(laps.iloc[va]))
    return pd.concat(parts, ignore_index=True)


def train_and_evaluate(laps: pd.DataFrame, test_year: int) -> tuple[PitModel, dict, pd.DataFrame]:
    laps = add_flags(laps)
    train_laps = laps[laps["Year"] < test_year]
    test_laps = laps[laps["Year"] == test_year]
    if train_laps.empty or test_laps.empty:
        raise ValueError(f"Need seasons before and equal to {test_year}; have {sorted(laps['Year'].unique())}")

    builder = FeatureBuilder().fit(train_laps)
    feat_tr = out_of_fold_features(train_laps)
    feat_te = builder.transform(test_laps)
    X_tr, y_tr, meta_tr = make_xy(feat_tr)
    X_te, y_te, meta_te = make_xy(feat_te)
    groups = meta_tr["RaceId"].to_numpy()

    oof_xgb = _oof(make_xgb, X_tr, y_tr, groups)
    oof_lr = _oof(make_logreg, X_tr, y_tr, groups)
    thr_xgb = best_threshold(y_tr.to_numpy(), oof_xgb)
    thr_lr = best_threshold(y_tr.to_numpy(), oof_lr)
    rule_tr = tyre_age_rule(meta_tr)
    thr_rule = best_threshold(y_tr.to_numpy(), rule_tr)

    final = make_xgb().fit(X_tr, y_tr)
    lr = make_logreg().fit(X_tr, y_tr)
    p_xgb = final.predict_proba(X_te)[:, 1]
    p_lr = lr.predict_proba(X_te)[:, 1]
    p_rule = tyre_age_rule(meta_te)
    yt = y_te.to_numpy()

    pit_model = PitModel(final, builder, thr_xgb, list(FEATURES))
    importance = pit_model.global_importance(meta_te.sample(min(len(meta_te), 5000), random_state=0))

    metrics = {
        "test_year": test_year,
        "train_years": sorted(int(y) for y in train_laps["Year"].unique()),
        "n_train_rows": int(len(y_tr)), "n_test_rows": int(len(yt)),
        "n_test_races": int(meta_te["RaceId"].nunique()),
        "models": {
            "xgboost": classification_metrics(yt, p_xgb, thr_xgb, meta_te),
            "logistic_regression": classification_metrics(yt, p_lr, thr_lr, meta_te),
            "tyre_age_rule": classification_metrics(yt, p_rule, thr_rule, meta_te),
        },
        "cv_pr_auc_xgboost": float(average_precision_score(y_tr, oof_xgb)),
        "pr_auc_95ci_by_race_bootstrap": bootstrap_pr_auc(
            yt, {"xgboost": p_xgb, "logistic_regression": p_lr, "tyre_age_rule": p_rule},
            meta_te["RaceId"].to_numpy()),
        "ablation": ablation(X_tr, y_tr, X_te, y_te, float(average_precision_score(yt, p_xgb))),
        "calibration_xgboost": calibration_table(yt, p_xgb),
        "shap_importance": {k: float(v) for k, v in importance.head(15).items()},
    }
    preds = meta_te[["RaceId", "Circuit", "Driver", "LapNumber", "PitNextLap"]].copy()
    preds["p_xgboost"], preds["p_logreg"], preds["p_rule"] = p_xgb, p_lr, p_rule

    # Refit on every season (including the test one) for use in the app.
    builder_all = FeatureBuilder().fit(laps)
    X_all, y_all, _ = make_xy(out_of_fold_features(laps))
    deploy = PitModel(make_xgb().fit(X_all, y_all), builder_all, thr_xgb, list(FEATURES))
    return deploy, metrics, preds


def fit_quick(laps: pd.DataFrame, threshold: float = 0.2) -> PitModel:
    """Fit a deployable model without the evaluation loop (used by the app's demo mode)."""
    laps = add_flags(laps)
    builder = FeatureBuilder().fit(laps)
    X, y, _ = make_xy(builder.transform(laps))
    return PitModel(make_xgb().fit(X, y), builder, threshold, list(FEATURES))
