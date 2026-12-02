"""Static figures for the README (written to docs/figures)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from f1strategy.models.tyre_model import TyreModel  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MODEL_COLORS = {"p_xgboost": "#257de0", "p_logreg": "#f47230", "p_rule": "#00b894"}
MODEL_NAMES = {"p_xgboost": "XGBoost", "p_logreg": "Logistic regression", "p_rule": "Tyre-age rule"}
COMPOUND_COLORS = {"SOFT": "#ec4647", "MEDIUM": "#d28e05", "HARD": "#666666"}


def _style(ax, title):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pr_curve(preds: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    y = preds["PitNextLap"].to_numpy()
    for col, color in MODEL_COLORS.items():
        p, r, _ = precision_recall_curve(y, preds[col])
        ax.plot(r, p, color=color, linewidth=2, label=MODEL_NAMES[col])
    ax.axhline(y.mean(), color=MUTED, linewidth=1, linestyle="--")
    ax.text(0.5, y.mean() + 0.01, f"pit base rate {y.mean():.1%}", color=MUTED, fontsize=8, ha="center", va="bottom")
    ax.set_xlabel("Recall", color=MUTED)
    ax.set_ylabel("Precision", color=MUTED)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    _style(ax, "Pit next lap: precision-recall on the held-out season")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def shap_bar(importance: dict, out: Path):
    s = pd.Series(importance).sort_values()
    fig, ax = plt.subplots(figsize=(6.4, 4.6), dpi=150)
    ax.barh(s.index, s.values, color="#257de0", height=0.6)
    ax.set_xlabel("Mean |SHAP| (log-odds)", color=MUTED)
    _style(ax, "What drives the pit call (held-out season)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def deg_curves(model: TyreModel, circuit: str, out: Path, stint: int = 35):
    p = model.params(circuit)
    age = np.arange(1, stint + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for comp, color in COMPOUND_COLORS.items():
        if comp not in p.deg:
            continue
        d, o = p.deg[comp], p.offset.get(comp)
        mean = (o.mean if o else 0) + d.mean * age
        band = 2 * np.sqrt((o.se if o else 0) ** 2 + (d.se * age) ** 2)
        ax.plot(age, mean, color=color, linewidth=2)
        ax.fill_between(age, mean - band, mean + band, color=color, alpha=0.15, linewidth=0)
        ax.text(age[-1] + 0.5, mean[-1], f"{comp.title()}  {d.mean:.3f} s/lap", color=TEXT,
                fontsize=8, va="center")
    ax.set_xlim(1, stint + 11)
    ax.set_xticks(range(5, stint + 1, 5))
    ax.set_xlabel("Tyre age (laps)", color=MUTED)
    ax.set_ylabel("Lap time vs new Medium (s, fuel-corrected)", color=MUTED)
    _style(ax, f"Tyre degradation at {circuit} (band = 95% interval)")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def make_all(preds: pd.DataFrame, metrics: dict, tyre: TyreModel, out_dir: Path, circuit: str | None = None):
    out_dir.mkdir(parents=True, exist_ok=True)
    pr_curve(preds, out_dir / "pr_curve.png")
    shap_bar(metrics["shap_importance"], out_dir / "shap_importance.png")
    circuit = circuit or max(tyre.circuits.values(), key=lambda c: c.n_races).circuit
    deg_curves(tyre, circuit, out_dir / "tyre_degradation.png")
