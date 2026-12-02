"""F1 Strategy Engine - Streamlit front end.

Loads trained artifacts from ./artifacts when present (run `python -m f1strategy all`).
Without them it runs in demo mode on synthetic races so the app always starts.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from app_ui.theme import COLORS, TYRE_COLORS, apply_theme
from f1strategy import config
from f1strategy.data.clean import add_flags
from f1strategy.models.pit_model import fit_quick
from f1strategy.models.tyre_model import Estimate, TyreModel
from f1strategy.sim.simulator import Strategy, draw_scenario, optimise, race_times, summarise

st.set_page_config(page_title="F1 Strategy Engine", layout="wide", page_icon="🏎️")
apply_theme()
ART = config.ARTIFACTS_DIR


# ----------------------------------------------------------------------------- loading
@st.cache_data(show_spinner="Loading laps...")
def load_laps() -> tuple[pd.DataFrame, bool]:
    if config.LAPS_PATH.exists():
        return pd.read_parquet(config.LAPS_PATH), False
    synth = config.DATA_DIR / "synthetic_laps.parquet"
    if synth.exists():
        return pd.read_parquet(synth), True
    from f1strategy.data.synthetic import generate_dataset
    return generate_dataset(), True


@st.cache_resource(show_spinner="Loading models...")
def load_models(_laps: pd.DataFrame, demo: bool):
    pit_path, tyre_path = ART / "pit_model.joblib", ART / "tyre_model.json"
    if pit_path.exists() and tyre_path.exists():
        return joblib.load(pit_path), TyreModel.load(tyre_path)
    return fit_quick(_laps), TyreModel.fit(_laps)


@st.cache_data(show_spinner="Scoring race...")
def score_race(race_laps: pd.DataFrame, _model, race_id: str) -> pd.DataFrame:
    feat = _model.predict_proba(race_laps)
    return feat


@st.cache_data(show_spinner="Simulating thousands of races...")
def run_optimiser(circuit: str, laps: int, sc_mult: float, pit_loss: float, max_stops: int,
                  _tyre: TyreModel):
    p = _tyre.params(circuit)
    p = replace(p, laps=laps, sc_hazard=p.sc_hazard * sc_mult,
                pit_loss=Estimate(pit_loss, p.pit_loss.se))
    res = optimise(p, max_stops=max_stops, n_screen=250, n_final=2000, top_k=10)
    sims = race_times(res["_obj"].tolist()[:6], p, draw_scenario(p, 2000, seed=99))
    return res, sims, p


def plot_layout(fig, title, height=360, ytitle=None, xtitle=None):
    fig.update_layout(
        title=dict(text=title, x=0, font=dict(size=15, color=COLORS["text"])),
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=COLORS["text_muted"], family="Inter"), margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified", legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
        xaxis=dict(gridcolor=COLORS["grid"], zeroline=False, title=xtitle),
        yaxis=dict(gridcolor=COLORS["grid"], zeroline=False, title=ytitle),
    )
    return fig


# ----------------------------------------------------------------------------- tabs
def tab_pit_wall(laps, pit_model):
    races = (laps[["Year", "Round", "EventName", "RaceId"]].drop_duplicates()
             .sort_values(["Year", "Round"], ascending=[False, True]))
    c1, c2, c3 = st.columns([1, 2, 1])
    year = c1.selectbox("Season", sorted(races["Year"].unique(), reverse=True))
    r = races[races["Year"] == year]
    event = c2.selectbox("Grand Prix", r["EventName"].tolist())
    race_id = r.loc[r["EventName"] == event, "RaceId"].iloc[0]
    race = laps[laps["RaceId"] == race_id]
    feat = score_race(race, pit_model, race_id)
    drivers = (feat.sort_values("LapNumber").groupby("Driver")["Position"].last()
               .sort_values().index.tolist())
    driver = c3.selectbox("Driver", drivers)
    d = feat[feat["Driver"] == driver].sort_values("LapNumber")

    stops = d.loc[d["IsInLap"], "LapNumber"].tolist()
    flagged = d.loc[d["PitCall"] == 1, "LapNumber"] + 1     # call made on lap N is for lap N+1
    hits = sum(any(0 <= s - f <= 2 for f in flagged) for s in stops)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Actual stops", len(stops), help="Laps on which the driver entered the pit lane")
    m2.metric("Stops called 0-2 laps ahead", f"{hits}/{len(stops)}" if stops else "-")
    m3.metric("Peak pit probability", f"{d['PitProbability'].max():.0%}")
    m4.metric("Decision threshold", f"{pit_model.threshold:.2f}",
              help="Tuned on out-of-fold training predictions to maximise F1")

    fig = go.Figure()
    neutral = d.loc[(d["IsSC"] == 1) | (d["IsVSC"] == 1), "LapNumber"]
    for lap in neutral:
        fig.add_vrect(x0=lap - 0.5, x1=lap + 0.5, fillcolor=COLORS["accent_yellow"], opacity=0.12, line_width=0)
    fig.add_trace(go.Scatter(x=d["LapNumber"] + 1, y=d["PitProbability"], mode="lines",
                             line=dict(color=COLORS["accent_green"], width=2), name="P(pit on this lap)",
                             hovertemplate="Lap %{x}: %{y:.0%}<extra></extra>"))
    fig.add_hline(y=pit_model.threshold, line=dict(color=COLORS["text_muted"], dash="dot", width=1))
    for s in stops:
        fig.add_vline(x=s, line=dict(color=COLORS["accent_red"], width=2))
    fig.add_trace(go.Scatter(x=stops, y=[1.02] * len(stops), mode="markers", name="Actual stop",
                             marker=dict(symbol="triangle-down", size=11, color=COLORS["accent_red"])))
    plot_layout(fig, f"{driver}: pit-call probability (shaded = SC / VSC)", ytitle="Probability", xtitle="Lap")
    fig.update_yaxes(range=[0, 1.08], tickformat=".0%")
    st.plotly_chart(fig, width="stretch")

    col_a, col_b = st.columns([3, 2])
    with col_a:
        fig2 = go.Figure()
        for comp, g in d.groupby("Compound"):
            fig2.add_trace(go.Scatter(
                x=g["LapNumber"], y=g["LapTimeSeconds"], mode="markers", name=comp.title(),
                marker=dict(size=8, color=TYRE_COLORS.get(comp, "#888"), line=dict(width=1, color=COLORS["bg"])),
                hovertemplate="Lap %{x}<br>%{y:.3f}s<extra>" + comp.title() + "</extra>"))
        med = d["LapTimeSeconds"].median()
        plot_layout(fig2, "Lap times by compound", ytitle="Lap time (s)", xtitle="Lap")
        fig2.update_yaxes(range=[med - 4, med + 8])
        st.plotly_chart(fig2, width="stretch")
    with col_b:
        lap = st.slider("Explain the call made at the end of lap", int(d["LapNumber"].min()),
                        int(d["LapNumber"].max()) - 1, int(d.loc[d["PitProbability"].idxmax(), "LapNumber"]))
        row = d[d["LapNumber"] == lap]
        contrib = pit_model.explain(row).iloc[0]
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index[:8])[::-1]
        fig3 = go.Figure(go.Bar(
            x=top.values, y=top.index, orientation="h",
            marker_color=[COLORS["accent_red"] if v > 0 else COLORS["accent_blue"] for v in top.values],
            customdata=row[top.index].iloc[0].round(2).astype(str).values,
            hovertemplate="%{y} = %{customdata}<br>effect %{x:+.2f} log-odds<extra></extra>"))
        plot_layout(fig3, f"Why {row['PitProbability'].iloc[0]:.0%} on lap {lap + 1}? (SHAP)",
                    height=360, xtitle="← stay out    push to pit →")
        fig3.update_layout(hovermode="closest")
        st.plotly_chart(fig3, width="stretch")


def tab_strategy(tyre: TyreModel):
    circuits = sorted(tyre.circuits)
    c1, c2, c3, c4 = st.columns(4)
    circuit = c1.selectbox("Circuit", circuits)
    p0 = tyre.params(circuit)
    laps = c2.number_input("Race laps", 30, 90, int(p0.laps))
    sc_mult = c3.slider("Safety-car likelihood", 0.0, 3.0, 1.0, 0.25,
                        help=f"Multiplier on the historical hazard ({p0.sc_hazard:.1%} per lap)")
    pit_loss = c4.slider("Pit-lane loss (s)", 15.0, 35.0, float(round(p0.pit_loss.mean, 1)), 0.5)
    max_stops = st.radio("Consider up to", [1, 2, 3], index=1, horizontal=True,
                         format_func=lambda k: f"{k} stop" + ("s" if k > 1 else ""))
    res, sims, p = run_optimiser(circuit, int(laps), sc_mult, pit_loss, max_stops, tyre)

    best = res.iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recommended", " → ".join(c[0] for c in best["Compounds"].split("-")),
              help=best["Compounds"].replace("-", " → ").title())
    m2.metric("Box on lap", ", ".join(map(str, best["PitLaps"])))
    m3.metric("Wins the Monte Carlo", f"{best['ProbFastest']:.0%}",
              help="Share of simulated races in which this plan is fastest of the shortlist")
    m4.metric("Margin to 2nd plan", f"{res.iloc[1]['DeltaToBest']:.1f}s" if len(res) > 1 else "-")

    left, right = st.columns([3, 2])
    with left:
        fig = go.Figure()
        top = res.head(6)
        base = sims.min(axis=1, keepdims=True)
        for i, row in top.iterrows():
            fig.add_trace(go.Box(x=sims[:, i] - base[:, 0], name=row["Strategy"], boxpoints=False,
                                 marker_color=COLORS["accent_blue"] if i else COLORS["accent_green"],
                                 line_width=1.5))
        plot_layout(fig, "Time lost vs the best plan in each simulated race", height=380,
                    xtitle="Seconds behind the best plan of that simulation")
        fig.update_layout(showlegend=False, hovermode="closest")
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = go.Figure()
        for _, row in res.head(5).iloc[::-1].iterrows():
            edges = [0] + list(row["PitLaps"]) + [laps]
            for comp, a, b in zip(row["Compounds"].split("-"), edges[:-1], edges[1:]):
                fig.add_trace(go.Bar(x=[b - a], y=[row["Strategy"]], base=a, orientation="h",
                                     marker=dict(color=TYRE_COLORS[comp], line=dict(color=COLORS["bg"], width=2)),
                                     hovertemplate=f"{comp.title()}: laps {a + 1}-{b}<extra></extra>",
                                     showlegend=False))
        plot_layout(fig, "Stint plans", height=380, xtitle="Lap")
        fig.update_layout(barmode="overlay", hovermode="closest")
        st.plotly_chart(fig, width="stretch")

    show = res.drop(columns=["_obj", "PitLaps", "Compounds"]).head(10).copy()
    show["ProbFastest"] = (show["ProbFastest"] * 100).round(1).astype(str) + "%"
    st.dataframe(show.round(2), width="stretch", hide_index=True)

    with st.expander("Test your own strategy"):
        cc1, cc2 = st.columns(2)
        comps_txt = cc1.text_input("Compounds in order (S / M / H)", "M, H")
        stops_txt = cc2.text_input("Pit laps (comma separated)", str(laps // 2))
        names = {"S": "SOFT", "M": "MEDIUM", "H": "HARD"}
        try:
            comps = [names[c.strip().upper()[0]] for c in comps_txt.split(",") if c.strip()]
            mine = Strategy(tuple(comps), tuple(int(x) for x in stops_txt.split(",") if x.strip()))
        except (KeyError, ValueError):
            st.error("Use S, M or H for compounds and whole numbers for pit laps.")
            return
        if not mine.is_legal(int(laps)):
            st.warning("Needs one more compound than stops, two different compounds, and stints of 5+ laps.")
        else:
            cmp = summarise([res.iloc[0]["_obj"], mine], p, draw_scenario(p, 3000, seed=5))
            delta = cmp.set_index("Strategy").loc[mine.label, "ExpectedTime"] - cmp["ExpectedTime"].min()
            st.write(f"Your plan **{mine.label}** is expected to be **{delta:.1f}s** "
                     f"{'slower than' if delta > 0.05 else 'level with'} the recommended plan.")


def tab_tyres(tyre: TyreModel):
    circuit = st.selectbox("Circuit ", sorted(tyre.circuits), key="tyre_circuit")
    p = tyre.params(circuit)
    age = np.arange(1, 41)
    fig = go.Figure()
    for comp in config.DRY_COMPOUNDS:
        d, o = p.deg[comp], p.offset.get(comp)
        mean = o.mean + d.mean * age
        band = 2 * np.sqrt(o.se ** 2 + (d.se * age) ** 2)
        color = TYRE_COLORS[comp]
        fig.add_trace(go.Scatter(x=np.r_[age, age[::-1]], y=np.r_[mean + band, (mean - band)[::-1]],
                                 fill="toself", fillcolor=color, opacity=0.15, line_width=0,
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=age, y=mean, name=f"{comp.title()} ({d.mean:.3f} ± {2 * d.se:.3f} s/lap)",
                                 line=dict(color=color, width=2.5),
                                 hovertemplate="Age %{x}: %{y:+.2f}s<extra>" + comp.title() + "</extra>"))
    plot_layout(fig, f"{circuit}: lap-time cost of tyre age, vs a new Medium (95% band)",
                height=420, xtitle="Tyre age (laps)", ytitle="Seconds (fuel-corrected)")
    st.plotly_chart(fig, width="stretch")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pit-lane loss", f"{p.pit_loss.mean:.1f}s")
    c2.metric("Stop cost under SC/VSC", f"{p.neutral_pit_factor:.0%} of green")
    c3.metric("SC/VSC per race (expected)", f"{p.sc_hazard * p.laps:.2f}")
    c4.metric("Races in sample", p.n_races)
    st.caption("Stint slopes are pooled per circuit with a random-effects model, then shrunk towards "
               "the all-circuit compound average, so circuits with few races borrow strength from the rest.")


def tab_report():
    mpath = ART / "metrics.json"
    if not mpath.exists():
        st.info("Run `python -m f1strategy all --test-year 2024` to produce the evaluation report.")
        return
    metrics = json.loads(mpath.read_text())
    st.markdown(f"**Pit-call model**, trained on {metrics['train_years']}, tested on the full "
                f"**{metrics['test_year']}** season ({metrics['n_test_races']} races, "
                f"{metrics['n_test_rows']:,} driver-laps).")
    rows = []
    for name, m in metrics["models"].items():
        rows.append({"Model": name.replace("_", " ").title(), "PR-AUC": m["pr_auc"], "ROC-AUC": m["roc_auc"],
                     "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"],
                     "Stops called 0-2 laps early": m["window_hit_rate"],
                     "False alarms / driver-race": m["false_flags_per_driver_race"]})
    st.dataframe(pd.DataFrame(rows).round(3), hide_index=True, width="stretch")
    ci = metrics.get("pr_auc_95ci_by_race_bootstrap")
    if ci:
        lo, hi = ci["xgboost"]
        dlo, dhi = ci["xgboost_minus_logreg"]
        st.caption(f"XGBoost PR-AUC 95% CI {lo:.3f}–{hi:.3f}; advantage over logistic regression "
                   f"{dlo:+.3f} to {dhi:+.3f} (bootstrap over whole races).")
    if metrics.get("ablation"):
        st.markdown("**Ablation**: PR-AUC lost when each feature group is removed")
        ab = pd.DataFrame(metrics["ablation"]).T.sort_values("pr_auc_drop", ascending=False)
        st.dataframe(ab.round(3), width="stretch")
    bpath = ART / "backtest.json"
    if bpath.exists():
        b = json.loads(bpath.read_text())
        st.markdown("**Tyre model**: mean absolute error predicting held-out stint lap times (s)")
        st.dataframe(pd.DataFrame([b["tyre_lap_time_mae_s"]]).round(3), hide_index=True)
        if b.get("strategy"):
            st.markdown("**Strategy optimiser vs what the top 10 actually did**")
            s = b["strategy"]
            st.dataframe(pd.DataFrame({k: v for k, v in s.items() if isinstance(v, dict)}).T.round(2),
                         width="stretch")
    figs = Path(config.ROOT / "docs" / "figures")
    cols = st.columns(3)
    for col, name in zip(cols, ["pr_curve.png", "shap_importance.png", "tyre_degradation.png"]):
        if (figs / name).exists():
            col.image(str(figs / name), width="stretch")


def tab_track():
    path = config.ROOT / "static" / "track_visualizer.html"
    if path.exists():
        if hasattr(st, "iframe"):          # Streamlit >= 1.52
            st.iframe(path, height=620)
        else:
            components.html(path.read_text(), height=620, scrolling=True)
    else:
        st.info("3D track visualizer not found.")


# ----------------------------------------------------------------------------- main
def main():
    st.markdown("""
    <div style="text-align:center;padding:10px 0 0 0;">
      <div class="main-title">F1 Strategy Engine</div>
      <div class="subtitle">Pit-call prediction · Tyre degradation · Monte Carlo race strategy</div>
    </div>""", unsafe_allow_html=True)
    laps, demo = load_laps()
    laps = add_flags(laps)
    if demo:
        st.info("Demo mode: showing synthetic races. Run `python -m f1strategy ingest` and "
                "`python -m f1strategy all` to use real FastF1 data.", icon="ℹ️")
    pit_model, tyre = load_models(laps, demo)
    t1, t2, t3, t4, t5 = st.tabs(["Pit Wall", "Strategy Lab", "Tyre Model", "Model Report", "3D Track"])
    with t1:
        tab_pit_wall(laps, pit_model)
    with t2:
        tab_strategy(tyre)
    with t3:
        tab_tyres(tyre)
    with t4:
        tab_report()
    with t5:
        tab_track()


main()
