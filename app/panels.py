"""Display formatting for the methylation demo.

Pure functions: a row or frame in, a markdown string or plotly figure out.
No file I/O and no Gradio import, so every panel is unit-testable.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from app import data

#: Shown in place of the sample panel when the source data is absent.
MISSING_DATA_BANNER = (
    "### Demo data not found\n\n"
    "`code/thyroid/mc_dropout_true_holdout_result.json` is missing.\n\n"
    "Regenerate it on the machine holding the model artifacts:\n\n"
    "```bash\n"
    "PYTHONPATH=code python code/scripts/step14_mc_dropout_true_holdout.py\n"
    "```"
)

#: Diverging pair for signed attribution. These exact steps pass all six
#: palette checks on BOTH the light (#fcfcfb) and dark (#1a1a19) chart
#: surfaces, so one figure serves either Gradio theme. Worst-case CVD
#: separation is dE 19.2 (protan) against a target of 8. The previous
#: #1d4ed8 failed contrast on the dark surface at 2.6:1.
FV_COLOUR = "#e66767"   # toward fvPTC
CV_COLOUR = "#3987e5"   # toward cvPTC
_ZERO = "#9a9a94"       # neutral midpoint / axis
_GRID = "rgba(140,140,132,0.22)"

#: Status steps, reserved. Always shipped with an icon AND a word.
_GOOD = "#0ca30c"
_BAD = "#d03b3b"

#: Sequential blue ramp for magnitude (confusion matrices).
_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#0d366b"]


def prediction_card(row: pd.Series) -> str:
    """The verdict, as a card: predicted subtype, probability bar, truth.

    The verdict chip carries an icon AND a word -- colour never carries the
    correct/incorrect distinction on its own.
    """
    ok = bool(row["correct"])
    chip_bg, chip_fg = (_GOOD, "#ffffff") if ok else (_BAD, "#ffffff")
    verdict = "\u2713 correct" if ok else "\u2717 incorrect"
    pct = float(row["prob_fvptc"])

    return f"""
<div class="pd-card">
  <div class="pd-head">
    <span class="pd-eyebrow">Sample #{int(row['sample_index'])}</span>
    <span class="pd-chip" style="background:{chip_bg};color:{chip_fg}">{verdict}</span>
  </div>
  <div class="pd-hero">{row['pred_subtype']}</div>
  <div class="pd-sub">predicted &middot; true subtype <b>{row['true_subtype']}</b></div>
  <div class="pd-barwrap" title="P(fvPTC) = {pct:.1%}">
    <div class="pd-bar" style="width:{pct*100:.1f}%"></div>
  </div>
  <div class="pd-scale"><span>P(fvPTC) 0</span><span>{pct:.1%}</span><span>1</span></div>
</div>
"""


def stat_tiles(row: pd.Series, threshold: float, band: pd.Series) -> str:
    """Three hero numbers. A single value reads better as a tile than a chart."""
    state = "Confident" if bool(row["is_confident"]) else "Flagged for review"
    state_cls = "ok" if bool(row["is_confident"]) else "warn"
    return f"""
<div class="pd-tiles">
  <div class="pd-tile">
    <div class="pd-tile-k">P(fvPTC)</div>
    <div class="pd-tile-v">{float(row['prob_fvptc']):.1%}</div>
    <div class="pd-tile-n">MC Dropout mean</div>
  </div>
  <div class="pd-tile">
    <div class="pd-tile-k">Uncertainty</div>
    <div class="pd-tile-v">{float(row['uncertainty']):.3f}</div>
    <div class="pd-tile-n"><span class="pd-dot {state_cls}"></span>{state} &middot; threshold {threshold:g}</div>
  </div>
  <div class="pd-tile">
    <div class="pd-tile-k">Band hit-rate</div>
    <div class="pd-tile-v">{float(band['accuracy']):.0%}</div>
    <div class="pd-tile-n">{int(band['n_correct'])} of {int(band['n'])} similarly scored</div>
  </div>
</div>
"""


def confidence_line(row: pd.Series, threshold: float) -> str:
    """MC Dropout uncertainty against the documented threshold."""
    if bool(row["is_confident"]):
        badge = "**Confident**"
        rel = "below"
    else:
        badge = "**Flagged for review**"
        rel = "at or above"
    return (
        f"{badge} — MC Dropout uncertainty {row['uncertainty']:.3f}, "
        f"{rel} the threshold of {threshold:g} "
        f"(std across 50 stochastic passes of the predicted class's probability)."
    )


def calibration_line(band: pd.Series, position: dict) -> str:
    """How often the held-out set was right at this confidence level.

    The probability alone does not tell a viewer how much to trust the call --
    on this cohort the model's highest fvPTC scores are its least reliable
    band. This puts the sample's own score in that context.
    """
    return (
        f"Of the **{int(band['n'])}** held-out samples scored in this range "
        f"(P(fvPTC) {band['p_min']:.3f}\u2013{band['p_max']:.3f}), "
        f"**{int(band['n_correct'])} were correct \u2014 {band['accuracy']:.0%}** "
        f"(95% CI {band['ci_lo']:.0%}\u2013{band['ci_hi']:.0%}). "
        f"This sample's uncertainty ranks **{position['uncertainty_rank']}** "
        f"of {position['n']}.\n\n"
        f"_Bands are computed on these same 92 samples, so this describes the "
        f"held-out set rather than being an independent estimate._"
    )


def tier_note(tier: dict | None) -> str:
    """How well this sample's attribution converged."""
    if tier is None:
        return "_Attribution convergence tier unavailable for this sample._"
    return (
        f"_IG convergence: **{tier['tier']}** tier, "
        f"completeness rel. error {tier['rel_err']:.4f} "
        f"over {tier['n_points']} integration points. Computed on the "
        f"deterministic (dropout-off) forward pass, not the MC Dropout mean "
        f"shown above._"
    )


def ig_figure(df: pd.DataFrame) -> go.Figure:
    """Signed attribution per probe -- a diverging encoding around zero.

    Transparent paper so the figure sits on whichever surface the theme
    paints; the palette is validated against both.
    """
    fig = go.Figure()
    for direction, colour in (("toward fvPTC", FV_COLOUR),
                              ("toward cvPTC", CV_COLOUR)):
        subset = df[df["direction"] == direction]
        fig.add_bar(
            x=subset["ig_value"],
            y=subset["probe_id"],
            name=direction,
            orientation="h",
            marker=dict(color=colour, line=dict(width=0)),
            width=0.62,
            hovertemplate="%{y}<br>attribution %{x:+.5f}<extra></extra>",
        )
    fig.update_layout(
        title=dict(text="Integrated Gradients attribution "
                        "<span style='opacity:.6'>(class = fvPTC)</span>",
                   font=dict(size=15)),
        xaxis_title=None,
        yaxis_title=None,
        yaxis=dict(autorange="reversed", categoryorder="array",
                   categoryarray=list(df["probe_id"]),
                   showgrid=False, ticksuffix="  ",
                   tickfont=dict(size=11, family="ui-monospace, SFMono-Regular, monospace")),
        xaxis=dict(gridcolor=_GRID, zerolinecolor=_ZERO, zerolinewidth=1.5,
                   showline=False, tickfont=dict(size=11)),
        barmode="relative", bargap=0.34,
        height=max(300, 24 * len(df) + 96),
        margin=dict(l=118, r=24, t=54, b=48),
        legend=dict(orientation="h", y=-0.12, x=0, font=dict(size=11)),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, ui-sans-serif, system-ui, sans-serif"),
        hoverlabel=dict(font_size=12),
    )
    return fig


def confusion_figure(matrix: list[list[int]], title: str) -> go.Figure:
    """Confusion matrix heatmap, rows = true, cols = predicted.

    Single-hue sequential ramp: magnitude, not identity.
    """
    labels = [data.SUBTYPES[i] for i in sorted(data.SUBTYPES)]
    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=[f"pred {l}" for l in labels],
        y=[f"true {l}" for l in labels],
        text=matrix,
        texttemplate="%{text}",
        textfont=dict(size=18),
        colorscale=[[i / (len(_SEQ) - 1), c] for i, c in enumerate(_SEQ)],
        showscale=False,
        xgap=3, ygap=3,
        hovertemplate="%{y} / %{x}: %{z}<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        yaxis=dict(autorange="reversed", tickfont=dict(size=12)),
        xaxis=dict(tickfont=dict(size=12)),
        height=300,
        margin=dict(l=88, r=20, t=48, b=40),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, ui-sans-serif, system-ui, sans-serif"),
    )
    return fig


def cohort_table(metrics: dict) -> pd.DataFrame:
    """Held-out metrics for both prediction paths.

    The two paths are named explicitly on every row: they produce different
    numbers and must never be read as one result.
    """
    standard = metrics["standard"]
    mc = metrics["mc_dropout"]
    return pd.DataFrame([
        {
            "Prediction path": f"MC Dropout ({metrics['n_mc_passes']} passes) — shown per sample",
            "MCC": round(mc["mcc"], 4),
            "AUC": round(mc["auc"], 4),
            "Accuracy": round(mc["acc"], 4),
            "fvPTC recall": round(mc["recall"], 4),
            "fvPTC precision": round(mc["precision"], 4),
        },
        {
            "Prediction path": "standard inference (dropout off) — as reported in the README",
            "MCC": round(standard["mcc"], 4),
            "AUC": round(standard["auc"], 4),
            "Accuracy": round(standard["accuracy"], 4),
            "fvPTC recall": None,
            "fvPTC precision": None,
        },
    ])


def subset_table(metrics: dict) -> pd.DataFrame:
    """Full set against the confident and flagged subsets."""
    rows = [("All held-out samples", metrics["n_test"], metrics["mc_dropout"])]
    rows.append(("Confident", metrics["confident"]["n"], metrics["confident"]))
    rows.append(("Flagged for review", metrics["flagged"]["n"], metrics["flagged"]))
    return pd.DataFrame([
        {
            "Subset": name,
            "n": n,
            "MCC": round(m["mcc"], 4),
            "Accuracy": round(m["acc"], 4),
            "fvPTC recall": round(m["recall"], 4),
        }
        for name, n, m in rows
    ])
