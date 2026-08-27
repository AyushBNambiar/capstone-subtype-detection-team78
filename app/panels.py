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

_FV = "#c2410c"   # toward fvPTC
_CV = "#1d4ed8"   # toward cvPTC


def prediction_card(row: pd.Series) -> str:
    """Predicted subtype, probability, true subtype, and whether they match."""
    mark = "✓ correct" if bool(row["correct"]) else "✗ incorrect"
    return (
        f"### Sample #{int(row['sample_index'])}\n\n"
        f"| | |\n|---|---|\n"
        f"| **Predicted** | **{row['pred_subtype']}** |\n"
        f"| P(fvPTC) | {row['prob_fvptc']:.1%} |\n"
        f"| True subtype | {row['true_subtype']} |\n"
        f"| Outcome | {mark} |\n"
    )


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
    """Signed attribution per probe, split by direction.

    Most important probe on top, so the chart reads downward in rank order.
    """
    fig = go.Figure()
    for direction, colour in (("toward fvPTC", _FV), ("toward cvPTC", _CV)):
        subset = df[df["direction"] == direction]
        fig.add_bar(
            x=subset["ig_value"],
            y=subset["probe_id"],
            name=direction,
            orientation="h",
            marker_color=colour,
        )
    fig.update_layout(
        title="Integrated Gradients attribution (class = fvPTC)",
        xaxis_title="signed attribution",
        yaxis_title=None,
        yaxis=dict(autorange="reversed",
                   categoryorder="array",
                   categoryarray=list(df["probe_id"])),
        barmode="relative",
        height=max(320, 22 * len(df)),
        margin=dict(l=110, r=20, t=50, b=40),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def confusion_figure(matrix: list[list[int]], title: str) -> go.Figure:
    """Confusion matrix heatmap, rows = true, cols = predicted."""
    labels = [data.SUBTYPES[i] for i in sorted(data.SUBTYPES)]
    fig = go.Figure(go.Heatmap(
        z=matrix,
        x=[f"pred {l}" for l in labels],
        y=[f"true {l}" for l in labels],
        text=matrix,
        texttemplate="%{text}",
        colorscale="Blues",
        showscale=False,
    ))
    fig.update_layout(
        title=title,
        yaxis=dict(autorange="reversed"),
        height=320,
        margin=dict(l=80, r=20, t=50, b=40),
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
