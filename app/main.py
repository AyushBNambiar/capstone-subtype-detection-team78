"""Gradio front end for the methylation subtype demo.

Wiring only -- loading lives in app/data.py, formatting in app/panels.py.

Run from the repo root:  python3 -m app.main
"""
from __future__ import annotations

import gradio as gr

from app import data, panels

HEADER = """
# Thyroid PTC subtype — methylation branch

`394,337 probes, zero-padded to 485,577 → frozen pan-cancer 1D-CNN → PCA(50) → Dense(16) → softmax`

**Methylation branch only — the image branch model is still pending.**
Predictions are precomputed on the 92-sample held-out test set and shown as
MC Dropout means over 50 stochastic passes.
"""

CAVEATS = """
### Caveats

- Predictions are **precomputed**, not run live. Regenerate them with
  `step14_mc_dropout_true_holdout.py` if the model changes.
- The per-sample predictions here are **MC Dropout** (mean of 50 passes),
  which scores MCC 0.5591. The 0.5831 headline in the README is **standard
  inference** with dropout off; per-sample probabilities for that path were
  never saved. Both are listed above, separately labelled.
- The confident/flagged split is real but **46% of cases get flagged**, and
  the confident-subset MCC is 0.74 — not the 0.89 originally reported, which
  was computed in-sample on training data.
- The image branch has no trained model, so no morphological evidence is
  shown and no fusion is performed.
- The 0.1 uncertainty threshold used to split confident vs. flagged samples
  is the mean uncertainty of these same 92 samples (see
  `step14_mc_dropout_true_holdout.py:137`): the split rule was fixed in
  advance, but the threshold value was derived from, and is evaluated on,
  the same held-out set.
"""


def build_demo() -> gr.Blocks:
    predictions = data.load_predictions()
    result = data.load_results()

    with gr.Blocks(title="PTC subtype — methylation demo") as demo:
        gr.Markdown(HEADER)

        if predictions is None:
            gr.Markdown(panels.MISSING_DATA_BANNER)
            return demo

        tiers = data.load_escalation_tiers()
        metrics = data.cohort_metrics(result)
        threshold = metrics["uncertainty_threshold"]
        choices = data.sample_choices(predictions)

        def show(sample_index: int, k: int):
            row = data.get_sample(predictions, int(sample_index))
            top = data.top_probes_for_sample(int(sample_index), int(k))
            band = data.band_for_sample(predictions, int(sample_index))
            position = data.cohort_position(predictions, int(sample_index))
            return (
                panels.prediction_card(row),
                panels.confidence_line(row, threshold),
                panels.calibration_line(band, position),
                panels.ig_figure(top),
                panels.tier_note(tiers.get(int(sample_index))),
            )

        with gr.Tab("Sample"):
            with gr.Row():
                with gr.Column(scale=1):
                    dropdown = gr.Dropdown(
                        choices=choices,
                        value=choices[0][1],
                        label="Held-out sample",
                        info="92 samples the model never saw during training",
                    )
                    top_k = gr.Slider(
                        5, 40, value=15, step=5,
                        label="Probes shown in the attribution chart",
                    )
                with gr.Column(scale=2):
                    card = gr.Markdown()
                    confidence = gr.Markdown()
                    calibration = gr.Markdown()
                    ig_plot = gr.Plot()
                    tier = gr.Markdown()

            outputs = [card, confidence, calibration, ig_plot, tier]
            for control in (dropdown, top_k):
                control.change(show, [dropdown, top_k], outputs)
            demo.load(show, [dropdown, top_k], outputs)

        with gr.Tab("Cohort"):
            gr.Markdown(
                f"### Held-out test set — {metrics['n_test']} samples"
            )
            gr.Dataframe(panels.cohort_table(metrics), interactive=False)
            gr.Markdown(
                "### Does the confidence signal hold up?\n\n"
                f"Uncertainty threshold {threshold:g}; "
                f"{metrics['n_flagged']} of {metrics['n_test']} samples "
                f"({metrics['frac_flagged']:.0%}) are flagged for review."
            )
            gr.Dataframe(panels.subset_table(metrics), interactive=False)
            with gr.Row():
                gr.Plot(panels.confusion_figure(
                    metrics["mc_dropout"]["confusion_matrix"],
                    "MC Dropout — all 92 samples"))
                gr.Plot(panels.confusion_figure(
                    metrics["confident"]["confusion_matrix"],
                    f"Confident subset (n={metrics['confident']['n']})"))
            gr.Markdown(CAVEATS)

    return demo


if __name__ == "__main__":
    build_demo().launch()
