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

Methylation predictions are precomputed on the 92-sample held-out test set
and shown as MC Dropout means over 50 stochastic passes. Image-branch CV
results appear as a separate tab when their artifacts are present — no
fusion is performed between the two branches.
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



CSS = """
:root, .gradio-container {
  --pd-ink: var(--body-text-color);
  --pd-muted: var(--body-text-color-subdued);
  --pd-line: var(--border-color-primary);
  --pd-surface: var(--background-fill-secondary);
}
.gradio-container { font-family: Inter, ui-sans-serif, system-ui, sans-serif; }

.pd-card {
  border: 1px solid var(--pd-line); border-radius: 14px;
  padding: 18px 20px 16px; background: var(--pd-surface);
}
.pd-head { display:flex; align-items:center; justify-content:space-between; gap:12px; }
.pd-eyebrow {
  font-size: 11px; letter-spacing:.09em; text-transform:uppercase;
  color: var(--pd-muted); font-weight:600;
}
.pd-chip {
  font-size:12px; font-weight:650; padding:4px 11px; border-radius:999px;
  letter-spacing:.01em; white-space:nowrap;
}
.pd-hero {
  font-size: 40px; line-height:1.1; font-weight:680; margin:10px 0 2px;
  letter-spacing:-.02em; color: var(--pd-ink);
}
.pd-sub { font-size:13px; color: var(--pd-muted); margin-bottom:16px; }
.pd-barwrap {
  height:9px; border-radius:999px; background: var(--pd-line);
  overflow:hidden;
}
.pd-bar { height:100%; border-radius:999px; background:#e66767; }
.pd-scale {
  display:flex; justify-content:space-between; font-size:11px;
  color: var(--pd-muted); margin-top:6px;
}
.pd-scale span:nth-child(2) { font-weight:650; color: var(--pd-ink); }

.pd-tiles { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin-top:14px; }
.pd-tile {
  border:1px solid var(--pd-line); border-radius:12px; padding:13px 15px;
  background: var(--pd-surface);
}
.pd-tile-k {
  font-size:11px; letter-spacing:.07em; text-transform:uppercase;
  color:var(--pd-muted); font-weight:600;
}
.pd-tile-v {
  font-size:25px; font-weight:660; margin:5px 0 3px;
  letter-spacing:-.015em; color:var(--pd-ink);
}
.pd-tile-n { font-size:11.5px; color:var(--pd-muted); }
.pd-dot {
  display:inline-block; width:7px; height:7px; border-radius:999px;
  margin-right:6px; vertical-align:middle;
}
.pd-dot.ok { background:#0ca30c; }
.pd-dot.warn { background:#fab219; }

@media (max-width: 760px) { .pd-tiles { grid-template-columns:1fr; } }
"""

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    body_background_fill="*neutral_50",
    block_border_width="1px",
    block_shadow="none",
)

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
                panels.stat_tiles(row, threshold, band),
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
                    card = gr.HTML()
                    tiles = gr.HTML()
                    confidence = gr.Markdown()
                    calibration = gr.Markdown()
                    ig_plot = gr.Plot()
                    tier = gr.Markdown()

            outputs = [card, tiles, confidence, calibration, ig_plot, tier]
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

        image_metrics = data.image_branch_metrics()
        image_stages = [
            s for s in data.IMAGE_STAGES
            if s in image_metrics and image_metrics[s]["case_level"] is not None
        ]
        if image_stages:
            image_predictions = {
                s: data.load_image_case_predictions(s) for s in image_stages
            }
            with gr.Tab("Image branch"):
                with gr.Tab("Sample"):
                    gr.Markdown(
                        "Out-of-fold predictions from the confound-controlled "
                        "5-fold CV (EM-site and PairedDemoSet excluded from "
                        "train and val). Each case sits in exactly one fold's "
                        "validation split, so this is a genuine held-out call, "
                        "not in-sample."
                    )
                    with gr.Row():
                        with gr.Column(scale=1):
                            stage_choice = gr.Radio(
                                choices=[(data.IMAGE_STAGES[s], s) for s in image_stages],
                                value=image_stages[-1],
                                label="CV stage",
                            )
                            case_dropdown = gr.Dropdown(
                                choices=data.image_case_choices(image_predictions[image_stages[-1]]),
                                value=image_predictions[image_stages[-1]]["case_id"].iloc[0],
                                label="Held-out case",
                            )
                        with gr.Column(scale=2):
                            img_card = gr.HTML()
                            img_tiles = gr.HTML()
                            img_confidence = gr.Markdown()
                            img_calibration = gr.Markdown()

                    def show_image(stage: str, case_id: str):
                        df = image_predictions[stage]
                        row = data.get_case(df, case_id)
                        band = data.image_band_for_case(df, case_id)
                        position = data.image_cohort_position(df, case_id)
                        return (
                            panels.image_prediction_card(row),
                            panels.image_stat_tiles(row, band),
                            panels.image_confidence_line(row),
                            panels.image_calibration_line(band, position),
                        )

                    def switch_stage(stage: str):
                        df = image_predictions[stage]
                        choices = data.image_case_choices(df)
                        return gr.Dropdown(choices=choices, value=df["case_id"].iloc[0])

                    img_outputs = [img_card, img_tiles, img_confidence, img_calibration]
                    stage_choice.change(switch_stage, [stage_choice], [case_dropdown]).then(
                        show_image, [stage_choice, case_dropdown], img_outputs
                    )
                    case_dropdown.change(show_image, [stage_choice, case_dropdown], img_outputs)
                    demo.load(show_image, [stage_choice, case_dropdown], img_outputs)

                with gr.Tab("Cohort"):
                    gr.Dataframe(panels.image_branch_table(image_metrics), interactive=False)
                    with gr.Row():
                        for stage in image_stages:
                            gr.Plot(panels.confusion_figure(
                                image_metrics[stage]["case_level"]["confusion_matrix"],
                                f"{data.IMAGE_STAGES[stage]} — case-level (n={image_metrics[stage]['case_level']['n_cases']})"))
                    gr.Markdown(panels.image_branch_note(image_metrics))

    return demo


if __name__ == "__main__":
    # Gradio 6 takes theme and css at launch time, not on the Blocks.
    build_demo().launch(theme=THEME, css=CSS)
